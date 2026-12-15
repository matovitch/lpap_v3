"""Evaluation, rate–distortion diagnostics, atoms, and single-image counterfactual attribution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from lpap.bottleneck import bernoulli_mask_entropy_bits, matryoshka_cutoff, topk_cutoff
from lpap.codec import decoded_energy, frontend
from lpap.data import ImageSet, hilbert_unflatten
from lpap.inspector.load import LoadedRun, RunLogData, read_run_log
from lpap.inspector.pca import PCAReference
from lpap.losses import accuracies, dib_entropy_bits, normalized_entropy
from lpap.lpap import ExactCode, exact_code


@dataclass
class TierEval:
    """Per-tier evaluation arrays and diagnostics across the inspected split."""

    name: str
    bucket_count: int
    k_max: int
    probe_count: int
    # Per-sample arrays (S,)
    mse: np.ndarray
    oracle_mse: np.ndarray
    raw_scatter_mse: np.ndarray
    pca_ceff_mse: np.ndarray
    dib_bits: np.ndarray
    c_eff: np.ndarray
    res_acc: np.ndarray
    res_wacc: np.ndarray
    surr_acc: np.ndarray
    surr_wacc: np.ndarray
    kept_share: np.ndarray
    # Aggregated scalar stats
    mean_mse: float
    psnr_db: float
    mean_oracle_mse: float
    mean_raw_scatter_mse: float
    mean_dib_bits: float
    mean_c_eff: float
    pca_at_mean_ceff_mse: float
    delta_vs_pca_pct: float
    mean_res_acc: float
    mean_res_wacc: float
    mean_surr_acc: float
    mean_surr_wacc: float
    mean_kept_share: float
    support_entropy: float
    # Resolver & cascade breakdown
    dib_hist: np.ndarray  # (K,)
    dib_err_rate: np.ndarray  # (K,)
    occ_hist: np.ndarray  # (P+1,) bucket count per lane occupancy
    occ_err_rate: np.ndarray  # (P+1,)
    dup_collision_rate: float  # fraction of same-lane bucket pairs picking same probe
    rank_decile_err_rate: np.ndarray  # (10,)
    rank_decile_err_energy_share: np.ndarray  # (10,)
    conf_correct_hist: np.ndarray  # (20,) bins in [0, 1]
    conf_wrong_hist: np.ndarray  # (20,)
    # Per-coordinate keep rate (N,)
    coord_keep_rate: np.ndarray
    # Reconstructions on CPU (S, N) float32
    recons: torch.Tensor
    oracle_recons: torch.Tensor


@dataclass
class InspectionBundle:
    """Complete evaluation snapshot for one run on a fixed sample subset."""

    run: LoadedRun
    split: str
    sample_indices: np.ndarray  # dataset-level indices
    signals: torch.Tensor  # (S, N) CPU float32
    energies: torch.Tensor  # (S, N) CPU float32
    lossless_recons: torch.Tensor  # (S, N) CPU float32
    lossless_mse: np.ndarray  # (S,)
    lossless_mean_mse: float
    lossless_psnr_db: float
    tiers: dict[str, TierEval]
    pca_ref: PCAReference
    pca_curve: np.ndarray  # (N,) exact PCA MSE at k=1..N on these samples
    # Energy spectrum stats (N,)
    energy_mean: np.ndarray
    energy_std: np.ndarray
    energy_kurtosis: np.ndarray
    energy_eff_dim: float
    energy_rank_order: np.ndarray  # (N,) coordinate indices sorted by descending std
    log_data: RunLogData


def _psnr_from_mse(mse: float) -> float:
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def _per_sample_dib_bits(dibs: torch.Tensor, k_max: int) -> np.ndarray:
    """Vectorized per-sample Shannon entropy ``H(dib)`` in bits for ``(B, C)`` integer dibs."""
    bsz, c_count = dibs.shape
    counts = torch.zeros((bsz, k_max), dtype=torch.float32, device=dibs.device)
    counts.scatter_add_(1, dibs.long(), torch.ones((bsz, c_count), dtype=torch.float32, device=dibs.device))
    probs = counts / max(c_count, 1)
    safe = probs.clamp_min(1e-12)
    ent = -(probs * torch.where(probs > 0, safe.log2(), torch.zeros_like(safe))).sum(dim=-1)
    return ent.cpu().numpy()


def _lane_occupancy_and_duplicates(
    lanes: np.ndarray,
    pred_p: np.ndarray,
    wrong: np.ndarray,
    c_count: int,
    p_count: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Vectorized lane occupancy histogram/errors and exact same-lane duplicate probe collision counts."""
    bsz = lanes.shape[0]
    row_offsets = np.arange(bsz, dtype=np.int64)[:, None] * c_count
    flat_lanes = (row_offsets + lanes).ravel()
    lane_counts = np.bincount(flat_lanes, minlength=bsz * c_count).reshape(bsz, c_count)

    occ_per_bucket = np.minimum(lane_counts[np.arange(bsz)[:, None], lanes], p_count)
    occ_hist = np.bincount(occ_per_bucket.ravel(), minlength=p_count + 1)
    occ_err = np.bincount(occ_per_bucket[wrong], minlength=p_count + 1)

    # Unordered same-lane bucket pairs: sum_l m_l * (m_l - 1) // 2.
    dup_pairs_total = int((lane_counts * (lane_counts - 1) // 2).sum())
    # Unordered same-lane pairs predicting the same probe: sum_{l, p} c_{l,p} * (c_{l,p} - 1) // 2.
    flat_lane_probe = flat_lanes * p_count + pred_p.ravel()
    lp_counts = np.bincount(flat_lane_probe, minlength=bsz * c_count * p_count)
    dup_pairs_hit = int((lp_counts * (lp_counts - 1) // 2).sum())
    return occ_hist, occ_err, dup_pairs_total, dup_pairs_hit


@torch.inference_mode()
def analyze_run(
    run: LoadedRun,
    dataset: ImageSet,
    pca_ref: PCAReference,
    *,
    split: str = "validation",
    n_samples: int = 512,
    batch_size: int = 64,
) -> InspectionBundle:
    """Evaluate a loaded clean-core run in mini-batches and collect all diagnostics."""
    pool = dataset.validation if split == "validation" else dataset.train
    count = min(int(n_samples), int(pool.numel()))
    picked = pool[:count].cpu()
    signals = dataset.batch(picked).cpu().float()  # (S, N)
    n_dim = signals.shape[-1]

    pca_curve = pca_ref.mse_curve(signals)

    # First pass: Energizer (fp32) + lossless Renderer.
    energies_chunks: list[torch.Tensor] = []
    ll_chunks: list[torch.Tensor] = []
    for start in range(0, count, batch_size):
        x = signals[start : start + batch_size].to(run.device)
        e = run.energizer(x).float()
        ll = run.renderer(e).float()
        energies_chunks.append(e.cpu())
        ll_chunks.append(ll.cpu())
    energies = torch.cat(energies_chunks, dim=0)
    lossless_recons = torch.cat(ll_chunks, dim=0)
    lossless_mse = (lossless_recons - signals).square().mean(dim=-1).numpy()
    lossless_mean_mse = float(lossless_mse.mean())

    # Energy statistics.
    e_np = energies.numpy()
    e_mean = e_np.mean(axis=0)
    e_centered = e_np - e_mean[None, :]
    e_var = (e_centered**2).mean(axis=0)
    e_std = np.sqrt(np.maximum(e_var, 0.0))
    e_kurt = (e_centered**4).mean(axis=0) / np.maximum(e_var**2, 1e-18)
    var_sum = float(e_var.sum())
    eff_dim = float((var_sum**2) / max(float((e_var**2).sum()), 1e-18))
    rank_order = np.argsort(-e_std)

    # Per-tier evaluation.
    tiers: dict[str, TierEval] = {}
    conf_edges = np.linspace(0.0, 1.0, 21)

    if getattr(run.model_config, "is_matryoshka", False):
        for name, cutoff in run.model_config.matryoshka_specs:
            recons_list: list[torch.Tensor] = []
            mse_list: list[np.ndarray] = []
            raw_mse_list: list[np.ndarray] = []
            kept_list: list[np.ndarray] = []
            for start in range(0, count, batch_size):
                x = signals[start : start + batch_size].to(run.device)
                e = energies[start : start + batch_size].to(run.device)
                dec_e = matryoshka_cutoff(e, cutoff)
                raw_recon = run.renderer(dec_e).float()
                recon = run.renderer(run.restorers[name](dec_e)).float()
                recons_list.append(recon.cpu())
                mse_list.append((recon - x).square().mean(dim=-1).cpu().numpy())
                raw_mse_list.append((raw_recon - x).square().mean(dim=-1).cpu().numpy())
                kept_sq = e[..., :cutoff].float().square().sum(dim=-1)
                total_sq = e.float().square().sum(dim=-1).clamp_min(1e-12)
                kept_list.append((kept_sq / total_sq).cpu().numpy())

            recons = torch.cat(recons_list, dim=0)
            mse_arr = np.concatenate(mse_list)
            raw_mse_arr = np.concatenate(raw_mse_list)
            kept_arr = np.concatenate(kept_list)
            mean_c_eff = float(cutoff)
            k_pca = max(1, min(n_dim, cutoff))
            pca_at_ceff = float(pca_curve[k_pca - 1])
            pca_recons = pca_ref.reconstruct(signals, k_pca)
            pca_ceff_mse_arr = (pca_recons - signals).square().mean(dim=-1).numpy()
            mean_mse = float(mse_arr.mean())
            delta_vs_pca_pct = 100.0 * (mean_mse - pca_at_ceff) / max(pca_at_ceff, 1e-12)

            keep_rate = np.zeros(n_dim, dtype=np.float64)
            keep_rate[:cutoff] = 1.0
            support_counts = torch.zeros(n_dim, dtype=torch.int64)
            support_counts[:cutoff] = count
            ones = np.ones(count, dtype=np.float64)
            zeros = np.zeros(count, dtype=np.float64)
            tiers[name] = TierEval(
                name=name,
                bucket_count=cutoff,
                k_max=1,
                probe_count=1,
                mse=mse_arr,
                oracle_mse=mse_arr.copy(),
                raw_scatter_mse=raw_mse_arr,
                pca_ceff_mse=pca_ceff_mse_arr,
                dib_bits=zeros,
                c_eff=np.full(count, mean_c_eff, dtype=np.float64),
                res_acc=ones,
                res_wacc=ones,
                surr_acc=ones,
                surr_wacc=ones,
                kept_share=kept_arr,
                mean_mse=mean_mse,
                psnr_db=_psnr_from_mse(mean_mse),
                mean_oracle_mse=mean_mse,
                mean_raw_scatter_mse=float(raw_mse_arr.mean()),
                mean_dib_bits=0.0,
                mean_c_eff=mean_c_eff,
                pca_at_mean_ceff_mse=pca_at_ceff,
                delta_vs_pca_pct=delta_vs_pca_pct,
                mean_res_acc=1.0,
                mean_res_wacc=1.0,
                mean_surr_acc=1.0,
                mean_surr_wacc=1.0,
                mean_kept_share=float(kept_arr.mean()),
                support_entropy=float(normalized_entropy(support_counts)),
                dib_hist=np.array([count * cutoff], dtype=np.int64),
                dib_err_rate=np.zeros(1, dtype=np.float64),
                occ_hist=np.array([0, count * cutoff], dtype=np.int64),
                occ_err_rate=np.zeros(2, dtype=np.float64),
                dup_collision_rate=0.0,
                rank_decile_err_rate=np.zeros(10, dtype=np.float64),
                rank_decile_err_energy_share=np.zeros(10, dtype=np.float64),
                conf_correct_hist=np.zeros(20, dtype=np.int64),
                conf_wrong_hist=np.zeros(20, dtype=np.int64),
                coord_keep_rate=keep_rate,
                recons=recons,
                oracle_recons=recons,
            )

    if getattr(run.model_config, "is_topk", False):
        for name, k_val in run.model_config.topk_specs:
            recons_list = []
            mse_list = []
            raw_mse_list = []
            kept_list = []
            source_counts = torch.zeros(n_dim, dtype=torch.int64)
            for start in range(0, count, batch_size):
                x = signals[start : start + batch_size].to(run.device)
                e = energies[start : start + batch_size].to(run.device)
                dec_e, indices = topk_cutoff(e, k_val)
                raw_recon = run.renderer(dec_e).float()
                recon = run.renderer(run.restorers[name](dec_e)).float()
                recons_list.append(recon.cpu())
                mse_list.append((recon - x).square().mean(dim=-1).cpu().numpy())
                raw_mse_list.append((raw_recon - x).square().mean(dim=-1).cpu().numpy())
                kept_sq = dec_e.float().square().sum(dim=-1)
                total_sq = e.float().square().sum(dim=-1).clamp_min(1e-12)
                kept_list.append((kept_sq / total_sq).cpu().numpy())
                source_counts += torch.bincount(indices.cpu().flatten(), minlength=n_dim)

            recons = torch.cat(recons_list, dim=0)
            mse_arr = np.concatenate(mse_list)
            raw_mse_arr = np.concatenate(raw_mse_list)
            kept_arr = np.concatenate(kept_list)

            keep_probs = source_counts.float() / max(count, 1)
            mask_bits = float(bernoulli_mask_entropy_bits(keep_probs).item())
            bits_per_val = mask_bits / float(k_val)
            mean_c_eff = float(k_val) + mask_bits / 16.0
            k_pca = max(1, min(n_dim, int(round(mean_c_eff))))
            pca_at_ceff = float(pca_curve[k_pca - 1])
            pca_recons = pca_ref.reconstruct(signals, k_pca)
            pca_ceff_mse_arr = (pca_recons - signals).square().mean(dim=-1).numpy()
            mean_mse = float(mse_arr.mean())
            delta_vs_pca_pct = 100.0 * (mean_mse - pca_at_ceff) / max(pca_at_ceff, 1e-12)

            ones = np.ones(count, dtype=np.float64)
            tiers[name] = TierEval(
                name=name,
                bucket_count=k_val,
                k_max=1,
                probe_count=1,
                mse=mse_arr,
                oracle_mse=mse_arr.copy(),
                raw_scatter_mse=raw_mse_arr,
                pca_ceff_mse=pca_ceff_mse_arr,
                dib_bits=np.full(count, bits_per_val, dtype=np.float64),
                c_eff=np.full(count, mean_c_eff, dtype=np.float64),
                res_acc=ones,
                res_wacc=ones,
                surr_acc=ones,
                surr_wacc=ones,
                kept_share=kept_arr,
                mean_mse=mean_mse,
                psnr_db=_psnr_from_mse(mean_mse),
                mean_oracle_mse=mean_mse,
                mean_raw_scatter_mse=float(raw_mse_arr.mean()),
                mean_dib_bits=bits_per_val,
                mean_c_eff=mean_c_eff,
                pca_at_mean_ceff_mse=pca_at_ceff,
                delta_vs_pca_pct=delta_vs_pca_pct,
                mean_res_acc=1.0,
                mean_res_wacc=1.0,
                mean_surr_acc=1.0,
                mean_surr_wacc=1.0,
                mean_kept_share=float(kept_arr.mean()),
                support_entropy=float(normalized_entropy(source_counts)),
                dib_hist=np.array([count * k_val], dtype=np.int64),
                dib_err_rate=np.zeros(1, dtype=np.float64),
                occ_hist=np.array([0, count * k_val], dtype=np.int64),
                occ_err_rate=np.zeros(2, dtype=np.float64),
                dup_collision_rate=0.0,
                rank_decile_err_rate=np.zeros(10, dtype=np.float64),
                rank_decile_err_energy_share=np.zeros(10, dtype=np.float64),
                conf_correct_hist=np.zeros(20, dtype=np.int64),
                conf_wrong_hist=np.zeros(20, dtype=np.int64),
                coord_keep_rate=keep_probs.numpy().astype(np.float64),
                recons=recons,
                oracle_recons=recons,
            )

    is_lpap = getattr(run.model_config, "bottleneck", "lpap") == "lpap"
    lpap_specs = run.model_config.lossy_pairs if is_lpap else ()
    for spec in lpap_specs:
        name = spec.name
        geom = run.geometries[name]
        k_max = geom.k_max
        p_count = geom.probe_count
        c_count = geom.bucket_count

        recons_list: list[torch.Tensor] = []
        oracle_list: list[torch.Tensor] = []
        mse_list: list[np.ndarray] = []
        oracle_mse_list: list[np.ndarray] = []
        raw_mse_list: list[np.ndarray] = []
        dib_bits_list: list[np.ndarray] = []
        res_acc_list: list[np.ndarray] = []
        res_wacc_list: list[np.ndarray] = []
        surr_acc_list: list[np.ndarray] = []
        surr_wacc_list: list[np.ndarray] = []
        kept_list: list[np.ndarray] = []

        dib_hist = np.zeros(k_max, dtype=np.int64)
        dib_err = np.zeros(k_max, dtype=np.int64)
        occ_hist = np.zeros(p_count + 1, dtype=np.int64)
        occ_err = np.zeros(p_count + 1, dtype=np.int64)
        rank_dec_total = np.zeros(10, dtype=np.int64)
        rank_dec_err = np.zeros(10, dtype=np.int64)
        rank_dec_err_energy = np.zeros(10, dtype=np.float64)
        conf_correct_hist = np.zeros(20, dtype=np.int64)
        conf_wrong_hist = np.zeros(20, dtype=np.int64)
        source_counts = torch.zeros(n_dim, dtype=torch.int64)
        dup_pairs_total = 0
        dup_pairs_hit = 0

        for start in range(0, count, batch_size):
            x = signals[start : start + batch_size].to(run.device)
            e = energies[start : start + batch_size].to(run.device)
            bsz = x.shape[0]
            tokens = geom.fold(e)
            code = exact_code(e, geom)
            inputs = frontend(tokens, code, geom, logits=None)

            p_logits = run.resolvers[name](inputs.amplitudes, inputs.dib_weights)
            s_logits = run.surrogates[name](tokens)

            dec_e = decoded_energy(inputs, p_logits, geom)
            raw_recon = run.renderer(dec_e).float()
            recon = run.renderer(run.restorers[name](dec_e)).float()

            # Oracle scatter: exact true probe one-hot instead of resolver softmax.
            oracle_e = e.new_zeros(bsz, n_dim).scatter_(1, code.sources, code.amplitudes.float())
            oracle_recon = run.renderer(run.restorers[name](oracle_e)).float()

            recons_list.append(recon.cpu())
            oracle_list.append(oracle_recon.cpu())

            mse_list.append((recon - x).square().mean(dim=-1).cpu().numpy())
            oracle_mse_list.append((oracle_recon - x).square().mean(dim=-1).cpu().numpy())
            raw_mse_list.append((raw_recon - x).square().mean(dim=-1).cpu().numpy())

            # Per-sample accuracies & kept energy.
            amp_sq = code.amplitudes.float().square()
            amp_sq_sum = amp_sq.sum(dim=-1).clamp_min(1e-12)
            pred_p = p_logits.argmax(dim=-1)
            res_ok = (pred_p == code.probes).float()
            res_acc_list.append(res_ok.mean(dim=-1).cpu().numpy())
            res_wacc_list.append(((res_ok * amp_sq).sum(dim=-1) / amp_sq_sum).cpu().numpy())

            pred_s = s_logits.argmax(dim=-1)
            surr_ok = (pred_s == code.local_classes).float()
            surr_acc_list.append(surr_ok.mean(dim=-1).cpu().numpy())
            surr_wacc_list.append(((surr_ok * amp_sq).sum(dim=-1) / amp_sq_sum).cpu().numpy())

            total_e_sq = e.float().square().sum(dim=-1).clamp_min(1e-12)
            kept_list.append((amp_sq.sum(dim=-1) / total_e_sq).cpu().numpy())

            # Per-sample DIB entropy (vectorized).
            dib_bits_list.append(_per_sample_dib_bits(code.dibs, k_max))

            # Aggregate source histogram.
            source_counts += torch.bincount(code.sources.cpu().flatten(), minlength=n_dim)

            # DIB error breakdown.
            wrong_cpu = (pred_p != code.probes).cpu().numpy()  # (B, C)
            dibs_np = code.dibs.cpu().numpy()
            dib_hist += np.bincount(dibs_np.ravel(), minlength=k_max)
            dib_err += np.bincount(dibs_np[wrong_cpu], minlength=k_max)

            # Lane occupancy & duplicate probe collisions (vectorized).
            bucket_idx = np.arange(c_count, dtype=np.int64)[None, :]
            lanes = (bucket_idx - dibs_np) % c_count  # (B, C)
            pred_p_np = pred_p.cpu().numpy()
            b_occ_hist, b_occ_err, b_dup_total, b_dup_hit = _lane_occupancy_and_duplicates(
                lanes, pred_p_np, wrong_cpu, c_count, p_count
            )
            occ_hist += b_occ_hist
            occ_err += b_occ_err
            dup_pairs_total += b_dup_total
            dup_pairs_hit += b_dup_hit

            # Error rate & energy share by within-image |a| rank decile (0 = largest |a|, 9 = smallest |a|).
            abs_a = code.amplitudes.abs().float().cpu().numpy()
            amp_sq_np = amp_sq.cpu().numpy()
            order_desc = np.argsort(-abs_a, axis=-1)
            ranks = np.empty_like(order_desc)
            rows_idx = np.arange(bsz)[:, None]
            ranks[rows_idx, order_desc] = np.arange(c_count)[None, :]
            deciles = np.minimum((ranks * 10) // c_count, 9)
            rank_dec_total += np.bincount(deciles.ravel(), minlength=10)
            rank_dec_err += np.bincount(deciles[wrong_cpu], minlength=10)
            np.add.at(rank_dec_err_energy, deciles[wrong_cpu], amp_sq_np[wrong_cpu])

            # Confidence calibration histogram.
            max_prob = torch.softmax(p_logits.float(), dim=-1).max(dim=-1).values.cpu().numpy()
            conf_correct_hist += np.histogram(max_prob[~wrong_cpu], bins=conf_edges)[0]
            conf_wrong_hist += np.histogram(max_prob[wrong_cpu], bins=conf_edges)[0]

        recons = torch.cat(recons_list, dim=0)
        oracle_recons = torch.cat(oracle_list, dim=0)
        mse_arr = np.concatenate(mse_list)
        oracle_mse_arr = np.concatenate(oracle_mse_list)
        raw_mse_arr = np.concatenate(raw_mse_list)
        dib_bits_arr = np.concatenate(dib_bits_list)
        c_eff_arr = c_count * (16.0 + dib_bits_arr) / 16.0
        res_acc_arr = np.concatenate(res_acc_list)
        res_wacc_arr = np.concatenate(res_wacc_list)
        surr_acc_arr = np.concatenate(surr_acc_list)
        surr_wacc_arr = np.concatenate(surr_wacc_list)
        kept_arr = np.concatenate(kept_list)

        # Global DIB entropy over all buckets matches train.py's dib_entropy_bits.
        total_dib = dib_hist.sum()
        p_dib = dib_hist[dib_hist > 0] / max(total_dib, 1)
        mean_dib_bits = float(-(p_dib * np.log2(p_dib)).sum())
        mean_c_eff = float(c_count * (16.0 + mean_dib_bits) / 16.0)
        k_pca = max(1, min(n_dim, int(round(mean_c_eff))))
        pca_at_ceff = float(pca_curve[k_pca - 1])
        pca_recons = pca_ref.reconstruct(signals, k_pca)
        pca_ceff_mse_arr = (pca_recons - signals).square().mean(dim=-1).numpy()

        mean_mse = float(mse_arr.mean())
        delta_vs_pca_pct = 100.0 * (mean_mse - pca_at_ceff) / max(pca_at_ceff, 1e-12)

        total_err_energy = float(rank_dec_err_energy.sum())
        rank_dec_err_share = rank_dec_err_energy / max(total_err_energy, 1e-12)

        tiers[name] = TierEval(
            name=name,
            bucket_count=c_count,
            k_max=k_max,
            probe_count=p_count,
            mse=mse_arr,
            oracle_mse=oracle_mse_arr,
            raw_scatter_mse=raw_mse_arr,
            pca_ceff_mse=pca_ceff_mse_arr,
            dib_bits=dib_bits_arr,
            c_eff=c_eff_arr,
            res_acc=res_acc_arr,
            res_wacc=res_wacc_arr,
            surr_acc=surr_acc_arr,
            surr_wacc=surr_wacc_arr,
            kept_share=kept_arr,
            mean_mse=mean_mse,
            psnr_db=_psnr_from_mse(mean_mse),
            mean_oracle_mse=float(oracle_mse_arr.mean()),
            mean_raw_scatter_mse=float(raw_mse_arr.mean()),
            mean_dib_bits=mean_dib_bits,
            mean_c_eff=mean_c_eff,
            pca_at_mean_ceff_mse=pca_at_ceff,
            delta_vs_pca_pct=delta_vs_pca_pct,
            mean_res_acc=float(res_acc_arr.mean()),
            mean_res_wacc=float(res_wacc_arr.mean()),
            mean_surr_acc=float(surr_acc_arr.mean()),
            mean_surr_wacc=float(surr_wacc_arr.mean()),
            mean_kept_share=float(kept_arr.mean()),
            support_entropy=float(normalized_entropy(source_counts)),
            dib_hist=dib_hist,
            dib_err_rate=dib_err / np.maximum(dib_hist, 1),
            occ_hist=occ_hist,
            occ_err_rate=occ_err / np.maximum(occ_hist, 1),
            dup_collision_rate=float(dup_pairs_hit / max(dup_pairs_total, 1)),
            rank_decile_err_rate=rank_dec_err / np.maximum(rank_dec_total, 1),
            rank_decile_err_energy_share=rank_dec_err_share,
            conf_correct_hist=conf_correct_hist,
            conf_wrong_hist=conf_wrong_hist,
            coord_keep_rate=source_counts.numpy().astype(np.float64) / max(count, 1),
            recons=recons,
            oracle_recons=oracle_recons,
        )

    return InspectionBundle(
        run=run,
        split=split,
        sample_indices=picked.numpy(),
        signals=signals,
        energies=energies,
        lossless_recons=lossless_recons,
        lossless_mse=lossless_mse,
        lossless_mean_mse=lossless_mean_mse,
        lossless_psnr_db=_psnr_from_mse(lossless_mean_mse),
        tiers=tiers,
        pca_ref=pca_ref,
        pca_curve=pca_curve,
        energy_mean=e_mean,
        energy_std=e_std,
        energy_kurtosis=e_kurt,
        energy_eff_dim=eff_dim,
        energy_rank_order=rank_order,
        log_data=read_run_log(run.log_path),
    )


def summary_rows(bundle: InspectionBundle) -> list[dict[str, Any]]:
    """Build clean overview table rows (one per tier + lossless)."""
    rows: list[dict[str, Any]] = []
    for t in bundle.tiers.values():
        rows.append(
            {
                "Tier": t.name,
                "rec MSE (1e-3)": round(t.mean_mse * 1e3, 3),
                "PSNR (dB)": round(t.psnr_db, 2),
                "Oracle MSE (1e-3)": round(t.mean_oracle_mse * 1e3, 3),
                "Res Gap (1e-3)": round((t.mean_mse - t.mean_oracle_mse) * 1e3, 3),
                "Raw Scatter (1e-3)": round(t.mean_raw_scatter_mse * 1e3, 3),
                "H(dib) bits (global)": round(t.mean_dib_bits, 3),
                "C_eff": round(t.mean_c_eff, 1),
                "PCA@C_eff (1e-3)": round(t.pca_at_mean_ceff_mse * 1e3, 3),
                "Δ vs PCA (%)": round(t.delta_vs_pca_pct, 2),
                "Res Acc (%)": round(t.mean_res_acc * 100, 2),
                "Res wAcc (%)": round(t.mean_res_wacc * 100, 2),
                "Surr wAcc (%)": round(t.mean_surr_wacc * 100, 2),
                "Kept E (%)": round(t.mean_kept_share * 100, 2),
                "Supp H": round(t.support_entropy, 3),
            }
        )
    rows.append(
        {
            "Tier": "lossless",
            "rec MSE (1e-3)": round(bundle.lossless_mean_mse * 1e3, 3),
            "PSNR (dB)": round(bundle.lossless_psnr_db, 2),
            "Oracle MSE (1e-3)": round(bundle.lossless_mean_mse * 1e3, 3),
            "Res Gap (1e-3)": 0.0,
            "Raw Scatter (1e-3)": round(bundle.lossless_mean_mse * 1e3, 3),
            "H(dib) bits (global)": 0.0,
            "C_eff": float(bundle.signals.shape[-1]),
            "PCA@C_eff (1e-3)": 0.0,
            "Δ vs PCA (%)": 0.0,
            "Res Acc (%)": 100.0,
            "Res wAcc (%)": 100.0,
            "Surr wAcc (%)": 100.0,
            "Kept E (%)": 100.0,
            "Supp H": 1.0,
        }
    )
    return rows


def rank_samples(bundle: InspectionBundle, tier_name: str, mode: str) -> np.ndarray:
    """Return local sample indices ``0..S-1`` ordered by ``mode``."""
    t = bundle.tiers[tier_name]
    diff = t.mse - t.pca_ceff_mse
    if mode == "lpap_wins":
        return np.argsort(diff)  # most negative (LPAP << PCA) first
    if mode == "pca_wins":
        return np.argsort(-diff)  # most positive (PCA << LPAP) first
    if mode == "hardest":
        return np.argsort(-t.mse)
    if mode == "easiest":
        return np.argsort(t.mse)
    if mode == "worst_resolver":
        return np.argsort(-(t.mse - t.oracle_mse))
    return np.arange(len(t.mse))


@dataclass(frozen=True)
class SingleImageDeepDive:
    """Detailed single-image error & bucket-level mistake attribution."""

    sample_pos: int
    dataset_idx: int
    tier_name: str
    signal: np.ndarray  # (32, 32)
    lpap_recon: np.ndarray  # (32, 32)
    oracle_recon: np.ndarray  # (32, 32)
    raw_scatter_recon: np.ndarray  # (32, 32)
    pca_recon: np.ndarray  # (32, 32)
    mse_lpap: float
    mse_oracle: float
    mse_raw_scatter: float
    mse_pca_ceff: float
    c_eff: float
    dib_bits: float
    max_dib: int
    dib_hist: np.ndarray
    res_errors: int
    res_acc: float
    res_wacc: float
    surr_misses: int
    surr_acc: float
    surr_wacc: float
    top_mistakes: list[dict[str, Any]]


@torch.inference_mode()
def inspect_single_image(
    bundle: InspectionBundle,
    sample_pos: int,
    tier_name: str,
    *,
    top_k_mistakes: int = 12,
) -> SingleImageDeepDive:
    """Run exact bucket-level attribution for one image and one tier."""
    run = bundle.run
    x = bundle.signals[sample_pos : sample_pos + 1].to(run.device)
    e = bundle.energies[sample_pos : sample_pos + 1].to(run.device)

    if getattr(run.model_config, "is_matryoshka", False) or getattr(run.model_config, "is_topk", False):
        if getattr(run.model_config, "is_matryoshka", False):
            cutoff = dict(run.model_config.matryoshka_specs)[tier_name]
            dec_e = matryoshka_cutoff(e, cutoff)
            c_eff = float(cutoff)
            dib_bits = 0.0
            k_count = cutoff
        else:
            k_count = dict(run.model_config.topk_specs)[tier_name]
            dec_e, _ = topk_cutoff(e, k_count)
            tier_eval = bundle.tiers.get(tier_name)
            c_eff = tier_eval.mean_c_eff if tier_eval is not None else float(k_count)
            dib_bits = tier_eval.mean_dib_bits if tier_eval is not None else 0.0
        raw_recon = run.renderer(dec_e).float()
        lpap_recon = run.renderer(run.restorers[tier_name](dec_e)).float()
        k_pca = max(1, min(e.shape[-1], int(round(c_eff))))
        pca_recon = bundle.pca_ref.reconstruct(bundle.signals[sample_pos : sample_pos + 1], k_pca)
        mse_lpap = float((lpap_recon - x).square().mean())
        mse_raw = float((raw_recon - x).square().mean())
        mse_pca = float((pca_recon - bundle.signals[sample_pos : sample_pos + 1]).square().mean())
        recon_img = hilbert_unflatten(lpap_recon.cpu())[0].numpy()
        return SingleImageDeepDive(
            sample_pos=sample_pos,
            dataset_idx=int(bundle.sample_indices[sample_pos]),
            tier_name=tier_name,
            signal=hilbert_unflatten(bundle.signals[sample_pos : sample_pos + 1])[0].numpy(),
            lpap_recon=recon_img,
            oracle_recon=recon_img,
            raw_scatter_recon=hilbert_unflatten(raw_recon.cpu())[0].numpy(),
            pca_recon=hilbert_unflatten(pca_recon.cpu())[0].numpy(),
            mse_lpap=mse_lpap,
            mse_oracle=mse_lpap,
            mse_raw_scatter=mse_raw,
            mse_pca_ceff=mse_pca,
            c_eff=c_eff,
            dib_bits=dib_bits,
            max_dib=0,
            dib_hist=np.array([k_count], dtype=np.int64),
            res_errors=0,
            res_acc=1.0,
            res_wacc=1.0,
            surr_misses=0,
            surr_acc=1.0,
            surr_wacc=1.0,
            top_mistakes=[],
        )

    geom = run.geometries[tier_name]
    tokens = geom.fold(e)
    code: ExactCode = exact_code(e, geom)
    inputs = frontend(tokens, code, geom, logits=None)

    p_logits = run.resolvers[tier_name](inputs.amplitudes, inputs.dib_weights)
    s_logits = run.surrogates[tier_name](tokens)

    dec_e = decoded_energy(inputs, p_logits, geom)
    raw_recon = run.renderer(dec_e).float()
    lpap_recon = run.renderer(run.restorers[tier_name](dec_e)).float()

    oracle_e = e.new_zeros(1, e.shape[-1]).scatter_(1, code.sources, code.amplitudes.float())
    oracle_recon = run.renderer(run.restorers[tier_name](oracle_e)).float()

    dib_bits = float(dib_entropy_bits(code, geom.k_max))
    c_eff = geom.bucket_count * (16.0 + dib_bits) / 16.0
    k_pca = max(1, min(e.shape[-1], int(round(c_eff))))
    pca_recon = bundle.pca_ref.reconstruct(bundle.signals[sample_pos : sample_pos + 1], k_pca)

    mse_lpap = float((lpap_recon - x).square().mean())
    mse_oracle = float((oracle_recon - x).square().mean())
    mse_raw = float((raw_recon - x).square().mean())
    mse_pca = float((pca_recon - bundle.signals[sample_pos : sample_pos + 1]).square().mean())

    energy_w = code.amplitudes.float().square()
    res_acc_t, res_wacc_t = accuracies(p_logits, code.probes, energy_w)
    surr_acc_t, surr_wacc_t = accuracies(s_logits, code.local_classes, energy_w)

    probs = torch.softmax(p_logits.float(), dim=-1)[0]  # (C, P)
    pred_p = probs.argmax(dim=-1)
    true_p = code.probes[0]
    wrong_buckets = torch.nonzero(pred_p != true_p, as_tuple=False).flatten()

    # Exact counterfactual MSE cost per wrong bucket (fix only bucket b to true probe).
    abs_a = code.amplitudes[0].abs().float()
    ranks = torch.empty_like(code.probes[0])
    ranks[torch.argsort(abs_a, descending=True)] = torch.arange(geom.bucket_count, device=run.device)

    mistakes: list[dict[str, Any]] = []
    if wrong_buckets.numel() > 0:
        # Rank candidate wrong buckets by |a| first so counterfactual forward is bounded & fast.
        cand_order = wrong_buckets[torch.argsort(abs_a[wrong_buckets], descending=True)][: max(top_k_mistakes * 2, 24)]
        fixed_probs = probs.unsqueeze(0).expand(cand_order.numel(), -1, -1).clone()
        for row_i, b_idx in enumerate(cand_order.tolist()):
            fixed_probs[row_i, b_idx] = 0.0
            fixed_probs[row_i, b_idx, int(true_p[b_idx])] = 1.0
        # Scatter batched counterfactuals directly from fixed_probs.
        w_exp = inputs.dib_weights.float().expand(cand_order.numel(), -1, -1)
        a_exp = inputs.amplitudes.float().expand(cand_order.numel(), -1)
        mass = w_exp.unsqueeze(-1) * fixed_probs.unsqueeze(-2) * a_exp[:, :, None, None]
        sites = geom.candidate_sources().flatten().expand(cand_order.numel(), -1)
        cf_e = a_exp.new_zeros(cand_order.numel(), geom.value_count).scatter_add(1, sites, mass.flatten(1))
        cf_recon = run.renderer(run.restorers[tier_name](cf_e)).float()
        cf_mse = (cf_recon - x).square().mean(dim=-1)
        mse_saved = (mse_lpap - cf_mse).cpu().tolist()

        for row_i, b_idx in enumerate(cand_order.tolist()):
            dib = int(code.dibs[0, b_idx])
            lane = (b_idx - dib) % geom.bucket_count
            tp = int(true_p[b_idx])
            pp = int(pred_p[b_idx])
            mistakes.append(
                {
                    "bucket": b_idx,
                    "lane": lane,
                    "dib": dib,
                    "|a| rank": int(ranks[b_idx]),
                    "amp": round(float(code.amplitudes[0, b_idx]), 4),
                    "true_p": tp,
                    "pred_p": pp,
                    "P(pred)": round(float(probs[b_idx, pp]), 3),
                    "P(true)": round(float(probs[b_idx, tp]), 3),
                    "MSE saved (1e-4)": round(float(mse_saved[row_i]) * 1e4, 3),
                }
            )
        mistakes.sort(key=lambda r: -r["MSE saved (1e-4)"])
        mistakes = mistakes[:top_k_mistakes]

    dib_hist = np.bincount(code.dibs[0].cpu().numpy(), minlength=geom.k_max)

    return SingleImageDeepDive(
        sample_pos=sample_pos,
        dataset_idx=int(bundle.sample_indices[sample_pos]),
        tier_name=tier_name,
        signal=hilbert_unflatten(bundle.signals[sample_pos : sample_pos + 1])[0].numpy(),
        lpap_recon=hilbert_unflatten(lpap_recon.cpu())[0].numpy(),
        oracle_recon=hilbert_unflatten(oracle_recon.cpu())[0].numpy(),
        raw_scatter_recon=hilbert_unflatten(raw_recon.cpu())[0].numpy(),
        pca_recon=hilbert_unflatten(pca_recon.cpu())[0].numpy(),
        mse_lpap=mse_lpap,
        mse_oracle=mse_oracle,
        mse_raw_scatter=mse_raw,
        mse_pca_ceff=mse_pca,
        c_eff=c_eff,
        dib_bits=dib_bits,
        max_dib=int(code.dibs[0].max()),
        dib_hist=dib_hist,
        res_errors=int(wrong_buckets.numel()),
        res_acc=float(res_acc_t),
        res_wacc=float(res_wacc_t),
        surr_misses=int((s_logits.argmax(dim=-1) != code.local_classes).sum()),
        surr_acc=float(surr_acc_t),
        surr_wacc=float(surr_wacc_t),
        top_mistakes=mistakes,
    )


@torch.inference_mode()
def compute_renderer_atoms(
    bundle: InspectionBundle,
    *,
    start_rank: int = 0,
    count: int = 64,
    sigma_scale: float = 2.0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Compute directional renderer atoms ``renderer(e_mean + s_i u_i) - renderer(e_mean)``."""
    n_dim = bundle.energies.shape[-1]
    start = max(0, min(int(start_rank), n_dim - 1))
    end = min(n_dim, start + max(1, int(count)))
    coords = bundle.energy_rank_order[start:end]
    k = len(coords)

    dev = bundle.run.device
    e_mean = torch.from_numpy(bundle.energy_mean).to(dev, dtype=torch.float32)
    base_img = bundle.run.renderer(e_mean.unsqueeze(0)).float()  # (1, N)

    perturbed = e_mean.unsqueeze(0).repeat(k, 1)
    for row_i, c_idx in enumerate(coords):
        step = max(float(bundle.energy_std[c_idx]) * sigma_scale, 1e-2)
        perturbed[row_i, int(c_idx)] += step
    atom_signals = bundle.run.renderer(perturbed).float() - base_img
    atom_imgs = hilbert_unflatten(atom_signals.cpu()).numpy()

    meta: list[dict[str, Any]] = []
    for row_i, c_idx in enumerate(coords):
        c_int = int(c_idx)
        meta.append(
            {
                "rank": start + row_i,
                "coord": c_int,
                "std": float(bundle.energy_std[c_int]),
                "kurtosis": float(bundle.energy_kurtosis[c_int]),
                "keep_rates": {name: float(t.coord_keep_rate[c_int]) for name, t in bundle.tiers.items()},
            }
        )
    return atom_imgs, meta
