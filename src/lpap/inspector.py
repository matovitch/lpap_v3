"""Clean-core inspection, evaluation, and visualization utilities for LPAP runs.

Designed exclusively for the single-stage core (Energizer + SoftLPAPSurrogate +
Reverse-Cascade Bayesian Resolver + Restorers + Renderer). Pure PyTorch +
NumPy + Matplotlib with no marimo dependency so every analysis and figure
function is directly unit-testable.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn

from lpap.codec import decoded_energy, frontend
from lpap.data import ImageSet, ensure_images, hilbert_unflatten, load_images
from lpap.geometry import PairGeometry
from lpap.losses import accuracies, dib_entropy_bits, normalized_entropy
from lpap.lpap import ExactCode, exact_code
from lpap.resmlp import ResMLP
from lpap.resolver import Resolver
from lpap.runtime import checkpoint
from lpap.runtime.config import ConfigError, ModelConfig, from_dict, load_storage
from lpap.runtime.hub import ArtifactStore, load_hf_token
from lpap.surrogate import SoftLPAPSurrogate

matplotlib.use("Agg", force=False)

TIER_COLORS = {
    "c128_k16": "#2563eb",
    "c256_k24": "#7c3aed",
    "c512_k32": "#059669",
    "lossless": "#d97706",
}


class IncompatibleCheckpointError(ValueError):
    """Raised when a checkpoint belongs to an archived/legacy format."""


@dataclass(frozen=True)
class PCAReference:
    """Exact fp64 PCA basis fitted on the training split (Hilbert-ordered signals)."""

    mean: torch.Tensor  # (N,) float32
    components: torch.Tensor  # (N, N) float32, rows sorted by descending variance
    eigenvalues: torch.Tensor  # (N,) float32

    def mse_curve(self, signals: torch.Tensor) -> np.ndarray:
        """Mean squared error for exact PCA truncation at every ``k = 1..N``."""
        centered = signals.float() - self.mean
        proj = centered @ self.components.T
        proj_sq = proj.square().mean(dim=0)  # (N,)
        total = centered.square().mean(dim=0).sum()
        # Residual MSE after keeping the first k components: (total - cumsum(proj_sq)) / N.
        cum = torch.cumsum(proj_sq, dim=0)
        mse = (total - cum).clamp_min(0.0) / signals.shape[-1]
        return mse.cpu().numpy()

    def reconstruct(self, signals: torch.Tensor, k: int) -> torch.Tensor:
        """Exact rank-``k`` PCA reconstruction in Hilbert signal space."""
        k_clamped = max(1, min(int(k), self.components.shape[0]))
        basis = self.components[:k_clamped]
        centered = signals.float() - self.mean
        return self.mean + (centered @ basis.T) @ basis


def fit_or_load_pca_ref(dataset: ImageSet, cache_path: Path | None = None) -> PCAReference:
    """Fit exact fp64 PCA on ``dataset.iter_train()``, caching to ``cache_path`` when given."""
    if cache_path is not None and cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if (
            isinstance(payload, dict)
            and payload.get("n_train") == int(dataset.train.numel())
            and payload.get("dim") == int(dataset.images.shape[-1] ** 2)
        ):
            return PCAReference(
                mean=payload["mean"].float(),
                components=payload["components"].float(),
                eigenvalues=payload["eigenvalues"].float(),
            )

    dim = int(dataset.images.shape[-1] ** 2)
    sum_x = torch.zeros(dim, dtype=torch.float64)
    sum_xx = torch.zeros((dim, dim), dtype=torch.float64)
    count = 0
    for batch in dataset.iter_train(chunk_size=4096):
        x = batch.detach().cpu().to(torch.float64)
        sum_x += x.sum(dim=0)
        sum_xx += x.T @ x
        count += x.shape[0]

    mean = sum_x / count
    cov = sum_xx / count - torch.outer(mean, mean)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    order = torch.argsort(eigvals, descending=True)
    ref = PCAReference(
        mean=mean.float(),
        components=eigvecs[:, order].T.contiguous().float(),
        eigenvalues=eigvals[order].clamp_min(0.0).float(),
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        torch.save(
            {
                "n_train": count,
                "dim": dim,
                "mean": ref.mean,
                "components": ref.components,
                "eigenvalues": ref.eigenvalues,
            },
            tmp,
        )
        tmp.replace(cache_path)
    return ref


@dataclass
class LoadedRun:
    """Instantiated clean-core model loaded from a checkpoint."""

    run_name: str
    checkpoint_name: str
    step: int
    best_metric: float | None
    model_config: ModelConfig
    geometries: dict[str, PairGeometry]
    energizer: ResMLP
    surrogates: dict[str, SoftLPAPSurrogate]
    resolvers: dict[str, Resolver]
    restorers: dict[str, ResMLP]
    renderer: ResMLP
    log_path: Path | None
    device: torch.device


def default_store(root: str | Path = "lpap_root", *, offline: bool = False) -> ArtifactStore:
    """Construct an ``ArtifactStore`` wired to ``storage.toml`` + ``secrets.toml``."""
    storage = load_storage()
    repo_id = None if offline else storage.artifacts_repo
    token = None if offline else load_hf_token()
    return ArtifactStore(Path(root), repo_id, token=token)


def load_local_dataset(root: str | Path = "lpap_root") -> ImageSet:
    """Load the mmap-backed uint8 ``ImageSet`` on CPU (downloads if missing)."""
    storage = load_storage()
    path = ensure_images(Path(root), bucket=storage.images_bucket, remote=storage.images_remote)
    return ImageSet(load_images(path), device="cpu")


def list_available_runs(store: ArtifactStore, *, include_remote: bool = True) -> dict[str, list[str]]:
    """Return ``{run_name: sorted(filenames)}`` for runs having a checkpoint or log."""
    all_runs = store.list_runs(include_remote=include_remote)
    return {
        name: files for name, files in all_runs.items() if any(f in files for f in ("best.pt", "last.pt", "log.sqlite"))
    }


def _extract_model_weights(payload: dict[str, Any]) -> dict[str, Any]:
    task = payload.get("task")
    if isinstance(task, dict) and isinstance(task.get("weights"), dict):
        return task["weights"]
    if isinstance(payload.get("weights"), dict):
        return payload["weights"]
    return payload


def load_run(
    store: ArtifactStore,
    run_name: str,
    *,
    checkpoint_name: str = "best.pt",
    device: torch.device | str | None = None,
    refresh: bool = False,
) -> LoadedRun:
    """Fetch and instantiate a clean-core LPAP checkpoint."""
    ckpt_path = store.fetch(run_name, checkpoint_name, refresh=refresh)
    if ckpt_path is None:
        raise FileNotFoundError(f"Checkpoint {run_name}/{checkpoint_name} not found locally or on Hugging Face.")
    log_path = store.fetch(run_name, "log.sqlite", refresh=refresh)

    payload = checkpoint.load(ckpt_path)
    weights = _extract_model_weights(payload)
    required_keys = {"model", "energizer", "resolvers", "restorers", "renderer"}
    missing = required_keys - set(weights.keys())
    if missing:
        raise IncompatibleCheckpointError(
            f"Run '{run_name}' ({checkpoint_name}) is not a clean-core checkpoint "
            f"(missing keys: {sorted(missing)}). Legacy phased checkpoints are archived on branch 'archive/phased-pipeline'."
        )
    try:
        model_cfg = from_dict(ModelConfig, weights["model"])
    except (ConfigError, TypeError, KeyError, ValueError) as exc:
        raise IncompatibleCheckpointError(
            f"Run '{run_name}' ({checkpoint_name}) has an incompatible ModelConfig: {exc}"
        ) from exc

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geometries = {spec.name: PairGeometry(spec, model_cfg.value_count).to(dev) for spec in model_cfg.lossy_pairs}

    energizer = ResMLP(
        model_cfg.value_count,
        model_cfg.energizer_blocks,
        model_cfg.resmlp_d_ff,
        projected=True,
    ).to(dev)
    surrogates = {
        name: SoftLPAPSurrogate(geom, model_cfg.surrogate, compile_step=False).to(dev)
        for name, geom in geometries.items()
    }
    resolvers = {name: Resolver(geom, model_cfg.resolver).to(dev) for name, geom in geometries.items()}
    restorers = {
        spec.name: ResMLP(model_cfg.value_count, blocks, model_cfg.resmlp_d_ff).to(dev)
        for spec, blocks in zip(model_cfg.lossy_pairs, model_cfg.restorer_blocks, strict=True)
    }
    renderer = ResMLP(
        model_cfg.value_count,
        model_cfg.renderer_blocks,
        model_cfg.resmlp_d_ff,
        projected=True,
    ).to(dev)

    try:
        energizer.load_state_dict(weights["energizer"])
        nn.ModuleDict(resolvers).load_state_dict(weights["resolvers"])
        nn.ModuleDict(restorers).load_state_dict(weights["restorers"])
        renderer.load_state_dict(weights["renderer"])
    except RuntimeError as exc:
        raise IncompatibleCheckpointError(
            f"Run '{run_name}' ({checkpoint_name}) weights do not match clean-core modules: {exc}"
        ) from exc

    for mod in (energizer, renderer, *surrogates.values(), *resolvers.values(), *restorers.values()):
        mod.eval()

    step = int(payload.get("step", 0))
    best_val = payload.get("value") if "value" in payload else payload.get("best")
    best_metric = float(best_val) if isinstance(best_val, (int, float)) else None

    return LoadedRun(
        run_name=run_name,
        checkpoint_name=checkpoint_name,
        step=step,
        best_metric=best_metric,
        model_config=model_cfg,
        geometries=geometries,
        energizer=energizer,
        surrogates=surrogates,
        resolvers=resolvers,
        restorers=restorers,
        renderer=renderer,
        log_path=log_path,
        device=dev,
    )


@dataclass(frozen=True)
class RunLogData:
    """Parsed SQLite metric history + session configs."""

    series: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]
    sessions: list[dict[str, Any]]

    def get(self, split: str, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        return self.series.get((split, name))

    def latest(self, split: str, name: str) -> tuple[int, float] | None:
        item = self.series.get((split, name))
        if item is None or len(item[0]) == 0:
            return None
        return int(item[0][-1]), float(item[1][-1])


def read_run_log(log_path: Path | None) -> RunLogData:
    """Read all metric series and session metadata from ``log.sqlite``."""
    if log_path is None or not log_path.is_file():
        return RunLogData(series={}, sessions=[])
    conn = sqlite3.connect(f"file:{log_path}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT split, name, step, value FROM metrics ORDER BY split, name, step").fetchall()
        sess_rows = conn.execute(
            "SELECT session, started, start_step, config_json FROM sessions ORDER BY session"
        ).fetchall()
    finally:
        conn.close()

    grouped: dict[tuple[str, str], tuple[list[int], list[float]]] = {}
    for split, name, step, value in rows:
        steps, vals = grouped.setdefault((split, name), ([], []))
        steps.append(int(step))
        vals.append(float(value))

    series = {k: (np.asarray(v[0], dtype=np.int64), np.asarray(v[1], dtype=np.float64)) for k, v in grouped.items()}
    sessions = []
    for sid, started, start_step, cfg_json in sess_rows:
        try:
            cfg = json.loads(cfg_json)
        except json.JSONDecodeError:
            cfg = {}
        sessions.append({"session": sid, "started": started, "start_step": start_step, "config": cfg})
    return RunLogData(series=series, sessions=sessions)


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

    for spec in run.model_config.lossy_pairs:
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

            # Per-sample DIB entropy.
            dibs_cpu = code.dibs.cpu()
            for row in dibs_cpu:
                cnts = torch.bincount(row, minlength=k_max).float()
                probs = cnts / cnts.sum().clamp_min(1.0)
                mask = probs > 0
                dib_bits_list.append(np.array([float(-(probs[mask] * probs[mask].log2()).sum())]))

            # Aggregate source histogram.
            source_counts += torch.bincount(code.sources.cpu().flatten(), minlength=n_dim)

            # DIB error breakdown.
            wrong_cpu = (pred_p != code.probes).cpu().numpy()  # (B, C)
            dibs_np = dibs_cpu.numpy()
            for d in range(k_max):
                m = dibs_np == d
                dib_hist[d] += int(m.sum())
                dib_err[d] += int((m & wrong_cpu).sum())

            # Lane occupancy & duplicate probe collisions.
            bucket_idx = np.arange(c_count, dtype=np.int64)[None, :]
            lanes = (bucket_idx - dibs_np) % c_count  # (B, C)
            pred_p_np = pred_p.cpu().numpy()
            for b_i in range(bsz):
                lane_counts = np.bincount(lanes[b_i], minlength=c_count)
                occ_per_bucket = np.minimum(lane_counts[lanes[b_i]], p_count)
                for occ_val in range(1, p_count + 1):
                    m = occ_per_bucket == occ_val
                    occ_hist[occ_val] += int(m.sum())
                    occ_err[occ_val] += int((m & wrong_cpu[b_i]).sum())
                # Count same-lane pairs and how many collided on the same predicted probe.
                for lane_id in np.flatnonzero(lane_counts >= 2):
                    idx_in_lane = np.flatnonzero(lanes[b_i] == lane_id)
                    m_l = len(idx_in_lane)
                    dup_pairs_total += m_l * (m_l - 1) // 2
                    ps = pred_p_np[b_i, idx_in_lane]
                    for u in range(m_l):
                        for v in range(u + 1, m_l):
                            if ps[u] == ps[v]:
                                dup_pairs_hit += 1

            # Error rate & energy share by within-image |a| rank decile (0 = largest |a|, 9 = smallest |a|).
            abs_a = code.amplitudes.abs().float().cpu().numpy()
            amp_sq_np = amp_sq.cpu().numpy()
            order_desc = np.argsort(-abs_a, axis=-1)
            ranks = np.empty_like(order_desc)
            rows_idx = np.arange(bsz)[:, None]
            ranks[rows_idx, order_desc] = np.arange(c_count)[None, :]
            deciles = np.minimum((ranks * 10) // c_count, 9)
            for dec in range(10):
                m = deciles == dec
                rank_dec_total[dec] += int(m.sum())
                mw = m & wrong_cpu
                rank_dec_err[dec] += int(mw.sum())
                rank_dec_err_energy[dec] += float(amp_sq_np[mw].sum())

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
                "H(dib) bits": round(t.mean_dib_bits, 3),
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
            "H(dib) bits": 0.0,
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
    geom = run.geometries[tier_name]
    x = bundle.signals[sample_pos : sample_pos + 1].to(run.device)
    e = bundle.energies[sample_pos : sample_pos + 1].to(run.device)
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


# ---------------------------------------------------------------------------
# Plotting helpers (each creates a standalone Matplotlib Figure)
# ---------------------------------------------------------------------------


def _style_ax(ax: Any, *, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.7)


def plot_rd_curve(bundle: InspectionBundle, compare: InspectionBundle | None = None) -> Figure:
    """Rate–Distortion curve: LPAP & Oracle vs continuous exact PCA@k."""
    fig = Figure(figsize=(11.5, 4.4), dpi=120)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.45, 1.0]})

    ks = np.arange(1, len(bundle.pca_curve) + 1)
    mask = ks <= min(768, len(ks))
    ax1.plot(ks[mask], bundle.pca_curve[mask] * 1e3, color="#64748b", lw=2.0, label="Exact PCA@k")

    c_effs = [t.mean_c_eff for t in bundle.tiers.values()]
    mses = [t.mean_mse * 1e3 for t in bundle.tiers.values()]
    oracles = [t.mean_oracle_mse * 1e3 for t in bundle.tiers.values()]
    ax1.plot(c_effs, mses, "-o", color="#2563eb", lw=2.2, ms=7, label=f"{bundle.run.run_name} (rec)")
    ax1.plot(c_effs, oracles, "--s", color="#10b981", lw=1.6, ms=5.5, label=f"{bundle.run.run_name} (oracle)")

    for t in bundle.tiers.values():
        ax1.annotate(
            f"{t.name}\n({t.delta_vs_pca_pct:+.1f}%)",
            (t.mean_c_eff, t.mean_mse * 1e3),
            textcoords="offset points",
            xytext=(6, 8),
            fontsize=8,
            color="#1e3a8a",
        )

    if compare is not None:
        c2 = [t.mean_c_eff for t in compare.tiers.values()]
        m2 = [t.mean_mse * 1e3 for t in compare.tiers.values()]
        ax1.plot(c2, m2, "-^", color="#dc2626", lw=1.9, ms=6.5, label=f"{compare.run.run_name} (rec)")

    ax1.set_yscale("log")
    ax1.set_xlabel("Effective rate $C_{\\mathrm{eff}} = C \\cdot (16 + H(\\mathrm{dib})) / 16$")
    ax1.set_ylabel("Reconstruction MSE ($\\times 10^{-3}$, log scale)")
    ax1.set_title("Rate–Distortion vs Exact PCA")
    ax1.legend(frameon=False, fontsize=8.5)
    _style_ax(ax1)

    # Panel 2: Error decomposition per tier.
    names = list(bundle.tiers.keys())
    x = np.arange(len(names))
    oracle_vals = np.array([bundle.tiers[n].mean_oracle_mse * 1e3 for n in names])
    res_gap_vals = np.array([(bundle.tiers[n].mean_mse - bundle.tiers[n].mean_oracle_mse) * 1e3 for n in names])
    pca_vals = np.array([bundle.tiers[n].pca_at_mean_ceff_mse * 1e3 for n in names])

    w = 0.36
    ax2.bar(x - w / 2, oracle_vals, width=w, color="#10b981", label="LPAP Oracle")
    ax2.bar(
        x - w / 2, np.maximum(res_gap_vals, 0.0), bottom=oracle_vals, width=w, color="#f59e0b", label="Resolver penalty"
    )
    ax2.bar(x + w / 2, pca_vals, width=w, color="#94a3b8", label="PCA@C_eff")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("MSE ($\\times 10^{-3}$)")
    ax2.set_title("Oracle vs Resolver Penalty vs PCA")
    ax2.legend(frameon=False, fontsize=8.5)
    _style_ax(ax2)

    fig.tight_layout()
    return fig


def plot_training_curves(
    log_data: RunLogData,
    *,
    run_label: str = "run",
    compare_log: RunLogData | None = None,
    compare_label: str | None = None,
    tier_names: list[str] | None = None,
) -> Figure:
    """2×2 dashboard: val MSE, accuracies, DIB entropy + train rec_w, train losses."""
    tiers = tier_names or ["c128_k16", "c256_k24", "c512_k32"]
    fig = Figure(figsize=(12.0, 7.6), dpi=120)
    axes = fig.subplots(2, 2)
    ax_mse, ax_acc, ax_dib, ax_loss = axes.flat

    # 1. Val rec MSE per tier + mean.
    for name in [*tiers, "lossless"]:
        s = log_data.get("validation", f"rec/{name}")
        if s is not None:
            ax_mse.plot(s[0], s[1] * 1e3, color=TIER_COLORS.get(name, "#334155"), lw=1.7, label=name)
        if compare_log is not None:
            s2 = compare_log.get("validation", f"rec/{name}")
            if s2 is not None:
                ax_mse.plot(s2[0], s2[1] * 1e3, color=TIER_COLORS.get(name, "#334155"), lw=1.2, ls="--", alpha=0.65)
    mean_s = log_data.get("validation", "rec/mean")
    if mean_s is not None:
        ax_mse.plot(mean_s[0], mean_s[1] * 1e3, color="#0f172a", lw=2.2, label=f"mean ({run_label})")
    raw_s = log_data.get("validation", "raw/rec/mean")
    if raw_s is not None:
        ax_mse.plot(raw_s[0], raw_s[1] * 1e3, color="#94a3b8", lw=1.2, ls=":", label="raw (pre-EMA)")
    if compare_log is not None:
        m2 = compare_log.get("validation", "rec/mean")
        if m2 is not None:
            ax_mse.plot(m2[0], m2[1] * 1e3, color="#dc2626", lw=1.8, ls="--", label=f"mean ({compare_label or 'cmp'})")
    ax_mse.set_yscale("log")
    ax_mse.set_title("Validation Reconstruction MSE ($\\times 10^{-3}$)")
    ax_mse.set_xlabel("Step")
    ax_mse.legend(frameon=False, fontsize=7.5, ncol=2)
    _style_ax(ax_mse)

    # 2. Resolver acc & wAcc + Surrogate wAcc.
    for name in tiers:
        color = TIER_COLORS.get(name, "#334155")
        s_acc = log_data.get("validation", f"res_acc/{name}")
        s_wacc = log_data.get("validation", f"res_wacc/{name}")
        s_swacc = log_data.get("validation", f"surr_wacc/{name}")
        if s_acc is not None:
            ax_acc.plot(s_acc[0], s_acc[1] * 100, color=color, lw=1.8, label=f"{name} res_acc")
        if s_wacc is not None:
            ax_acc.plot(s_wacc[0], s_wacc[1] * 100, color=color, lw=1.2, ls="--", alpha=0.8)
        if s_swacc is not None:
            ax_acc.plot(s_swacc[0], s_swacc[1] * 100, color=color, lw=1.0, ls=":", alpha=0.7)
        if compare_log is not None:
            c_acc = compare_log.get("validation", f"res_acc/{name}")
            if c_acc is not None:
                ax_acc.plot(c_acc[0], c_acc[1] * 100, color=color, lw=1.1, ls="-.", alpha=0.55)
    ax_acc.set_title("Val Accuracies (solid=res_acc, dashed=res_wacc, dotted=surr_wacc)")
    ax_acc.set_xlabel("Step")
    ax_acc.set_ylabel("%")
    ax_acc.legend(frameon=False, fontsize=7.5)
    _style_ax(ax_acc)

    # 3. Val H(dib) + train adaptive L2 weights (twin axis).
    dib_handles: list[Any] = []
    for name in tiers:
        color = TIER_COLORS.get(name, "#334155")
        s_dib = log_data.get("validation", f"dib_bits/{name}")
        if s_dib is not None:
            (line,) = ax_dib.plot(s_dib[0], s_dib[1], color=color, lw=1.8, label=name)
            dib_handles.append(line)
        if compare_log is not None:
            c_dib = compare_log.get("validation", f"dib_bits/{name}")
            if c_dib is not None:
                ax_dib.plot(c_dib[0], c_dib[1], color=color, lw=1.2, ls="--", alpha=0.6)
    ax_dib.set_title(r"DIB Entropy $H(\mathrm{dib})$ + train $w$ (dotted)")
    ax_dib.set_xlabel("Step")
    ax_dib.set_ylabel("Bits")
    _style_ax(ax_dib)

    ax_w = ax_dib.twinx()
    w_handles: list[Any] = []
    for name in tiers:
        color = TIER_COLORS.get(name, "#334155")
        s_w = log_data.get("train", f"rec_w/{name}")
        if s_w is not None:
            (line,) = ax_w.plot(s_w[0], s_w[1], color=color, lw=1.2, ls=":", alpha=0.85, label=f"$w$ {name}")
            w_handles.append(line)
        if compare_log is not None:
            c_w = compare_log.get("train", f"rec_w/{name}")
            if c_w is not None:
                ax_w.plot(c_w[0], c_w[1], color=color, lw=1.0, ls="-.", alpha=0.45)
    ax_w.set_ylabel(r"Train $w$ (multiplicative dib update)")
    ax_w.axhline(1.0, color="#94a3b8", lw=0.8, ls="--", alpha=0.7)
    ax_w.spines["top"].set_visible(False)
    if dib_handles or w_handles:
        ax_dib.legend(handles=[*dib_handles, *w_handles], frameon=False, fontsize=7.5, loc="best")

    # 4. Train losses & grad norms.
    for key, lbl, color in [
        ("loss/res_ce", "res_ce", "#2563eb"),
        ("loss/enc_res_ce", "enc_res_ce", "#7c3aed"),
        ("grad_norm/rec", "grad_norm/rec", "#059669"),
        ("grad_norm/res", "grad_norm/res", "#d97706"),
    ]:
        s = log_data.get("train", key)
        if s is not None:
            ax_loss.plot(s[0], s[1], color=color, lw=1.3, alpha=0.85, label=lbl)
    ax_loss.set_yscale("log")
    ax_loss.set_title("Train Losses & Pre-Clip Grad Norms")
    ax_loss.set_xlabel("Step")
    ax_loss.legend(frameon=False, fontsize=8)
    _style_ax(ax_loss)

    fig.tight_layout()
    return fig


def plot_reconstruction_panel(bundle: InspectionBundle, sample_pos: int) -> Figure:
    """3-row comparison (LPAP / PCA@C_eff / 4x |LPAP error|) across all tiers."""
    tier_list = list(bundle.tiers.values())
    ncols = 1 + len(tier_list) + 1
    fig = Figure(figsize=(2.4 * ncols, 6.8), dpi=120)
    axes = fig.subplots(3, ncols)

    orig = hilbert_unflatten(bundle.signals[sample_pos : sample_pos + 1])[0].numpy()
    ll = hilbert_unflatten(bundle.lossless_recons[sample_pos : sample_pos + 1])[0].numpy()

    # Column 0: Original.
    axes[0, 0].imshow(orig, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title(f"Original\nidx={int(bundle.sample_indices[sample_pos])}", fontsize=8.5)
    axes[1, 0].axis("off")
    axes[2, 0].axis("off")
    axes[0, 0].set_ylabel("LPAP", fontsize=9, fontweight="bold")

    for col, t in enumerate(tier_list, start=1):
        rec = hilbert_unflatten(t.recons[sample_pos : sample_pos + 1])[0].numpy()
        k_pca = max(1, min(bundle.signals.shape[-1], int(round(float(t.c_eff[sample_pos])))))
        pca_img = hilbert_unflatten(bundle.pca_ref.reconstruct(bundle.signals[sample_pos : sample_pos + 1], k_pca))[
            0
        ].numpy()
        pca_mse = float(np.mean((pca_img - orig) ** 2))
        lpap_mse = float(t.mse[sample_pos])
        delta = 100.0 * (lpap_mse - pca_mse) / max(pca_mse, 1e-12)
        err = np.clip(np.abs(rec - orig) * 4.0, 0.0, 1.0)

        axes[0, col].imshow(np.clip(rec, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, col].set_title(
            f"{t.name}\nMSE {lpap_mse * 1e3:.2f}e-3 ({delta:+.1f}%)\nacc {t.res_acc[sample_pos] * 100:.1f}% | H={t.dib_bits[sample_pos]:.2f}b",
            fontsize=7.8,
        )
        axes[1, col].imshow(np.clip(pca_img, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, col].set_title(f"PCA@{k_pca}\nMSE {pca_mse * 1e3:.2f}e-3", fontsize=7.8)
        axes[2, col].imshow(err, cmap="inferno", vmin=0.0, vmax=1.0)
        axes[2, col].set_title(f"4x |err|\noracle {t.oracle_mse[sample_pos] * 1e3:.2f}e-3", fontsize=7.8)

    # Last column: Lossless.
    ll_mse = float(bundle.lossless_mse[sample_pos])
    axes[0, -1].imshow(np.clip(ll, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, -1].set_title(f"lossless\nMSE {ll_mse * 1e3:.2f}e-3", fontsize=8)
    axes[1, -1].axis("off")
    axes[2, -1].imshow(np.clip(np.abs(ll - orig) * 4.0, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
    axes[2, -1].set_title("4x |err|", fontsize=8)

    axes[1, 1].set_ylabel("PCA@C_eff", fontsize=9, fontweight="bold")
    axes[2, 1].set_ylabel("4x |Error|", fontsize=9, fontweight="bold")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    return fig


def plot_energy_spectrum(bundle: InspectionBundle) -> Figure:
    """Energy coordinate std spectrum, keep-rate by rank, and kurtosis distribution."""
    fig = Figure(figsize=(12.0, 3.8), dpi=120)
    ax1, ax2, ax3 = fig.subplots(1, 3)

    order = bundle.energy_rank_order
    ranks = np.arange(len(order))

    ax1.plot(ranks, bundle.energy_std[order], color="#2563eb", lw=1.8)
    ax1.set_yscale("log")
    ax1.set_title(f"Coordinate Std Spectrum (eff_dim = {bundle.energy_eff_dim:.1f})")
    ax1.set_xlabel("Rank (sorted by descending std)")
    ax1.set_ylabel("Std (log scale)")
    _style_ax(ax1)

    # Smoothed keep-rate vs rank per tier.
    win = max(1, len(order) // 64)
    kernel = np.ones(win) / win
    for name, t in bundle.tiers.items():
        kr = t.coord_keep_rate[order]
        smooth = np.convolve(kr, kernel, mode="same")
        ax2.plot(ranks, smooth * 100, color=TIER_COLORS.get(name, "#334155"), lw=1.6, label=name)
    ax2.set_title("Coordinate Selection Rate vs Std Rank")
    ax2.set_xlabel("Rank")
    ax2.set_ylabel("Selected (%)")
    ax2.legend(frameon=False, fontsize=8)
    _style_ax(ax2)

    kurt_clipped = np.clip(bundle.energy_kurtosis[order], 0.0, 40.0)
    ax3.scatter(ranks, kurt_clipped, s=8, alpha=0.55, color="#7c3aed")
    ax3.axhline(3.0, color="#64748b", ls="--", lw=1.0, label="Gaussian (3.0)")
    ax3.set_title("Coordinate Kurtosis (clipped at 40)")
    ax3.set_xlabel("Rank")
    ax3.set_ylabel("Kurtosis")
    ax3.legend(frameon=False, fontsize=8)
    _style_ax(ax3)

    fig.tight_layout()
    return fig


def plot_renderer_atoms(bundle: InspectionBundle, *, start_rank: int = 0, count: int = 64) -> Figure:
    """Render a grid of directional renderer atoms sorted by energy std rank."""
    atoms, meta = compute_renderer_atoms(bundle, start_rank=start_rank, count=count)
    n = len(meta)
    cols = min(8, n)
    rows = math.ceil(n / cols)
    fig = Figure(figsize=(1.45 * cols, 1.55 * rows), dpi=115)
    axes = np.atleast_2d(fig.subplots(rows, cols))

    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i >= n:
            ax.axis("off")
            continue
        img = atoms[i]
        vmax = max(float(np.abs(img).max()), 1e-6)
        ax.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        m = meta[i]
        ax.set_title(f"#{m['rank']} c{m['coord']}\nσ={m['std']:.2f}", fontsize=6.8, pad=2)

    fig.suptitle(
        f"Renderer Atoms — ranks {meta[0]['rank']}..{meta[-1]['rank']} (sorted by energy std)",
        fontsize=10.5,
        y=0.995,
    )
    fig.tight_layout()
    return fig


def plot_resolver_diagnostics(bundle: InspectionBundle, tier_name: str) -> Figure:
    """2×2 Resolver & Cascade panel: DIB, lane occupancy, |a| rank deciles, confidence."""
    t = bundle.tiers[tier_name]
    fig = Figure(figsize=(11.8, 7.2), dpi=120)
    (ax_dib, ax_occ), (ax_rank, ax_conf) = fig.subplots(2, 2)

    # 1. DIB distribution & error rate by DIB.
    ds = np.arange(t.k_max)
    dib_frac = t.dib_hist / max(t.dib_hist.sum(), 1) * 100
    ax_dib.bar(ds, dib_frac, color="#93c5fd", alpha=0.85, label="Bucket share (%)")
    ax_dib.set_xlabel("DIB $d$")
    ax_dib.set_ylabel("Share of buckets (%)", color="#1d4ed8")
    ax_dib.set_title(f"{tier_name}: DIB Distribution & Error Rate (H={t.mean_dib_bits:.2f}b)")
    _style_ax(ax_dib)
    ax_dib_r = ax_dib.twinx()
    valid_d = t.dib_hist >= 10
    ax_dib_r.plot(
        ds[valid_d], t.dib_err_rate[valid_d] * 100, "-o", color="#dc2626", lw=1.8, ms=4.5, label="Error rate (%)"
    )
    ax_dib_r.set_ylabel("Resolver error rate (%)", color="#dc2626")
    ax_dib_r.spines["top"].set_visible(False)

    # 2. Lane occupancy & error rate.
    occs = np.arange(1, t.probe_count + 1)
    occ_frac = t.occ_hist[1:] / max(t.occ_hist[1:].sum(), 1) * 100
    ax_occ.bar(occs, occ_frac, color="#c4b5fd", alpha=0.85)
    ax_occ.set_xlabel("Lane occupancy (surviving buckets from same lane)")
    ax_occ.set_ylabel("Share of buckets (%)", color="#5b21b6")
    ax_occ.set_title(f"Lane Occupancy & Error Rate (dup collision={t.dup_collision_rate * 100:.2f}%)")
    _style_ax(ax_occ)
    ax_occ_r = ax_occ.twinx()
    valid_o = t.occ_hist[1:] >= 10
    ax_occ_r.plot(occs[valid_o], t.occ_err_rate[1:][valid_o] * 100, "-s", color="#dc2626", lw=1.8, ms=4.5)
    ax_occ_r.set_ylabel("Resolver error rate (%)", color="#dc2626")
    ax_occ_r.spines["top"].set_visible(False)

    # 3. Error rate & error energy share by within-image |a| rank decile.
    dec = np.arange(10)
    w = 0.38
    ax_rank.bar(dec - w / 2, t.rank_decile_err_rate * 100, width=w, color="#f59e0b", label="Bucket err rate (%)")
    ax_rank.bar(
        dec + w / 2, t.rank_decile_err_energy_share * 100, width=w, color="#dc2626", label="Share of wrong $a^2$ (%)"
    )
    ax_rank.set_xticks(dec)
    ax_rank.set_xticklabels([f"D{i}" for i in range(10)])
    ax_rank.set_xlabel("Within-image $|a|$ rank decile (D0 = largest $|a|$, D9 = smallest)")
    ax_rank.set_ylabel("%")
    ax_rank.set_title("Errors & Misplaced Energy by Amplitude Rank")
    ax_rank.legend(frameon=False, fontsize=8)
    _style_ax(ax_rank)

    # 4. Confidence histogram (correct vs wrong).
    centers = np.linspace(0.025, 0.975, 20)
    c_norm = t.conf_correct_hist / max(t.conf_correct_hist.sum(), 1) * 100
    w_norm = t.conf_wrong_hist / max(t.conf_wrong_hist.sum(), 1) * 100
    ax_conf.bar(centers, c_norm, width=0.042, alpha=0.65, color="#10b981", label="Correct")
    ax_conf.bar(centers, w_norm, width=0.042, alpha=0.65, color="#dc2626", label="Wrong")
    ax_conf.set_xlabel("Max predicted probability $\\max_p P(p)$")
    ax_conf.set_ylabel("Density (%)")
    ax_conf.set_title("Resolver Confidence Distribution")
    ax_conf.legend(frameon=False, fontsize=8.5)
    _style_ax(ax_conf)

    fig.tight_layout()
    return fig


def plot_single_image_deep_dive(dd: SingleImageDeepDive) -> Figure:
    """Visual breakdown for one image: Original, LPAP, Oracle, PCA@C_eff, and LPAP-Oracle diff."""
    fig = Figure(figsize=(12.2, 3.0), dpi=120)
    axes = fig.subplots(1, 5)
    panels = [
        (dd.signal, f"Original\nidx={dd.dataset_idx}", "gray", 0.0, 1.0),
        (np.clip(dd.lpap_recon, 0, 1), f"LPAP ({dd.tier_name})\nMSE {dd.mse_lpap * 1e3:.2f}e-3", "gray", 0.0, 1.0),
        (np.clip(dd.oracle_recon, 0, 1), f"Oracle Resolver\nMSE {dd.mse_oracle * 1e3:.2f}e-3", "gray", 0.0, 1.0),
        (np.clip(dd.pca_recon, 0, 1), f"PCA@{round(dd.c_eff)}\nMSE {dd.mse_pca_ceff * 1e3:.2f}e-3", "gray", 0.0, 1.0),
        (
            np.clip(np.abs(dd.lpap_recon - dd.oracle_recon) * 5.0, 0, 1),
            f"5x |LPAP − Oracle|\nres err={dd.res_errors} | max d={dd.max_dib}",
            "inferno",
            0.0,
            1.0,
        ),
    ]
    for ax, (img, title, cmap, vmin, vmax) in zip(axes, panels, strict=True):
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    return fig
