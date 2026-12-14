"""Focused tests for the clean-core LPAP inspector backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from matplotlib.figure import Figure

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.inspector import (
    IncompatibleCheckpointError,
    analyze_run,
    compute_renderer_atoms,
    fit_or_load_pca_ref,
    inspect_single_image,
    list_available_runs,
    load_run,
    plot_energy_spectrum,
    plot_rd_curve,
    plot_reconstruction_panel,
    plot_renderer_atoms,
    plot_resolver_diagnostics,
    plot_single_image_deep_dive,
    plot_training_curves,
    rank_samples,
    summary_rows,
)
from lpap.resolver import ResolverConfig
from lpap.runtime import checkpoint
from lpap.runtime.config import ModelConfig
from lpap.runtime.hub import ArtifactStore
from lpap.runtime.run import RunConfig
from lpap.runtime.run import run as run_loop
from lpap.surrogate import SurrogateConfig
from lpap.train import GradClipConfig, LPAPTask, TrainConfig


def _tiny_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
        pairs=(
            PairSpec("c8_k4", 8, 4),
            PairSpec("c16_k4", 16, 4),
            PairSpec("lossless", 64, 1),
        ),
        transform_blocks=1,
        restorer_blocks=(1, 1),
        resmlp_d_ff=32,
        surrogate=SurrogateConfig(tau=(0.05,)),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, sinkhorn_iters=4),
    )


def _tiny_dataset() -> ImageSet:
    gen = torch.Generator().manual_seed(42)
    imgs = torch.randint(0, 256, (64, 1, 8, 8), dtype=torch.uint8, generator=gen)
    return ImageSet(imgs, device="cpu")


def _tiny_train_config() -> TrainConfig:
    return TrainConfig(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=1,
        min_lr_ratio=0.1,
        schedule="constant",
        ema_decay=0.9,
        weight_decay=0.0,
        beta2=0.95,
        grad_clip=GradClipConfig.uniform(1.0),
        enc_res_ce_weight=0.01,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=2,
        run=RunConfig(
            name="inspector-tiny",
            steps=2,
            budget_minutes=5.0,
            log_every=1,
            validate_every=2,
            checkpoint_every=2,
            upload_every=100,
        ),
    )


def test_pca_ref_fit_cache_and_monotonic_curve(tmp_path: Path) -> None:
    dataset = _tiny_dataset()
    cache = tmp_path / "pca_ref.pt"
    ref1 = fit_or_load_pca_ref(dataset, cache_path=cache)
    assert cache.is_file()
    ref2 = fit_or_load_pca_ref(dataset, cache_path=cache)
    assert torch.allclose(ref1.components, ref2.components)

    val_signals = dataset.batch(dataset.validation)
    curve = ref1.mse_curve(val_signals)
    assert curve.shape == (64,)
    assert np.all(np.diff(curve) <= 1e-6)
    assert curve[-1] < 1e-5

    recon_16 = ref1.reconstruct(val_signals, 16)
    mse_16 = float((recon_16 - val_signals).square().mean())
    assert abs(mse_16 - float(curve[15])) < 1e-5


def test_inspector_end_to_end_analysis_and_plots(tmp_path: Path) -> None:
    dataset = _tiny_dataset()
    model = _tiny_model()
    cfg = _tiny_train_config()
    store = ArtifactStore(tmp_path, repo_id=None)

    task = LPAPTask(model, cfg, dataset, device=torch.device("cpu"))
    run_loop(task, run="tiny-core", config={}, run_config=cfg.run, store=store)

    runs = list_available_runs(store, include_remote=False)
    assert "tiny-core" in runs
    assert "best.pt" in runs["tiny-core"]
    assert "log.sqlite" in runs["tiny-core"]

    loaded = load_run(store, "tiny-core", checkpoint_name="best.pt", device="cpu")
    assert loaded.step == 2
    assert loaded.weights_kind == "eval"
    assert loaded.format_name == "reversible_v1"
    assert set(loaded.geometries) == {"c8_k4", "c16_k4"}

    loaded_last = load_run(store, "tiny-core", checkpoint_name="last.pt", device="cpu")
    assert loaded_last.weights_kind == "ema"
    probe = dataset.batch(dataset.train[:4])
    assert torch.allclose(loaded.energizer(probe), loaded_last.energizer(probe), atol=1e-6)
    assert torch.allclose(loaded.renderer(loaded.energizer(probe)), probe, atol=1e-5)

    pca_ref = fit_or_load_pca_ref(dataset)
    bundle = analyze_run(loaded, dataset, pca_ref, split="train", n_samples=16, batch_size=8)

    rows = summary_rows(bundle)
    assert [r["Tier"] for r in rows] == ["c8_k4", "c16_k4", "lossless"]
    assert bundle.energy_eff_dim > 0.0
    assert len(rank_samples(bundle, "c8_k4", "lpap_wins")) == 16
    assert len(rank_samples(bundle, "c8_k4", "pca_wins")) == 16
    assert len(rank_samples(bundle, "c8_k4", "worst_resolver")) == 16

    atoms, meta = compute_renderer_atoms(bundle, start_rank=0, count=8)
    assert atoms.shape == (8, 8, 8)
    assert len(meta) == 8

    dd = inspect_single_image(bundle, 0, "c8_k4")
    assert dd.signal.shape == (8, 8)
    assert dd.lpap_recon.shape == (8, 8)
    assert 0.0 <= dd.res_acc <= 1.0

    figs = [
        plot_rd_curve(bundle, compare=bundle),
        plot_training_curves(
            bundle.log_data, run_label="tiny", compare_log=bundle.log_data, tier_names=["c8_k4", "c16_k4"]
        ),
        plot_reconstruction_panel(bundle, 0),
        plot_energy_spectrum(bundle),
        plot_renderer_atoms(bundle, start_rank=0, count=8),
        plot_resolver_diagnostics(bundle, "c8_k4"),
        plot_single_image_deep_dive(dd),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)
        assert len(fig.axes) >= 1


def test_load_run_supports_archived_resmlp_v1_checkpoint(tmp_path: Path) -> None:
    from lpap.geometry import PairGeometry
    from lpap.resmlp import ResMLP, tie_orthogonal_init
    from lpap.resolver import Resolver
    from lpap.surrogate import SoftLPAPSurrogate

    dataset = _tiny_dataset()
    store = ArtifactStore(tmp_path, repo_id=None)
    pairs = (PairSpec("c8_k4", 8, 4, 11), PairSpec("c16_k4", 16, 4, 22), PairSpec("lossless", 64, 1))
    lossy = pairs[:-1]
    geoms = {s.name: PairGeometry(s, 64) for s in lossy}
    enc = ResMLP(64, 1, 64, projected=True)
    dec = ResMLP(64, 1, 64, projected=True)
    tie_orthogonal_init(enc, dec, seed=5)
    surr_cfg = SurrogateConfig(tau=(0.05, 0.03), grad_scale=0.2)
    res_cfg = ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, sinkhorn_iters=4, min_log_sig=-4.0)
    surrs = torch.nn.ModuleDict(
        {s.name: SoftLPAPSurrogate(geoms[s.name], surr_cfg, pair_index=i) for i, s in enumerate(lossy)}
    )
    ress = torch.nn.ModuleDict({name: Resolver(g, res_cfg) for name, g in geoms.items()})
    rests = torch.nn.ModuleDict({s.name: ResMLP(64, 1, 64) for s in lossy})

    legacy_model_dict = {
        "value_count": 64,
        "energizer_blocks": 1,
        "restorer_blocks": [1, 1],
        "renderer_blocks": 1,
        "resmlp_d_ff": 64,
        "surrogate": {"tau": [0.05, 0.03], "grad_scale": 0.2},
        "resolver": {"hidden_dim": 16, "layer_count": 1, "head_count": 2, "sinkhorn_iters": 4},
        "pairs": [
            {"name": "c8_k4", "bucket_count": 8, "k_max": 4, "permutation_seed": 11},
            {"name": "c16_k4", "bucket_count": 16, "k_max": 4, "permutation_seed": 22},
            {"name": "lossless", "bucket_count": 64, "k_max": 1, "permutation_seed": None},
        ],
    }
    weights = {
        "model": legacy_model_dict,
        "energizer": enc.state_dict(),
        "surrogates": surrs.state_dict(),
        "resolvers": ress.state_dict(),
        "restorers": rests.state_dict(),
        "renderer": dec.state_dict(),
    }
    checkpoint.save({"step": 42, "value": 0.003, "weights": weights}, store.local("legacy-resmlp", "best.pt"))

    loaded = load_run(store, "legacy-resmlp", checkpoint_name="best.pt", device="cpu")
    assert loaded.format_name == "resmlp_v1"
    assert loaded.step == 42
    pca_ref = fit_or_load_pca_ref(dataset)
    bundle = analyze_run(loaded, dataset, pca_ref, split="train", n_samples=8, batch_size=4)
    assert bundle.lossless_mean_mse < 1e-10
    assert set(bundle.tiers) == {"c8_k4", "c16_k4"}


def test_load_run_rejects_unknown_checkpoint(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path, repo_id=None)
    legacy_path = store.local("legacy-phase1", "best.pt")
    checkpoint.save({"step": 100, "stage": "phase1_pca", "weights": {"basis": torch.zeros(4, 4)}}, legacy_path)

    with pytest.raises(IncompatibleCheckpointError, match="supported loaders"):
        load_run(store, "legacy-phase1", checkpoint_name="best.pt", device="cpu")


def test_vectorized_inspector_helpers_match_reference() -> None:
    from lpap.inspector.analyze import _lane_occupancy_and_duplicates, _per_sample_dib_bits

    rng = np.random.default_rng(7)
    bsz, c_count, k_max, p_count = 12, 16, 4, 4
    dibs_np = rng.integers(0, k_max, size=(bsz, c_count), dtype=np.int64)
    pred_p = rng.integers(0, p_count, size=(bsz, c_count), dtype=np.int64)
    wrong = rng.random((bsz, c_count)) < 0.25
    lanes = (np.arange(c_count, dtype=np.int64)[None, :] - dibs_np) % c_count

    # Reference per-sample DIB entropy.
    ref_bits = []
    for row in dibs_np:
        cnts = np.bincount(row, minlength=k_max).astype(np.float64)
        probs = cnts / cnts.sum()
        m = probs > 0
        ref_bits.append(float(-(probs[m] * np.log2(probs[m])).sum()))
    got_bits = _per_sample_dib_bits(torch.from_numpy(dibs_np), k_max)
    assert np.allclose(got_bits, ref_bits, atol=1e-6)

    # Reference lane occupancy + same-lane duplicate probe pairs.
    ref_occ_hist = np.zeros(p_count + 1, dtype=np.int64)
    ref_occ_err = np.zeros(p_count + 1, dtype=np.int64)
    ref_total = 0
    ref_hit = 0
    for b_i in range(bsz):
        lane_counts = np.bincount(lanes[b_i], minlength=c_count)
        occ_per_bucket = np.minimum(lane_counts[lanes[b_i]], p_count)
        for occ_val in range(1, p_count + 1):
            m = occ_per_bucket == occ_val
            ref_occ_hist[occ_val] += int(m.sum())
            ref_occ_err[occ_val] += int((m & wrong[b_i]).sum())
        for lane_id in np.flatnonzero(lane_counts >= 2):
            idx = np.flatnonzero(lanes[b_i] == lane_id)
            m_l = len(idx)
            ref_total += m_l * (m_l - 1) // 2
            ps = pred_p[b_i, idx]
            for u in range(m_l):
                for v in range(u + 1, m_l):
                    if ps[u] == ps[v]:
                        ref_hit += 1

    got_occ_hist, got_occ_err, got_total, got_hit = _lane_occupancy_and_duplicates(
        lanes, pred_p, wrong, c_count, p_count
    )
    assert np.array_equal(got_occ_hist, ref_occ_hist)
    assert np.array_equal(got_occ_err, ref_occ_err)
    assert got_total == ref_total
    assert got_hit == ref_hit
