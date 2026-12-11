"""Tests for lpap.inspector and ArtifactStore extensions (CPU-friendly, synthetic data)."""

from __future__ import annotations

import io
from pathlib import Path

import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.inspector import (
    analyze_energies,
    audit_lane_geometry,
    compute_renderer_atoms,
    evaluate_run,
    find_extreme_images,
    load_run_checkpoint,
    load_run_log,
    pca_mse_curve,
    pca_reconstruct,
    plot_atom_inspector,
    plot_energy_gallery,
    plot_energy_spectrum_and_atoms,
    plot_lane_geometry_and_sudoku,
    plot_rate_distortion,
    plot_reconstruction_gallery,
    plot_resolver_error_breakdown,
    plot_resolver_error_by_rank,
    plot_single_image_deep_dive,
    plot_training_curves,
    run_resolver_diagnostics,
    slot_overlap,
    stitch_logs,
)
from lpap.pca import PCATeacher
from lpap.resolver import ResolverConfig
from lpap.runtime import checkpoint
from lpap.runtime.config import ModelConfig, to_dict
from lpap.runtime.hub import ArtifactStore, load_hf_token
from lpap.runtime.log import MetricLog
from lpap.stages._common import (
    build_energizer,
    build_geometries,
    build_renderer,
    build_resolvers,
    build_restorers,
)
from lpap.surrogate import SurrogateConfig


def _tiny_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
        rung_widths=(16, 32, 64),
        lifter_blocks=(1, 1, 1),
        restorer_blocks=(1, 1),
        renderer_blocks=1,
        energizer_blocks=1,
        resmlp_d_ff=32,
        surrogate=SurrogateConfig(),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
        pairs=(
            PairSpec("c16_k4", bucket_count=16, k_max=4),
            PairSpec("c32_k4", bucket_count=32, k_max=4),
            PairSpec("c64_k1", bucket_count=64, k_max=1),
        ),
    )


def _tiny_dataset(n: int = 80) -> ImageSet:
    gen = torch.Generator().manual_seed(7)
    imgs = torch.randint(0, 256, (n, 1, 8, 8), generator=gen, dtype=torch.uint8)
    return ImageSet(imgs, "cpu")


def _assert_renders_png(fig) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.getvalue().startswith(b"\x89PNG\r\n\x1a\n")


def test_load_hf_token_from_secrets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    secrets = tmp_path / "secrets.toml"
    secrets.write_text('[huggingface]\ntoken = "hf_test_token_123"\n')
    assert load_hf_token(secrets) == "hf_test_token_123"
    monkeypatch.setenv("HF_TOKEN", "hf_env_override")
    assert load_hf_token(secrets) == "hf_env_override"


def test_artifact_store_list_runs_local(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path, repo_id=None)
    (tmp_path / "runs" / "run-a").mkdir(parents=True)
    (tmp_path / "runs" / "run-a" / "best.pt").write_bytes(b"x")
    (tmp_path / "runs" / "run-a" / "log.sqlite").write_bytes(b"y")
    (tmp_path / "runs" / "run-b").mkdir(parents=True)
    (tmp_path / "runs" / "run-b" / "pca.pt").write_bytes(b"z")
    assert store.list_runs(include_remote=False) == {
        "run-a": ["best.pt", "log.sqlite"],
        "run-b": ["pca.pt"],
    }


def test_log_loading_and_stitching(tmp_path: Path) -> None:
    p1 = tmp_path / "s1" / "log.sqlite"
    p2 = tmp_path / "s2" / "log.sqlite"
    log1 = MetricLog(p1, start_step=0, config={"batch_size": 64, "ce_weight": 0.05})
    log1.write(10, "train", {"rec/mean": 0.01, "loss/rec": 0.01, "loss/surr_ce": 0.05, "loss/res_ce": 0.03, "lr": 1e-4})
    log1.write(10, "validation", {"rec/mean": 0.009, "rec/c16_k4": 0.012, "surr_wacc/c16_k4": 0.99, "energy_std": 0.7})
    log1.close()

    log2 = MetricLog(p2, start_step=0, config={"batch_size": 192, "ce_weight": 0.05, "phase3b_source": "s1"})
    log2.write(
        5, "train", {"rec/mean": 0.008, "loss/rec": 0.008, "loss/surr_ce": 0.03, "loss/res_ce": 0.02, "lr": 1e-5}
    )
    log2.write(5, "validation", {"rec/mean": 0.007, "rec/c16_k4": 0.009, "surr_wacc/c16_k4": 0.995, "energy_std": 0.8})
    log2.close()

    r1 = load_run_log(p1, run="s1")
    r2 = load_run_log(p2, run="s2")
    stitched = stitch_logs([r1, r2])
    assert stitched.runs == ("s1", "s2")
    assert stitched.boundaries == ((10, "s2"),)
    steps, vals = stitched.get("validation", "rec/mean")
    assert steps.tolist() == [10.0, 15.0]
    assert vals.tolist() == [0.009, 0.007]
    _assert_renders_png(plot_training_curves(stitched))


def test_pca_mse_curve_matches_direct_reconstruction() -> None:
    ds = _tiny_dataset(120)
    pca = PCATeacher.fit(ds.iter_train(chunk_size=64), (16, 32, 64))
    n_eval = ds.validation.numel()
    curve = pca_mse_curve(pca, ds, n_eval)
    val_x = ds.batch(ds.validation[:n_eval])
    for k in (1, 16, 32, 64):
        direct = float((pca_reconstruct(pca, val_x, k) - val_x).square().mean().item())
        assert abs(curve[k - 1] - direct) < 1e-6


def test_end_to_end_inspect_and_plots(tmp_path: Path) -> None:
    model = _tiny_model()
    ds = _tiny_dataset(200)
    dev = torch.device("cpu")
    geoms = build_geometries(model, dev)
    pca = PCATeacher.fit(ds.iter_train(chunk_size=64), model.rung_widths)

    weights = {
        "stage": "phase3b",
        "model": to_dict(model),
        "energizer": build_energizer(model, dev).state_dict(),
        "resolvers": build_resolvers(model, geoms, dev).state_dict(),
        "restorers": build_restorers(model, dev).state_dict(),
        "renderer": build_renderer(model, dev).state_dict(),
    }
    store = ArtifactStore(tmp_path, repo_id=None)
    checkpoint.save({"step": 100, "best": 0.01, "weights": weights}, store.local("demo-s1", "best.pt"))

    loaded = load_run_checkpoint(store, "demo-s1", filename="best.pt", device=dev)
    assert loaded.has_codec
    assert loaded.surrogates is not None
    assert loaded.step == 100

    # Legacy Transformer-surrogate + pre-R1b Resolver checkpoint still loads cleanly for inspection.
    legacy_model = {
        **to_dict(model),
        "surrogate": {"hidden_dim": 16, "layer_count": 1, "head_count": 2},
        "resolver": {"hidden_dim": 16, "layer_count": 1, "head_count": 2, "enriched_inputs": True},
    }
    legacy_weights = {
        **weights,
        "model": legacy_model,
        "surrogates": {},
        "resolvers": {"c16_k4.head.weight": torch.zeros(1)},
    }
    checkpoint.save({"step": 50, "best": 0.02, "weights": legacy_weights}, store.local("legacy-s1", "best.pt"))
    legacy_loaded = load_run_checkpoint(store, "legacy-s1", filename="best.pt", device=dev)
    assert legacy_loaded.can_energize
    assert not legacy_loaded.has_codec
    assert legacy_loaded.surrogates is None
    assert legacy_loaded.resolvers is None

    n_eval = ds.validation.numel()
    report = evaluate_run(loaded, ds, n_eval=n_eval, batch_size=8, pca=pca)
    assert len(report.tiers) == 3
    assert report.pca_mean_at_ceff is not None

    stats = analyze_energies(loaded, ds, n_eval=n_eval, batch_size=8)
    assert stats.slot_rms.shape == (64,)
    assert stats.slot_std.shape == (64,)
    assert slot_overlap(stats, stats, 16) == 16

    # Renderer atoms perturb by ±sigma_scale * slot_std (independent of DC offset in e_mean).
    dc_energizer = build_energizer(model, dev, projected=False)
    dc_renderer = build_renderer(model, dev, projected=False)
    with torch.no_grad():
        dc_energizer.blocks[0].fc2.bias[0] = 50.0  # huge constant offset on slot 0, zero change to std
    dc_weights = {**weights, "energizer": dc_energizer.state_dict(), "renderer": dc_renderer.state_dict()}
    checkpoint.save({"step": 50, "value": 0.02, "weights": dc_weights}, store.local("legacy-dc", "best.pt"))
    loaded_legacy = load_run_checkpoint(store, "legacy-dc", filename="best.pt", device=dev)
    assert loaded_legacy.best_metric == 0.02
    legacy_stats = analyze_energies(loaded_legacy, ds, n_eval=n_eval, batch_size=8)
    assert legacy_stats.slot_rms[0] > 40.0
    assert legacy_stats.slot_std[0] < 1.0
    rank_of_slot0 = int((legacy_stats.order == 0).nonzero()[0][0])
    atom0 = compute_renderer_atoms(loaded_legacy, legacy_stats, [rank_of_slot0], sigma_scale=2.0)[0]
    # Identity renderer + ±2*slot_std perturbation produces peak ≈ 2 * slot_std[0] (not 2 * slot_rms[0] ≈ 100).
    assert abs(float(abs(atom0).max()) - 2.0 * float(legacy_stats.slot_std[0])) < 1e-4

    picks = find_extreme_images(loaded, ds, pca=pca, n_eval=n_eval, batch_size=8, top_k=4)
    assert len(picks.biggest_wins_vs_pca) == 4

    _assert_renders_png(plot_rate_distortion(report, compare=report))
    _assert_renders_png(plot_reconstruction_gallery(loaded, ds, [0, 1, 2, 3], pca=pca, ceff_k=20))
    _assert_renders_png(plot_energy_gallery(loaded, stats, ds, [0, 1, 2, 3]))
    _assert_renders_png(plot_energy_spectrum_and_atoms(loaded, stats, compare_stats=stats))
    _assert_renders_png(plot_atom_inspector(loaded, stats, ds, rank=0, val_position=0))
    _assert_renders_png(plot_single_image_deep_dive(loaded, stats, ds, val_position=0, pca=pca, ceff_k=20))

    # Resolver error decomposition, lane geometry co-adaptation, and linear Sudoku headroom
    diag = run_resolver_diagnostics(loaded, ds, n_eval=n_eval, n_train=64, batch_size=8, n_null_perms=20)
    assert len(diag.errors.tiers) == 2
    for t_err in diag.errors.tiers:
        if t_err.hard_energy_mse > 0:
            assert abs(sum(c.true_e2_share for c in t_err.categories) - 1.0) < 1e-5
            assert abs(sum(c.true_e2_mean for c in t_err.categories) - t_err.hard_energy_mse) < 1e-6
        if t_err.naive_a2_mse > 0:
            assert abs(sum(c.naive_a2_share for c in t_err.categories) - 1.0) < 1e-5
        if t_err.probe_count == 2:
            assert t_err.category("occ2_third_probe").lane_events == 0
        assert len(t_err.top_lanes) <= 10
        assert len(t_err.worst_val_indices) <= 8
        assert len(t_err.rank_err_rate) == t_err.bucket_count
        assert len(t_err.rank_a2_err) == t_err.bucket_count
        assert abs(sum(t_err.rank_err_rate) / t_err.bucket_count - t_err.error_rate) < 1e-6
        assert abs(sum(t_err.rank_a2_err) - t_err.naive_a2_mse) < 1e-6
        if t_err.error_buckets > 0:
            assert t_err.first_err_rank_median is not None
            assert t_err.first_err_rank_p10 is not None
            assert 0.0 <= t_err.first_err_rank_p10 <= t_err.first_err_rank_median < t_err.bucket_count
        else:
            assert t_err.first_err_rank_median is None
            assert t_err.first_err_rank_p10 is None

    for t_geom in diag.geometry.tiers:
        assert 0.0 <= t_geom.collision_score_pct <= 100.0
        assert t_geom.collision_score_ratio > 0.0
    assert len(diag.sudoku.r2_bands) == 4
    for t_sud in diag.sudoku.tiers:
        assert 0.0 <= t_sud.resolver_occ1_acc <= 1.0
        assert 0.0 <= t_sud.linear_occ1_acc <= 1.0
        if t_sud.linear_rescue_occ1 is not None:
            assert 0.0 <= t_sud.linear_rescue_occ1 <= 1.0

    # Energy-only lane geometry works without codec
    geom_only = audit_lane_geometry(loaded, ds, n_eval=n_eval, batch_size=8, n_null_perms=10)
    assert len(geom_only.tiers) == 2

    _assert_renders_png(plot_resolver_error_breakdown(diag.errors))
    _assert_renders_png(plot_resolver_error_breakdown(diag.errors, compare=diag.errors))
    _assert_renders_png(plot_resolver_error_by_rank(diag.errors))
    _assert_renders_png(plot_resolver_error_by_rank(diag.errors, compare=diag.errors))
    _assert_renders_png(plot_lane_geometry_and_sudoku(diag.geometry, diag.sudoku))
    _assert_renders_png(
        plot_lane_geometry_and_sudoku(
            diag.geometry, diag.sudoku, compare_geom=diag.geometry, compare_sudoku=diag.sudoku
        )
    )
    _assert_renders_png(plot_lane_geometry_and_sudoku(geom_only, None))


def test_artifact_store_fetch_uses_etag_on_refresh(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    class FakeApi:
        def hf_hub_download(self, repo_id: str, filename: str, *, local_dir: Path, force_download: bool) -> str:
            calls.append({"repo_id": repo_id, "filename": filename, "force_download": force_download})
            out = Path(local_dir) / filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"updated")
            return str(out)

    store = ArtifactStore(tmp_path, repo_id=None)
    store.repo_id = "user/repo"
    store.api = FakeApi()  # type: ignore[assignment]

    local_file = store.local("demo-s1", "best.pt")
    local_file.parent.mkdir(parents=True, exist_ok=True)
    local_file.write_bytes(b"cached")

    # Default refresh=False returns cached local copy without contacting HF.
    assert store.fetch("demo-s1", "best.pt") == local_file
    assert calls == []
    assert local_file.read_bytes() == b"cached"

    # refresh=True delegates to hf_hub_download with force_download=False (ETag check).
    assert store.fetch("demo-s1", "best.pt", refresh=True) == local_file
    assert calls == [{"repo_id": "user/repo", "filename": "demo-s1/best.pt", "force_download": False}]
    assert local_file.read_bytes() == b"updated"
