"""Unit and integration tests for the hard Top-K energy bottleneck."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from lpap.bottleneck import (
    TopKBottleneck,
    bernoulli_mask_entropy_bits,
    topk_comb_mask_bits,
    topk_cutoff,
)
from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.inspector.analyze import analyze_run, inspect_single_image, summary_rows
from lpap.inspector.load import load_run
from lpap.inspector.pca import fit_or_load_pca_ref
from lpap.model import build_modules
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ConfigError, ModelConfig, from_dict, load, load_model, to_dict
from lpap.runtime.hub import ArtifactStore
from lpap.surrogate import SurrogateConfig
from lpap.train import LPAPTask, TrainConfig, train, verify_model_match


def _small_topk_model(ks: tuple[int, ...] = (9, 19, 33)) -> ModelConfig:
    return ModelConfig(
        value_count=64,
        transform_blocks=2,
        restorer_blocks=tuple(1 for _ in ks),
        resmlp_d_ff=64,
        surrogate=SurrogateConfig(tau=(0.05,), tau_min=(0.01,), grad_scale=0.2),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, sinkhorn_iters=2),
        pairs=(
            PairSpec("c8_k4", 8, 4, 1),
            PairSpec("lossless", 64, 1, None),
        ),
        bottleneck="topk",
        topk_ks=ks,
    )


def test_topk_cutoff_forward_and_gradients() -> None:
    torch.manual_seed(0)
    e = torch.randn(6, 64, dtype=torch.float32, requires_grad=True)
    dec, idx = topk_cutoff(e, 13)
    assert dec.dtype == torch.float32
    assert idx.shape == (6, 13)

    # Kept values match exact top-13 by |e| and all other entries are strictly zero.
    assert torch.equal(dec.gather(-1, idx), e.gather(-1, idx))
    kept_mask = torch.zeros_like(e, dtype=torch.bool).scatter(-1, idx, True)
    assert torch.all(dec[~kept_mask] == 0)
    min_kept = e.detach().abs().gather(-1, idx).min(dim=-1).values
    max_dropped = e.detach().abs().masked_fill(kept_mask, -1.0).max(dim=-1).values
    assert torch.all(min_kept >= max_dropped)

    # Exact subgradient flows strictly through the kept indices.
    weights = torch.randn_like(dec)
    (dec * weights).sum().backward()
    assert e.grad is not None
    assert torch.allclose(e.grad[kept_mask], weights[kept_mask])
    assert torch.all(e.grad[~kept_mask] == 0)

    with pytest.raises(ValueError, match="k must"):
        topk_cutoff(e, 0)
    with pytest.raises(ValueError, match="k must"):
        topk_cutoff(e, 65)


def test_topk_entropy_accounting_identities() -> None:
    # Combinatorial subset bits match exact log2(C(N, k)).
    assert topk_comb_mask_bits(1024, 118) == pytest.approx(math.log2(math.comb(1024, 118)))
    assert topk_comb_mask_bits(1024, 513) == pytest.approx(math.log2(math.comb(1024, 513)))

    # Fixed mask (p_i in {0, 1}) has zero Bernoulli entropy -> collapses to Matryoshka (0 mask bits).
    fixed = torch.cat([torch.ones(118), torch.zeros(1024 - 118)])
    assert float(bernoulli_mask_entropy_bits(fixed)) == pytest.approx(0.0, abs=1e-6)

    # Uniform mask (p_i = k/N) has exact entropy N * H_2(k/N) >= log2(C(N, k)).
    p = 118.0 / 1024.0
    uniform = torch.full((1024,), p)
    expected = 1024.0 * (-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))
    assert float(bernoulli_mask_entropy_bits(uniform)) == pytest.approx(expected, rel=1e-5)
    assert expected >= topk_comb_mask_bits(1024, 118)


def test_model_config_topk_validation_and_backcompat() -> None:
    topk_cfg = load_model({"bottleneck": "topk", "matryoshka_cutoffs": None, "topk_ks": [118, 243, 513]})
    assert topk_cfg.is_topk
    assert not topk_cfg.is_matryoshka
    assert topk_cfg.topk_specs == (("k118", 118), ("k243", 243), ("k513", 513))
    assert topk_cfg.lossy_tier_names == ("k118", "k243", "k513")

    # Backwards compatibility: existing Matryoshka checkpoint dicts omit topk_ks.
    mat_cfg = load_model({"bottleneck": "matryoshka", "matryoshka_cutoffs": [151, 294, 577], "topk_ks": None})
    mat_dict = to_dict(mat_cfg)
    mat_dict.pop("topk_ks")
    assert from_dict(ModelConfig, mat_dict) == mat_cfg

    # Reject invalid combinations and cross-field mixing.
    with pytest.raises(ConfigError, match="topk_ks"):
        load_model({"bottleneck": "topk", "matryoshka_cutoffs": None, "topk_ks": None})
    with pytest.raises(ConfigError, match="topk_ks"):
        load_model({"bottleneck": "lpap", "matryoshka_cutoffs": None, "topk_ks": [118, 243, 513]})
    with pytest.raises(ConfigError, match="matryoshka_cutoffs"):
        load_model({"bottleneck": "topk", "matryoshka_cutoffs": [151, 294, 577], "topk_ks": [118, 243, 513]})
    with pytest.raises(ConfigError, match="topk_ks"):
        load_model({"bottleneck": "matryoshka", "matryoshka_cutoffs": [151, 294, 577], "topk_ks": [118, 243, 513]})
    with pytest.raises(ConfigError, match="strictly increasing"):
        load_model({"bottleneck": "topk", "matryoshka_cutoffs": None, "topk_ks": [200, 200, 500]})
    with pytest.raises(ConfigError, match="restorer_blocks"):
        load_model({"bottleneck": "topk", "matryoshka_cutoffs": None, "topk_ks": [118, 243]})


def test_topk_modules_training_resume_and_inspector(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = _small_topk_model((9, 19, 33))
    modules = build_modules(model, device=device)
    assert isinstance(modules.bottleneck, TopKBottleneck)
    assert len(modules.surrogates) == 0
    assert len(modules.resolvers) == 0
    assert len(modules.geometries) == 0
    assert set(modules.restorers.keys()) == {"k9", "k19", "k33"}

    # Training step, validation, gallery, and checkpoint round-trip.
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(13))
    ds = ImageSet(raw, device)
    cfg = load(TrainConfig, "train", {"batch_size": 8, "compile": False, "validation_batches": 2, "gallery_samples": 4})

    task = LPAPTask(model, cfg, ds, device=device)
    assert set(task._clip_groups.keys()) == {"transform", "restorer"}

    step_m = task.train_step()
    assert "rec/mean" in step_m
    assert "rec/k9" in step_m and "rec/k19" in step_m and "rec/k33" in step_m
    assert "kept_share/k9" in step_m and "mask_bits/k9" in step_m and "c_eff/k9" in step_m
    assert "c_eff_comb/k9" in step_m and "support_entropy/k9" in step_m and "active_coords/k9" in step_m
    assert "loss/surr_ce" not in step_m
    assert "loss/res_ce" not in step_m
    assert "loss/enc_res_ce" not in step_m
    assert "grad_norm/transform" in step_m and "grad_norm/restorer" in step_m
    assert "grad_norm/surr" not in step_m and "grad_norm/res" not in step_m

    val_m = task.validate()
    assert val_m["rec/lossless"] < 1e-9
    assert val_m["c_eff/k9"] >= 9.0
    assert val_m["c_eff_comb/k9"] == pytest.approx(9.0 + topk_comb_mask_bits(64, 9) / 16.0)
    assert val_m["kept_share/k9"] <= val_m["kept_share/k19"] <= val_m["kept_share/k33"] <= 1.0001

    gal = tmp_path / "gallery.png"
    task.gallery(gal)
    assert gal.is_file() and gal.stat().st_size > 0

    # Cross-bottleneck checkpoint mismatches are rejected (vs both LPAP and Matryoshka).
    w = task.weights()
    assert "surrogates" not in w and "resolvers" not in w and "lane_hashes" not in w
    verify_model_match(w, model, label="topk")
    mat_same_dim = ModelConfig(
        value_count=64,
        transform_blocks=2,
        restorer_blocks=(1, 1, 1),
        resmlp_d_ff=64,
        surrogate=model.surrogate,
        resolver=model.resolver,
        pairs=model.pairs,
        bottleneck="matryoshka",
        matryoshka_cutoffs=(9, 19, 33),
    )
    with pytest.raises(ConfigError, match="mismatch"):
        verify_model_match(w, mat_same_dim, label="cross-mat")

    # End-to-end train() + inspector load & analyze_run on saved Top-K best.pt.
    img_path = tmp_path / "images.pt"
    torch.save({"images": raw}, img_path)
    result = train(
        tmp_path,
        run="topk-smoke",
        upload=False,
        images_path=img_path,
        device=device,
        model_overrides={
            "value_count": 64,
            "transform_blocks": 2,
            "restorer_blocks": [1, 1, 1],
            "resmlp_d_ff": 64,
            "bottleneck": "topk",
            "matryoshka_cutoffs": None,
            "topk_ks": [9, 19, 33],
            "pairs": [{"name": "lossless", "bucket_count": 64, "k_max": 1, "permutation_seed": None}],
        },
        overrides={
            "batch_size": 8,
            "compile": False,
            "validation_batches": 1,
            "gallery_samples": 4,
            "run.steps": 4,
            "run.log_every": 2,
            "run.validate_every": 2,
            "run.checkpoint_every": 4,
            "run.upload_every": 4,
        },
    )
    assert result.step == 4

    loaded = load_run(ArtifactStore(tmp_path, None), "topk-smoke", checkpoint_name="best.pt", device=device)
    assert loaded.model_config.is_topk
    pca_ref = fit_or_load_pca_ref(ds)
    bundle = analyze_run(loaded, ds, pca_ref, split="validation", n_samples=4, batch_size=4)
    assert list(bundle.tiers.keys()) == ["k9", "k19", "k33"]
    assert bundle.tiers["k9"].mean_c_eff >= 9.0
    assert bundle.tiers["k9"].coord_keep_rate.sum() == pytest.approx(9.0, abs=1e-5)
    assert bundle.lossless_mean_mse < 1e-9
    rows = summary_rows(bundle)
    assert [r["Tier"] for r in rows] == ["k9", "k19", "k33", "lossless"]

    dive = inspect_single_image(bundle, 0, "k19")
    assert dive.c_eff == pytest.approx(bundle.tiers["k19"].mean_c_eff)
    assert dive.res_errors == 0


def test_cross_bottleneck_transform_transfer_and_freeze(tmp_path: Path) -> None:
    device = torch.device("cpu")
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(29))
    img_path = tmp_path / "images.pt"
    torch.save({"images": raw}, img_path)

    # Stage 1: tiny Top-K run producing best.pt.
    train(
        tmp_path,
        run="topk-src",
        upload=False,
        images_path=img_path,
        device=device,
        model_overrides={
            "value_count": 64,
            "transform_blocks": 2,
            "restorer_blocks": [1, 1],
            "resmlp_d_ff": 64,
            "bottleneck": "topk",
            "matryoshka_cutoffs": None,
            "topk_ks": [9, 19],
            "pairs": [{"name": "lossless", "bucket_count": 64, "k_max": 1, "permutation_seed": None}],
        },
        overrides={
            "batch_size": 8,
            "compile": False,
            "validation_batches": 1,
            "gallery_samples": 4,
            "run.steps": 2,
            "run.log_every": 2,
            "run.validate_every": 2,
            "run.checkpoint_every": 2,
            "run.upload_every": 2,
        },
    )

    src_ckpt = torch.load(tmp_path / "runs" / "topk-src" / "best.pt", map_location=device, weights_only=False)
    src_transform_sd = {k: v.detach().clone() for k, v in src_ckpt["weights"]["transform"].items()}

    # Stage 2: LPAP probe initializing only transform from Top-K and freezing it.
    lpap_model_ov = {
        "value_count": 64,
        "transform_blocks": 2,
        "restorer_blocks": [1, 1],
        "resmlp_d_ff": 64,
        "resolver.hidden_dim": 16,
        "resolver.layer_count": 1,
        "resolver.head_count": 2,
        "surrogate.tau": [0.05, 0.03],
        "surrogate.tau_min": [0.01, 0.01],
        "bottleneck": "lpap",
        "matryoshka_cutoffs": None,
        "topk_ks": None,
        "pairs": [
            {"name": "c8_k4", "bucket_count": 8, "k_max": 4, "permutation_seed": 11},
            {"name": "c16_k4", "bucket_count": 16, "k_max": 4, "permutation_seed": 22},
            {"name": "lossless", "bucket_count": 64, "k_max": 1, "permutation_seed": None},
        ],
    }
    probe_res = train(
        tmp_path,
        run="lpap-probe",
        init_transform_from="topk-src",
        upload=False,
        images_path=img_path,
        device=device,
        model_overrides=lpap_model_ov,
        overrides={
            "batch_size": 8,
            "compile": False,
            "freeze_transform": True,
            "validation_batches": 1,
            "gallery_samples": 4,
            "run.steps": 4,
            "run.log_every": 2,
            "run.validate_every": 2,
            "run.checkpoint_every": 4,
            "run.upload_every": 4,
        },
    )
    assert probe_res.step == 4
    assert "res_wacc/c8_k4" in probe_res.last_validation

    # Transform weights must remain bit-for-bit identical to the Top-K source checkpoint.
    probe_ckpt = torch.load(tmp_path / "runs" / "lpap-probe" / "best.pt", map_location=device, weights_only=False)
    for k, v in probe_ckpt["weights"]["transform"].items():
        assert torch.equal(v, src_transform_sd[k]), f"frozen transform param {k} changed"

    # Mutually exclusive with source, and mismatched transform geometry is rejected.
    with pytest.raises(ConfigError, match="mutually exclusive"):
        train(
            tmp_path,
            run="bad-both",
            source="lpap-probe",
            init_transform_from="topk-src",
            upload=False,
            images_path=img_path,
            device=device,
            model_overrides=lpap_model_ov,
        )
    with pytest.raises(ConfigError, match="transform config mismatch"):
        train(
            tmp_path,
            run="bad-dim",
            init_transform_from="topk-src",
            upload=False,
            images_path=img_path,
            device=device,
            model_overrides={**lpap_model_ov, "transform_blocks": 3},
            overrides={"batch_size": 8, "compile": False, "run.steps": 1},
        )
