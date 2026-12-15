"""Unit and integration tests for the Matryoshka prefix-cutoff bottleneck."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lpap.bottleneck import MatryoshkaBottleneck, matryoshka_cutoff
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


def _small_matryoshka_model(cutoffs: tuple[int, ...] = (11, 23, 37)) -> ModelConfig:
    return ModelConfig(
        value_count=64,
        transform_blocks=2,
        restorer_blocks=tuple(1 for _ in cutoffs),
        resmlp_d_ff=64,
        surrogate=SurrogateConfig(tau=(0.05,), tau_min=(0.01,), grad_scale=0.2),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, sinkhorn_iters=2),
        pairs=(
            PairSpec("c8_k4", 8, 4, 1),
            PairSpec("lossless", 64, 1, None),
        ),
        bottleneck="matryoshka",
        matryoshka_cutoffs=cutoffs,
    )


def test_matryoshka_cutoff_forward_and_gradients() -> None:
    e = torch.randn(6, 64, dtype=torch.float32, requires_grad=True)
    cut = matryoshka_cutoff(e, 19)
    assert cut.dtype == torch.float32
    assert torch.equal(cut[:, :19], e[:, :19])
    assert torch.all(cut[:, 19:] == 0)

    weights = torch.randn_like(cut)
    (cut * weights).sum().backward()
    assert e.grad is not None
    assert torch.allclose(e.grad[:, :19], weights[:, :19])
    assert torch.all(e.grad[:, 19:] == 0)

    with pytest.raises(ValueError, match="cutoff"):
        matryoshka_cutoff(e, 0)
    with pytest.raises(ValueError, match="cutoff"):
        matryoshka_cutoff(e, 65)


def test_model_config_matryoshka_validation_and_lpap_backcompat() -> None:
    # Explicit LPAP and Matryoshka (non-divisor C_eff cutoffs) configs both validate cleanly.
    lpap_cfg = load_model({"bottleneck": "lpap", "matryoshka_cutoffs": None, "topk_ks": None})
    assert lpap_cfg.bottleneck == "lpap"
    assert not lpap_cfg.is_matryoshka
    assert not lpap_cfg.is_topk
    assert lpap_cfg.lossy_tier_names == ("c128_k16", "c256_k24", "c512_k32")

    mat_cfg = load_model({"bottleneck": "matryoshka", "matryoshka_cutoffs": [151, 294, 577], "topk_ks": None})
    assert mat_cfg.is_matryoshka
    assert mat_cfg.matryoshka_specs == (("m151", 151), ("m294", 294), ("m577", 577))
    assert mat_cfg.lossy_tier_names == ("m151", "m294", "m577")

    # Backwards compatibility: legacy reversible_v1 checkpoint dicts omit bottleneck & cutoff keys.
    legacy_dict = to_dict(lpap_cfg)
    legacy_dict.pop("bottleneck")
    legacy_dict.pop("matryoshka_cutoffs")
    legacy_dict.pop("topk_ks")
    restored = from_dict(ModelConfig, legacy_dict)
    assert restored == lpap_cfg

    # Reject invalid combinations.
    with pytest.raises(ConfigError, match="bottleneck"):
        load_model({"bottleneck": "bogus", "matryoshka_cutoffs": None, "topk_ks": None})
    with pytest.raises(ConfigError, match="matryoshka_cutoffs"):
        load_model({"bottleneck": "matryoshka", "matryoshka_cutoffs": None, "topk_ks": None})
    with pytest.raises(ConfigError, match="matryoshka_cutoffs"):
        load_model({"bottleneck": "lpap", "matryoshka_cutoffs": [151, 294, 577], "topk_ks": None})
    with pytest.raises(ConfigError, match="strictly increasing"):
        load_model({"bottleneck": "matryoshka", "matryoshka_cutoffs": [200, 200, 500], "topk_ks": None})
    with pytest.raises(ConfigError, match="restorer_blocks"):
        load_model({"bottleneck": "matryoshka", "matryoshka_cutoffs": [151, 294], "topk_ks": None})


def test_matryoshka_modules_training_resume_and_inspector(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = _small_matryoshka_model((11, 23, 37))
    modules = build_modules(model, device=device)
    assert isinstance(modules.bottleneck, MatryoshkaBottleneck)
    assert len(modules.surrogates) == 0
    assert len(modules.resolvers) == 0
    assert len(modules.geometries) == 0
    assert set(modules.restorers.keys()) == {"m11", "m23", "m37"}

    # Training step, validation, gallery, and checkpoint round-trip.
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(7))
    ds = ImageSet(raw, device)
    cfg = load(TrainConfig, "train", {"batch_size": 8, "compile": False, "validation_batches": 2, "gallery_samples": 4})

    task = LPAPTask(model, cfg, ds, device=device)
    assert set(task._clip_groups.keys()) == {"transform", "restorer"}

    step_m = task.train_step()
    assert "rec/mean" in step_m
    assert "rec/m11" in step_m and "rec/m23" in step_m and "rec/m37" in step_m
    assert "kept_share/m11" in step_m and "c_eff/m11" in step_m
    assert "loss/surr_ce" not in step_m
    assert "loss/res_ce" not in step_m
    assert "loss/enc_res_ce" not in step_m
    assert "grad_norm/transform" in step_m and "grad_norm/restorer" in step_m
    assert "grad_norm/surr" not in step_m and "grad_norm/res" not in step_m

    val_m = task.validate()
    assert val_m["rec/lossless"] < 1e-9
    assert val_m["c_eff/m11"] == pytest.approx(11.0)
    assert val_m["c_eff/m23"] == pytest.approx(23.0)
    assert val_m["c_eff/m37"] == pytest.approx(37.0)

    gal = tmp_path / "gallery.png"
    task.gallery(gal)
    assert gal.is_file() and gal.stat().st_size > 0

    # Cross-bottleneck checkpoint mismatch is rejected.
    w = task.weights()
    assert "surrogates" not in w and "resolvers" not in w and "lane_hashes" not in w
    verify_model_match(w, model, label="matryoshka")
    lpap_same_dim = ModelConfig(
        value_count=64,
        transform_blocks=2,
        restorer_blocks=(1,),
        resmlp_d_ff=64,
        surrogate=model.surrogate,
        resolver=model.resolver,
        pairs=model.pairs,
        bottleneck="lpap",
    )
    with pytest.raises(ConfigError, match="mismatch"):
        verify_model_match(w, lpap_same_dim, label="cross")

    # End-to-end train() + inspector load & analyze_run on saved Matryoshka best.pt.
    img_path = tmp_path / "images.pt"
    torch.save({"images": raw}, img_path)
    result = train(
        tmp_path,
        run="mat-smoke",
        upload=False,
        images_path=img_path,
        device=device,
        model_overrides={
            "value_count": 64,
            "transform_blocks": 2,
            "restorer_blocks": [1, 1, 1],
            "resmlp_d_ff": 64,
            "bottleneck": "matryoshka",
            "matryoshka_cutoffs": [11, 23, 37],
            "topk_ks": None,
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

    loaded = load_run(ArtifactStore(tmp_path, None), "mat-smoke", checkpoint_name="best.pt", device=device)
    assert loaded.model_config.is_matryoshka
    pca_ref = fit_or_load_pca_ref(ds)
    bundle = analyze_run(loaded, ds, pca_ref, split="validation", n_samples=4, batch_size=4)
    assert list(bundle.tiers.keys()) == ["m11", "m23", "m37"]
    assert bundle.tiers["m11"].mean_c_eff == pytest.approx(11.0)
    assert bundle.lossless_mean_mse < 1e-9
    rows = summary_rows(bundle)
    assert [r["Tier"] for r in rows] == ["m11", "m23", "m37", "lossless"]

    dive = inspect_single_image(bundle, 0, "m23")
    assert dive.c_eff == pytest.approx(23.0)
    assert dive.res_errors == 0
