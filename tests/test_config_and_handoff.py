"""Config invariants, checkpoint↔ModelConfig consistency, and Phase 3b from_scratch guard tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.pca import PCATeacher
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ConfigError, ModelConfig, StorageConfig, load, to_dict
from lpap.runtime.run import RunConfig
from lpap.stages import phase1, phase2, phase3b
from lpap.stages.phase2 import Phase2Config
from lpap.stages.phase3a import Phase3aConfig, Phase3aTask
from lpap.stages.phase3b import Phase3bConfig, Phase3bTask
from lpap.surrogate import SurrogateConfig


def _base_model(*, d_ff: int = 128) -> ModelConfig:
    return ModelConfig(
        value_count=64,
        pairs=(
            PairSpec("c8_k4", 8, 4, 11),
            PairSpec("c16_k4", 16, 4, 22),
            PairSpec("lossless", 64, 1),
        ),
        rung_widths=(16, 32, 64),
        lifter_blocks=(1, 1, 1),
        restorer_blocks=(1, 1),
        renderer_blocks=1,
        energizer_blocks=1,
        resmlp_d_ff=d_ff,
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
    )


def test_model_config_rejects_bad_pair_order_and_rung_widths():
    common = dict(
        value_count=64,
        renderer_blocks=1,
        energizer_blocks=1,
        resmlp_d_ff=128,
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
    )

    # Last pair is not lossless.
    with pytest.raises(ConfigError, match="lossless"):
        ModelConfig(
            **common,
            pairs=(PairSpec("lossless", 64, 1), PairSpec("c8_k4", 8, 4, 11)),
            rung_widths=(16, 64),
            lifter_blocks=(1, 1),
            restorer_blocks=(1,),
        )

    # Non-final pair is lossless.
    with pytest.raises(ConfigError, match="lossy"):
        ModelConfig(
            **common,
            pairs=(PairSpec("ll1", 64, 1), PairSpec("ll2", 64, 1)),
            rung_widths=(16, 64),
            lifter_blocks=(1, 1),
            restorer_blocks=(1,),
        )

    # Final rung width != value_count.
    with pytest.raises(ConfigError, match="rung_widths"):
        ModelConfig(
            **common,
            pairs=(PairSpec("c8_k4", 8, 4, 11), PairSpec("lossless", 64, 1)),
            rung_widths=(16, 48),
            lifter_blocks=(1, 1),
            restorer_blocks=(1,),
        )

    # Non-increasing rung widths.
    with pytest.raises(ConfigError, match="strictly increasing"):
        ModelConfig(
            **common,
            pairs=(PairSpec("c8_k4", 8, 4, 11), PairSpec("c16_k4", 16, 4, 22), PairSpec("lossless", 64, 1)),
            rung_widths=(16, 16, 64),
            lifter_blocks=(1, 1, 1),
            restorer_blocks=(1, 1),
        )

    # Non-increasing lossy bucket_counts.
    with pytest.raises(ConfigError, match="bucket_count"):
        ModelConfig(
            **common,
            pairs=(PairSpec("c16_k4", 16, 4, 22), PairSpec("c8_k4", 8, 4, 11), PairSpec("lossless", 64, 1)),
            rung_widths=(16, 32, 64),
            lifter_blocks=(1, 1, 1),
            restorer_blocks=(1, 1),
        )


def test_notify_missing_tocsin_is_silent_noop(monkeypatch: pytest.MonkeyPatch):
    import sys

    from lpap.runtime import notify

    monkeypatch.setitem(sys.modules, "tocsin", None)
    assert notify.enabled() is False
    assert notify.send("title", "body") is False


def test_phase3b_from_scratch_guard(tmp_path: Path):
    model = _base_model()
    raw = torch.randint(0, 256, (32, 1, 8, 8), dtype=torch.uint8)
    dataset = ImageSet(raw, torch.device("cpu"))
    cfg3b = Phase3bConfig(
        batch_size=4,
        learning_rate=1e-3,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=1.0,
        ce_loss_weight=1.0,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=2,
        run=RunConfig(
            steps=2,
            budget_minutes=5.0,
            log_every=1,
            validate_every=2,
            checkpoint_every=2,
            upload_every=0,
        ),
    )

    with pytest.raises(ValueError, match="from_scratch"):
        Phase3bTask(model, cfg3b, dataset, device=torch.device("cpu"))

    with pytest.raises(ValueError, match="from_scratch"):
        phase3b.train(tmp_path, run="bad", upload=False, device=torch.device("cpu"))

    # Explicit from_scratch=True succeeds.
    task = Phase3bTask(model, cfg3b, dataset, from_scratch=True, device=torch.device("cpu"))
    assert task.step_count == 0

    # scratch_init="pca" / "pca_direct" initialize energizer/renderer to permuted centered PCA with exact step-0 round-trip.
    x = dataset.batch(dataset.validation[:4])
    pca = PCATeacher.fit(dataset.iter_train(2048), model.rung_widths)
    for init_mode in ("pca", "pca_direct"):
        cfg_pca = load(Phase3bConfig, "phase3b", {"compile": False, "scratch_init": init_mode, "seed": 7})
        pca_task = Phase3bTask(model, cfg_pca, dataset, from_scratch=True, device=torch.device("cpu"))
        with torch.no_grad():
            e = pca_task.energizer(x)
            x_hat = pca_task.renderer(e)
        assert torch.allclose(x_hat, x, atol=1e-5)
        assert torch.allclose(e.sort(dim=-1).values, pca.project(x).sort(dim=-1).values, atol=1e-4)
        metrics = pca_task.train_step()
        assert torch.isfinite(torch.as_tensor(metrics["loss/total"]))

    with pytest.raises(ConfigError, match="scratch_init"):
        load(Phase3bConfig, "phase3b", {"scratch_init": "invalid"})

    # Mixing from_scratch=True with checkpoint weights is rejected.
    with pytest.raises(ValueError, match="from_scratch"):
        Phase3bTask(
            model,
            cfg3b,
            dataset,
            phase2_weights={"model": to_dict(model)},
            from_scratch=True,
            device=torch.device("cpu"),
        )

    # Mixing phase3b_weights with phase2_weights/phase3a_weights or from_scratch is rejected.
    p3b_weights = task.weights()
    with pytest.raises(ValueError, match="exactly one"):
        Phase3bTask(
            model,
            cfg3b,
            dataset,
            phase3b_weights=p3b_weights,
            from_scratch=True,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="exactly one"):
        Phase3bTask(
            model,
            cfg3b,
            dataset,
            phase2_weights=p3b_weights,
            phase3a_weights=p3b_weights,
            phase3b_weights=p3b_weights,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="exactly one"):
        phase3b.train(
            tmp_path,
            run="bad-mix",
            phase2_source="p2",
            phase3a_source="p3a",
            phase3b_source="p3b",
            upload=False,
            device=torch.device("cpu"),
        )


def test_phase3b_continuation_loads_all_weights_and_checks_model(tmp_path: Path):
    device = torch.device("cpu")
    model_a = _base_model(d_ff=128)
    model_b = _base_model(d_ff=192)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(3))
    images_path = tmp_path / "images.pt"
    torch.save({"images": raw}, images_path)

    # Run a 2-step from-scratch Phase 3b run to produce a real best.pt checkpoint.
    common_overrides = {
        "batch_size": 8,
        "learning_rate": 1e-3,
        "warmup_steps": 1,
        "validation_batches": 1,
        "compile": False,
        "gallery_samples": 2,
        "run": {
            "steps": 2,
            "budget_minutes": 5.0,
            "log_every": 1,
            "validate_every": 2,
            "checkpoint_every": 2,
            "upload_every": 2,
        },
    }
    phase3b.train(
        tmp_path,
        run="p3b-s1",
        from_scratch=True,
        overrides=common_overrides,
        model_overrides=to_dict(model_a),
        upload=False,
        images_path=images_path,
        device=device,
    )
    saved = torch.load(tmp_path / "runs" / "p3b-s1" / "best.pt", map_location="cpu", weights_only=False)["weights"]

    # Continuation via Phase3bTask copies all five module families and starts at step 0.
    cfg3b = load(Phase3bConfig, "phase3b", common_overrides)
    cont = Phase3bTask(model_a, cfg3b, ImageSet(raw, device), phase3b_weights=saved, device=device)
    assert cont.step_count == 0
    for key in ("energizer", "surrogates", "resolvers", "restorers", "renderer"):
        for name, tensor in saved[key].items():
            assert torch.equal(cont.weights()[key][name], tensor), f"mismatch in {key}.{name}"

    # Mismatched ModelConfig is rejected.
    with pytest.raises(ConfigError, match="mismatch"):
        Phase3bTask(model_b, cfg3b, ImageSet(raw, device), phase3b_weights=saved, device=device)

    # End-to-end phase3b.train continuation from run name succeeds.
    res = phase3b.train(
        tmp_path,
        run="p3b-s2",
        phase3b_source="p3b-s1",
        overrides=common_overrides,
        model_overrides=to_dict(model_a),
        upload=False,
        images_path=images_path,
        device=device,
    )
    assert res.step == 2
    assert res.reason == "target"


def test_checkpoint_model_config_mismatch_raises(tmp_path: Path):
    device = torch.device("cpu")
    model_a = _base_model(d_ff=128)
    model_b = _base_model(d_ff=192)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    dataset = ImageSet(raw, device)
    storage = StorageConfig(artifacts_repo="unused", images_bucket="unused", images_remote="unused")

    # Save PCA under model_a, attempt to load in Phase 2 under model_b.
    p1 = phase1.fit_on_dataset(
        dataset, root=tmp_path, run="p1", model=model_a, storage=storage, upload=False, device=device
    )
    with pytest.raises(ConfigError, match="mismatch"):
        phase2.train(
            tmp_path,
            run="p2-bad",
            teacher_source=p1.path,
            model_overrides=to_dict(model_b),
            overrides={"batch_size": 8, "compile": False},
            upload=False,
            images_path=tmp_path / "unused.pt",
            device=device,
        )

    # Direct task-level checks for Phase 3a and Phase 3b.
    pca = PCATeacher.fit(dataset.iter_train(16), model_a.rung_widths)
    p2_task = phase2.Phase2Task(
        model_a,
        phase2.Phase2Config(
            batch_size=8,
            learning_rate=1e-3,
            warmup_steps=1,
            min_lr_ratio=0.1,
            weight_decay=0.0,
            grad_clip=1.0,
            ce_loss_weight=1.0,
            validation_batches=1,
            seed=0,
            compile=False,
            gallery_samples=2,
            run=RunConfig(
                steps=1,
                budget_minutes=5.0,
                log_every=1,
                validate_every=1,
                checkpoint_every=1,
                upload_every=0,
            ),
        ),
        dataset,
        pca,
        device=device,
    )
    p2_weights = p2_task.weights()

    cfg3a = load(Phase3aConfig, "phase3a", {"batch_size": 8, "compile": False})
    with pytest.raises(ConfigError, match="mismatch"):
        Phase3aTask(model_b, cfg3a, dataset, p2_weights, device=device)

    p3a_task = Phase3aTask(model_a, cfg3a, dataset, p2_weights, device=device)
    p3a_weights = p3a_task.weights()

    cfg3b = load(Phase3bConfig, "phase3b", {"batch_size": 8, "compile": False})
    with pytest.raises(ConfigError, match="mismatch"):
        Phase3bTask(
            model_b,
            cfg3b,
            dataset,
            phase2_weights=p2_weights,
            phase3a_weights=p3a_weights,
            device=device,
        )


def test_lr_schedules_and_config_validation():
    from types import SimpleNamespace

    from lpap.runtime.optim import learning_rate

    def _cfg(schedule: str | None, *, lr: float = 1e-4, warmup: int = 10, steps: int = 110, min_ratio: float = 0.1):
        return SimpleNamespace(
            schedule=schedule,
            learning_rate=lr,
            warmup_steps=warmup,
            min_lr_ratio=min_ratio,
            run=SimpleNamespace(steps=steps),
        )

    # Constant (WSD stable): warms up, then holds LR even past run.steps.
    c_const = _cfg("constant", lr=4e-6, warmup=10, steps=50)
    assert learning_rate(c_const, 0) == pytest.approx(4e-7)
    assert learning_rate(c_const, 9) == pytest.approx(4e-6)
    assert learning_rate(c_const, 10) == pytest.approx(4e-6)
    assert learning_rate(c_const, 1000) == pytest.approx(4e-6)

    # Linear (WSD cooldown): zero-warmup immediate decay to min_lr_ratio.
    c_lin = _cfg("linear", lr=4e-6, warmup=0, steps=100, min_ratio=0.125)
    assert learning_rate(c_lin, 0) == pytest.approx(4e-6)
    assert learning_rate(c_lin, 50) == pytest.approx(4e-6 * (1.0 + 0.125) / 2.0)
    assert learning_rate(c_lin, 100) == pytest.approx(5e-7)
    assert learning_rate(c_lin, 200) == pytest.approx(5e-7)

    # Cosine (default when schedule is None) matches explicit "cosine".
    c_none = _cfg(None, lr=1e-5, warmup=10, steps=110, min_ratio=0.1)
    c_cos = _cfg("cosine", lr=1e-5, warmup=10, steps=110, min_ratio=0.1)
    for s in (0, 5, 10, 60, 110):
        assert learning_rate(c_none, s) == pytest.approx(learning_rate(c_cos, s))
    assert learning_rate(c_cos, 60) == pytest.approx(1e-5 * 0.55)
    assert learning_rate(c_cos, 110) == pytest.approx(1e-6)

    with pytest.raises(ValueError, match="unknown LR schedule"):
        learning_rate(_cfg("bogus"), 0)
    with pytest.raises(ConfigError, match="schedule"):
        load(Phase3bConfig, "phase3b", {"schedule": "bogus"})
    with pytest.raises(ConfigError, match="ema_decay"):
        load(Phase3bConfig, "phase3b", {"ema_decay": 1.0})


def test_phase3b_ema_and_load_optimizer_branch(tmp_path: Path):
    device = torch.device("cpu")
    model = _base_model(d_ff=128)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(5))
    images_path = tmp_path / "images.pt"
    torch.save({"images": raw}, images_path)

    stable_overrides = {
        "batch_size": 8,
        "learning_rate": 1e-3,
        "warmup_steps": 1,
        "schedule": "constant",
        "ema_decay": 0.5,
        "weight_decay": 0.01,
        "validation_batches": 1,
        "compile": False,
        "gallery_samples": 2,
        "run": {
            "steps": 4,
            "budget_minutes": 5.0,
            "log_every": 2,
            "validate_every": 4,
            "checkpoint_every": 4,
            "upload_every": 4,
        },
    }
    res_stable = phase3b.train(
        tmp_path,
        run="p3b-stable",
        from_scratch=True,
        overrides=stable_overrides,
        model_overrides=to_dict(model),
        upload=False,
        images_path=images_path,
        device=device,
    )
    assert "raw/rec/mean" in res_stable.last_validation

    best_ckpt = torch.load(tmp_path / "runs" / "p3b-stable" / "best.pt", map_location="cpu", weights_only=False)
    last_ckpt = torch.load(tmp_path / "runs" / "p3b-stable" / "last.pt", map_location="cpu", weights_only=False)
    raw_w = last_ckpt["task"]["weights"]
    ema_w = last_ckpt["task"]["ema"]
    key = next(iter(raw_w["energizer"]))
    # best.pt stores EMA weights, which differ from raw training weights in last.pt.
    assert torch.equal(best_ckpt["weights"]["energizer"][key], ema_w["energizer"][key])
    assert not torch.equal(raw_w["energizer"][key], ema_w["energizer"][key])

    # Branching with load_optimizer=True from best.pt (no optimizer state) fails clearly.
    with pytest.raises(ValueError, match="no optimizer state"):
        phase3b.train(
            tmp_path,
            run="p3b-bad-opt",
            phase3b_source="p3b-stable",
            load_optimizer=True,
            checkpoint_file="best.pt",
            overrides=stable_overrides,
            model_overrides=to_dict(model),
            upload=False,
            images_path=images_path,
            device=device,
        )

    # Branching with load_optimizer=True defaults to last.pt and preserves raw weights, AdamW moments, and EMA.
    cool_overrides = {
        **stable_overrides,
        "learning_rate": 5e-4,
        "warmup_steps": 0,
        "schedule": "linear",
        "weight_decay": 0.02,
        "run": {**stable_overrides["run"], "steps": 2, "validate_every": 2, "checkpoint_every": 2},
    }
    cool_cfg = load(Phase3bConfig, "phase3b", cool_overrides)
    cool_task = Phase3bTask(
        model,
        cool_cfg,
        ImageSet(raw, device),
        phase3b_weights=raw_w,
        phase3b_optimizer=last_ckpt["task"]["optimizer"],
        phase3b_ema=ema_w,
        device=device,
    )
    assert cool_task.optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.02)
    assert cool_task.optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
    first_param = cool_task.all_params[0]
    assert cool_task.optimizer.state[first_param]["step"] == 4
    # Task exposes EMA weights via weights() and raw weights via state_dict()["weights"].
    assert torch.equal(cool_task.weights()["energizer"][key], ema_w["energizer"][key])
    assert torch.equal(cool_task.state_dict()["weights"]["energizer"][key], raw_w["energizer"][key])

    res_cool = phase3b.train(
        tmp_path,
        run="p3b-cool",
        phase3b_source="p3b-stable",
        load_optimizer=True,
        overrides=cool_overrides,
        model_overrides=to_dict(model),
        upload=False,
        images_path=images_path,
        device=device,
    )
    assert res_cool.step == 2
    assert res_cool.reason == "target"


def test_ce_weight_power_l1_vs_l2_and_validation() -> None:
    from lpap.losses import amplitude_weights, probe_ce
    from lpap.lpap import ExactCode

    code = ExactCode(
        amplitudes=torch.tensor([[0.1, 2.0]]),
        dibs=torch.tensor([[0, 0]]),
        probes=torch.tensor([[0, 1]]),
        sources=torch.tensor([[0, 1]]),
        local_classes=torch.tensor([[0, 1]]),
    )
    assert torch.allclose(amplitude_weights(code, power=1.0), torch.tensor([[0.1, 2.0]]))
    assert torch.allclose(amplitude_weights(code, power=2.0), torch.tensor([[0.01, 4.0]]))

    # Wrong on small amplitude (0.1), confident & right on large amplitude (2.0): L1 CE must exceed L2 CE.
    logits = torch.tensor([[[-3.0, 3.0], [-3.0, 3.0]]])
    assert probe_ce(logits, code, power=1.0) > probe_ce(logits, code, power=2.0)

    assert load(Phase2Config, "phase2").ce_weight_power == 1.0
    assert load(Phase3bConfig, "phase3b").ce_weight_power == 1.0
    with pytest.raises(ConfigError, match="ce_weight_power"):
        load(Phase2Config, "phase2", {"ce_weight_power": -0.5})
    with pytest.raises(ConfigError, match="ce_weight_power"):
        load(Phase3bConfig, "phase3b", {"ce_weight_power": -1.0})

    # Verify Phase3bTask passes ce_weight_power through to surrogate_ce and probe_ce.
    model = _base_model(d_ff=64)
    raw = torch.randint(0, 256, (32, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(7))
    ds = ImageSet(raw, "cpu")
    base_ov = {"batch_size": 8, "compile": False, "validation_batches": 1, "gallery_samples": 2}
    torch.manual_seed(0)
    t_l1 = Phase3bTask(
        model,
        load(Phase3bConfig, "phase3b", {**base_ov, "ce_weight_power": 1.0}),
        ds,
        from_scratch=True,
        device=torch.device("cpu"),
    )
    torch.manual_seed(0)
    t_l2 = Phase3bTask(
        model,
        load(Phase3bConfig, "phase3b", {**base_ov, "ce_weight_power": 2.0}),
        ds,
        from_scratch=True,
        device=torch.device("cpu"),
    )
    batch = ds.batch(ds.train[:8])
    _, m1 = t_l1.compute_batch_loss(batch)
    _, m2 = t_l2.compute_batch_loss(batch)
    assert not torch.isclose(m1["loss/res_ce"], m2["loss/res_ce"])
    assert not torch.isclose(m1["loss/surr_ce"], m2["loss/surr_ce"])


def test_phase2_and_phase3b_scratch_start_with_matched_orthogonal_identity() -> None:
    device = torch.device("cpu")
    model = _base_model(d_ff=64)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    ds = ImageSet(raw, device)
    x = ds.batch(ds.train[:8])

    # Phase 2: lift_0 and renderer start as matched orthogonal inverses, and all delta lifters start at zero.
    pca = PCATeacher.fit(ds.iter_train(16), model.rung_widths)
    p2_cfg = load(Phase2Config, "phase2", {"batch_size": 8, "compile": False, "seed": 42})
    p2 = phase2.Phase2Task(model, p2_cfg, ds, pca, device=device)
    residuals, _ = pca.residuals_and_targets(x)
    prefixes = p2.lifters(residuals)
    assert not torch.allclose(prefixes[0], residuals[0], atol=1e-2)
    assert torch.allclose(p2.renderer(prefixes[0]), residuals[0], atol=1e-5)
    assert torch.allclose(p2.renderer(prefixes[-1]), residuals[0], atol=1e-5)

    # Phase 3b from_scratch: energizer and renderer start as matched orthogonal inverses (lossless MSE ≈ 0).
    p3b_cfg = load(Phase3bConfig, "phase3b", {"batch_size": 8, "compile": False, "seed": 42})
    p3b = Phase3bTask(model, p3b_cfg, ds, from_scratch=True, device=device)
    e = p3b.energizer(x)
    assert not torch.allclose(e, x, atol=1e-2)
    assert torch.allclose(p3b.renderer(e), x, atol=1e-5)
    _, metrics = p3b.compute_batch_loss(x)
    assert float(metrics["rec/lossless"]) < 1e-10
