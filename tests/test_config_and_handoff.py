"""Config invariants, checkpoint↔ModelConfig consistency, EMA, and continuation tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.losses import probe_ce
from lpap.lpap import ExactCode
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ConfigError, ModelConfig, load, to_dict
from lpap.runtime.optim import learning_rate
from lpap.surrogate import SurrogateConfig
from lpap.train import LPAPTask, TrainConfig, train


def _base_model(*, d_ff: int = 128) -> ModelConfig:
    return ModelConfig(
        value_count=64,
        pairs=(
            PairSpec("c8_k4", 8, 4, 11),
            PairSpec("c16_k4", 16, 4, 22),
            PairSpec("lossless", 64, 1),
        ),
        energizer_blocks=1,
        restorer_blocks=(1, 1),
        renderer_blocks=1,
        resmlp_d_ff=d_ff,
        surrogate=SurrogateConfig(),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
    )


def test_model_config_rejects_bad_pair_order_and_restorer_count() -> None:
    common = dict(
        value_count=64,
        energizer_blocks=1,
        renderer_blocks=1,
        resmlp_d_ff=128,
        surrogate=SurrogateConfig(),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
    )

    with pytest.raises(ConfigError, match="lossless"):
        ModelConfig(
            **common,
            pairs=(PairSpec("lossless", 64, 1), PairSpec("c8_k4", 8, 4, 11)),
            restorer_blocks=(1,),
        )

    with pytest.raises(ConfigError, match="lossy"):
        ModelConfig(
            **common,
            pairs=(PairSpec("ll1", 64, 1), PairSpec("ll2", 64, 1)),
            restorer_blocks=(1,),
        )

    with pytest.raises(ConfigError, match="bucket_count"):
        ModelConfig(
            **common,
            pairs=(PairSpec("c16_k4", 16, 4, 22), PairSpec("c8_k4", 8, 4, 11), PairSpec("lossless", 64, 1)),
            restorer_blocks=(1, 1),
        )

    with pytest.raises(ConfigError, match="restorer_blocks"):
        ModelConfig(
            **common,
            pairs=(PairSpec("c8_k4", 8, 4, 11), PairSpec("lossless", 64, 1)),
            restorer_blocks=(1, 1),
        )

    with pytest.raises(ConfigError, match="surrogate.tau"):
        ModelConfig(
            **{**common, "surrogate": SurrogateConfig(tau=(0.05, 0.03))},
            pairs=(PairSpec("c8_k4", 8, 4, 11), PairSpec("lossless", 64, 1)),
            restorer_blocks=(1,),
        )


def test_notify_missing_tocsin_is_silent_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from lpap.runtime import notify

    monkeypatch.setitem(sys.modules, "tocsin", None)
    assert notify.enabled() is False
    assert notify.send("title", "body") is False


def test_continuation_loads_all_weights_and_checks_model(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model_a = _base_model(d_ff=128)
    model_b = _base_model(d_ff=192)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(3))
    images_path = tmp_path / "images.pt"
    torch.save({"images": raw}, images_path)

    common_overrides = {
        "batch_size": 8,
        "learning_rate": 1e-3,
        "warmup_steps": 1,
        "validation_batches": 1,
        "compile": False,
        "gallery_samples": 2,
        "run": {
            "name": "run-s1",
            "steps": 2,
            "budget_minutes": 5.0,
            "log_every": 1,
            "validate_every": 2,
            "checkpoint_every": 2,
            "upload_every": 2,
        },
    }
    train(
        tmp_path,
        run="run-s1",
        overrides=common_overrides,
        model_overrides=to_dict(model_a),
        upload=False,
        images_path=images_path,
        device=device,
    )
    saved = torch.load(tmp_path / "runs" / "run-s1" / "best.pt", map_location="cpu", weights_only=False)["weights"]

    cfg = load(TrainConfig, "train", common_overrides)
    cont = LPAPTask(model_a, cfg, ImageSet(raw, device), init_weights=saved, device=device)
    assert cont.step_count == 0
    for key in ("energizer", "resolvers", "restorers", "renderer"):
        for name, tensor in saved[key].items():
            assert torch.equal(cont.weights()[key][name], tensor), f"mismatch in {key}.{name}"

    with pytest.raises(ConfigError, match="mismatch"):
        LPAPTask(model_b, cfg, ImageSet(raw, device), init_weights=saved, device=device)

    with pytest.raises(ValueError, match="requires source"):
        train(tmp_path, run="bad-opt", load_optimizer=True, upload=False, images_path=images_path, device=device)

    res = train(
        tmp_path,
        run="run-s2",
        source="run-s1",
        overrides=common_overrides,
        model_overrides=to_dict(model_a),
        upload=False,
        images_path=images_path,
        device=device,
    )
    assert res.step == 2
    assert res.reason == "target"


def test_lr_schedules_and_config_validation() -> None:
    def _cfg(schedule: str | None, *, lr: float = 1e-4, warmup: int = 10, steps: int = 110, min_ratio: float = 0.1):
        return SimpleNamespace(
            schedule=schedule,
            learning_rate=lr,
            warmup_steps=warmup,
            min_lr_ratio=min_ratio,
            run=SimpleNamespace(steps=steps),
        )

    c_const = _cfg("constant", lr=4e-6, warmup=10, steps=50)
    assert learning_rate(c_const, 0) == pytest.approx(4e-7)
    assert learning_rate(c_const, 9) == pytest.approx(4e-6)
    assert learning_rate(c_const, 10) == pytest.approx(4e-6)
    assert learning_rate(c_const, 1000) == pytest.approx(4e-6)

    c_lin = _cfg("linear", lr=4e-6, warmup=0, steps=100, min_ratio=0.125)
    assert learning_rate(c_lin, 0) == pytest.approx(4e-6)
    assert learning_rate(c_lin, 50) == pytest.approx(4e-6 * (1.0 + 0.125) / 2.0)
    assert learning_rate(c_lin, 100) == pytest.approx(5e-7)
    assert learning_rate(c_lin, 200) == pytest.approx(5e-7)

    c_cos = _cfg("cosine", lr=1e-5, warmup=10, steps=110, min_ratio=0.1)
    assert learning_rate(c_cos, 60) == pytest.approx(1e-5 * 0.55)
    assert learning_rate(c_cos, 110) == pytest.approx(1e-6)

    with pytest.raises(ValueError, match="unknown LR schedule"):
        learning_rate(_cfg("bogus"), 0)
    with pytest.raises(ConfigError, match="schedule"):
        load(TrainConfig, "train", {"schedule": "bogus"})
    with pytest.raises(ConfigError, match="ema_decay"):
        load(TrainConfig, "train", {"ema_decay": 1.0})
    with pytest.raises(ConfigError, match="ema_decay"):
        load(TrainConfig, "train", {"ema_decay": -0.1})
    with pytest.raises(ConfigError, match="ce_weight_power"):
        load(TrainConfig, "train", {"ce_weight_power": 1.0})


def test_ema_and_load_optimizer_branch(tmp_path: Path) -> None:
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
            "name": "run-stable",
            "steps": 4,
            "budget_minutes": 5.0,
            "log_every": 2,
            "validate_every": 4,
            "checkpoint_every": 4,
            "upload_every": 4,
        },
    }
    res_stable = train(
        tmp_path,
        run="run-stable",
        overrides=stable_overrides,
        model_overrides=to_dict(model),
        upload=False,
        images_path=images_path,
        device=device,
    )
    assert "raw/rec/mean" in res_stable.last_validation

    best_ckpt = torch.load(tmp_path / "runs" / "run-stable" / "best.pt", map_location="cpu", weights_only=False)
    last_ckpt = torch.load(tmp_path / "runs" / "run-stable" / "last.pt", map_location="cpu", weights_only=False)
    raw_w = last_ckpt["task"]["weights"]
    ema_w = last_ckpt["task"]["ema"]
    key = next(iter(raw_w["energizer"]))
    assert torch.equal(best_ckpt["weights"]["energizer"][key], ema_w["energizer"][key])
    assert not torch.equal(raw_w["energizer"][key], ema_w["energizer"][key])

    with pytest.raises(ValueError, match="no optimizer state"):
        train(
            tmp_path,
            run="run-bad-opt",
            source="run-stable",
            load_optimizer=True,
            checkpoint_file="best.pt",
            overrides=stable_overrides,
            model_overrides=to_dict(model),
            upload=False,
            images_path=images_path,
            device=device,
        )

    cool_overrides = {
        **stable_overrides,
        "learning_rate": 5e-4,
        "warmup_steps": 0,
        "schedule": "linear",
        "weight_decay": 0.02,
        "run": {**stable_overrides["run"], "steps": 2, "validate_every": 2, "checkpoint_every": 2},
    }
    cool_cfg = load(TrainConfig, "train", cool_overrides)
    cool_task = LPAPTask(
        model,
        cool_cfg,
        ImageSet(raw, device),
        init_weights=raw_w,
        init_optimizer=last_ckpt["task"]["optimizer"],
        init_ema=ema_w,
        device=device,
    )
    assert cool_task.optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.02)
    assert cool_task.optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
    first_param = cool_task.all_params[0]
    assert cool_task.optimizer.state[first_param]["step"] == 4
    assert torch.equal(cool_task.weights()["energizer"][key], ema_w["energizer"][key])
    assert torch.equal(cool_task.state_dict()["weights"]["energizer"][key], raw_w["energizer"][key])

    res_cool = train(
        tmp_path,
        run="run-cool",
        source="run-stable",
        load_optimizer=True,
        overrides=cool_overrides,
        model_overrides=to_dict(model),
        upload=False,
        images_path=images_path,
        device=device,
    )
    assert res_cool.step == 2
    assert res_cool.reason == "target"


def test_probe_ce_is_unweighted() -> None:
    code = ExactCode(
        amplitudes=torch.tensor([[0.05, -20.0]]),
        dibs=torch.tensor([[0, 0]]),
        probes=torch.tensor([[0, 1]]),
        sources=torch.tensor([[0, 1]]),
        local_classes=torch.tensor([[0, 1]]),
    )
    logits = torch.tensor([[[-2.0, 2.0], [-1.0, 3.0]]])
    expected = torch.nn.functional.cross_entropy(logits.flatten(0, -2), code.probes.flatten())
    assert torch.isclose(probe_ce(logits, code), expected)


def test_scratch_init_starts_with_matched_orthogonal_identity() -> None:
    device = torch.device("cpu")
    model = _base_model(d_ff=64)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    ds = ImageSet(raw, device)
    x = ds.batch(ds.train[:8])

    cfg = load(TrainConfig, "train", {"batch_size": 8, "compile": False, "seed": 42})
    task = LPAPTask(model, cfg, ds, device=device)
    e = task.energizer(x)
    assert not torch.allclose(e, x, atol=1e-2)
    assert torch.allclose(task.renderer(e), x, atol=1e-5)
    _, metrics = task.compute_batch_loss(x)
    assert float(metrics["rec/lossless"]) < 1e-10
