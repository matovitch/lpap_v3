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
from lpap.runtime import checkpoint
from lpap.runtime.config import ConfigError, ModelConfig, load, to_dict
from lpap.runtime.hub import ArtifactStore
from lpap.runtime.optim import learning_rate
from lpap.runtime.run import RunConfig, load_freshest_checkpoint
from lpap.runtime.run import run as run_loop
from lpap.surrogate import SurrogateConfig
from lpap.train import GradClipConfig, LPAPTask, TrainConfig, train, verify_model_match


def _base_model(*, d_ff: int = 128) -> ModelConfig:
    return ModelConfig(
        value_count=64,
        pairs=(
            PairSpec("c8_k4", 8, 4, 11),
            PairSpec("c16_k4", 16, 4, 22),
            PairSpec("lossless", 64, 1),
        ),
        transform_blocks=1,
        restorer_blocks=(1, 1),
        resmlp_d_ff=d_ff,
        surrogate=SurrogateConfig(),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
    )


def test_model_config_rejects_bad_pair_order_and_restorer_count() -> None:
    common = dict(
        value_count=64,
        transform_blocks=1,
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
    for key in ("transform", "resolvers", "restorers"):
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
    key = "in_mix.skew_param"
    assert torch.equal(best_ckpt["weights"]["transform"][key], ema_w["transform"][key])
    assert not torch.equal(raw_w["transform"][key], ema_w["transform"][key])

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
    assert cool_task.optimizer.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    assert cool_task.optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert cool_task.optimizer.param_groups[1]["lr"] == pytest.approx(5e-4)
    first_param = cool_task.all_params[0]
    assert cool_task.optimizer.state[first_param]["step"] == 4
    assert torch.equal(cool_task.weights()["transform"][key], ema_w["transform"][key])
    assert torch.equal(cool_task.state_dict()["weights"]["transform"][key], raw_w["transform"][key])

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
    e = task.transform(x)
    assert not torch.allclose(e, x, atol=1e-2)
    assert torch.allclose(task.transform.inverse(e), x, atol=1e-5)
    val_metrics = task.validate()
    assert float(val_metrics["rec/lossless"]) < 1e-10


def test_run_and_train_config_numeric_validation() -> None:
    valid_run = dict(
        name="ok",
        steps=10,
        budget_minutes=5.0,
        log_every=1,
        validate_every=5,
        checkpoint_every=5,
        upload_every=5,
    )
    RunConfig(**valid_run)

    for bad_field in ("steps", "log_every", "validate_every", "checkpoint_every", "upload_every"):
        with pytest.raises(ConfigError, match=bad_field):
            RunConfig(**{**valid_run, bad_field: 0})
    with pytest.raises(ConfigError, match="budget_minutes"):
        RunConfig(**{**valid_run, "budget_minutes": 0.0})

    for override, match in [
        ({"batch_size": 0}, "batch_size"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"warmup_steps": -1}, "warmup_steps"),
        ({"min_lr_ratio": 1.5}, "min_lr_ratio"),
        ({"min_lr_ratio": -0.1}, "min_lr_ratio"),
        ({"weight_decay": -0.01}, "weight_decay"),
        ({"beta2": 1.0}, "beta2"),
        ({"beta2": 0.0}, "beta2"),
        ({"grad_clip.transform": -0.05}, "grad_clip.transform"),
        ({"grad_clip.restorer": -0.2}, "grad_clip.restorer"),
        ({"grad_clip.surr": -0.2}, "grad_clip.surr"),
        ({"grad_clip.res": -0.2}, "grad_clip.res"),
        ({"validation_batches": 0}, "validation_batches"),
        ({"gallery_samples": 0}, "gallery_samples"),
    ]:
        with pytest.raises(ConfigError, match=match):
            load(TrainConfig, "train", override)

    default_train = load(TrainConfig, "train")
    assert default_train.learning_rate == pytest.approx(1e-5)
    assert default_train.beta2 == pytest.approx(0.95)
    assert default_train.grad_clip == GradClipConfig(transform=0.05, restorer=0.2, surr=0.2, res=0.2)


def test_scratch_init_is_reproducible_from_config_seed() -> None:
    device = torch.device("cpu")
    model = _base_model(d_ff=64)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    ds = ImageSet(raw, device)
    cfg = load(TrainConfig, "train", {"batch_size": 8, "compile": False, "seed": 1234})

    torch.manual_seed(1)
    task_a = LPAPTask(model, cfg, ds, device=device)
    torch.manual_seed(99999)
    task_b = LPAPTask(model, cfg, ds, device=device)

    wa, wb = task_a.weights(), task_b.weights()
    for section in ("transform", "surrogates", "resolvers", "restorers"):
        for name, tensor in wa[section].items():
            assert torch.equal(tensor, wb[section][name]), f"seed mismatch in {section}.{name}"
    assert float(task_a.train_step()["loss/total"]) == pytest.approx(
        float(task_b.train_step()["loss/total"]), rel=0.0, abs=1e-7
    )


def test_verify_model_match_lane_hashes_and_legacy_compat() -> None:
    device = torch.device("cpu")
    model = _base_model(d_ff=64)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    cfg = load(TrainConfig, "train", {"batch_size": 8, "compile": False, "seed": 7})
    task = LPAPTask(model, cfg, ImageSet(raw, device), device=device)

    w = task.weights()
    assert "lane_hashes" in w
    verify_model_match(w, model, label="current")

    legacy = {k: v for k, v in w.items() if k != "lane_hashes"}
    verify_model_match(legacy, model, label="legacy")

    corrupted = {**w, "lane_hashes": {k: "0" * 64 for k in w["lane_hashes"]}}
    with pytest.raises(ConfigError, match="lane-table hash mismatch"):
        verify_model_match(corrupted, model, label="corrupted")


def test_ensure_repo_creates_private_repo(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class FakeApi:
        def create_repo(self, repo_id: str, **kwargs: object) -> None:
            calls.append((repo_id, kwargs))

    store = ArtifactStore(tmp_path, repo_id=None)
    store.repo_id = "user/lpap-private"
    store.api = FakeApi()  # type: ignore[assignment]
    store._ensure_repo()
    assert calls == [("user/lpap-private", {"private": True, "exist_ok": True})]


def test_load_freshest_checkpoint_picks_higher_step(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    store = ArtifactStore(tmp_path / "local", repo_id=None)

    remote_file = remote_dir / "last.pt"

    def fake_fetch_remote_copy(run: str, filename: str) -> Path | None:
        return remote_file if remote_file.is_file() else None

    def fake_fetch(run: str, filename: str, *, refresh: bool = False) -> Path | None:
        dest = store.local(run, filename)
        if refresh and remote_file.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(remote_file.read_bytes())
        return dest if dest.is_file() else None

    store.api = object()  # type: ignore[assignment]
    store.fetch_remote_copy = fake_fetch_remote_copy  # type: ignore[method-assign]
    store.fetch = fake_fetch  # type: ignore[method-assign]

    # Case 1: remote (step 200) is newer than stale local (step 50) -> picks remote.
    checkpoint.save({"step": 50, "tag": "local"}, store.local("demo", "last.pt"))
    checkpoint.save({"step": 200, "tag": "remote"}, remote_file)
    res = load_freshest_checkpoint(store, "demo", "last.pt")
    assert res is not None
    payload, from_remote = res
    assert from_remote is True
    assert payload["step"] == 200
    assert payload["tag"] == "remote"

    # Case 2: local (step 300) is newer than older remote (step 200) -> keeps local.
    checkpoint.save({"step": 300, "tag": "local_new"}, store.local("demo", "last.pt"))
    res2 = load_freshest_checkpoint(store, "demo", "last.pt")
    assert res2 is not None
    payload2, from_remote2 = res2
    assert from_remote2 is False
    assert payload2["step"] == 300
    assert payload2["tag"] == "local_new"


def test_periodic_upload_failure_warns_and_retries(tmp_path: Path) -> None:
    class StubTask:
        best_metric = "loss"

        def __init__(self) -> None:
            self.step = 0

        def train_step(self) -> dict[str, float]:
            self.step += 1
            return {"loss": 1.0 / self.step}

        def validate(self) -> dict[str, float]:
            return {"loss": 1.0 / max(self.step, 1)}

        def state_dict(self) -> dict[str, int]:
            return {"step": self.step}

        def load_state_dict(self, state: dict[str, int]) -> None:
            self.step = state["step"]

        def weights(self) -> dict[str, int]:
            return {"step": self.step}

    pushes: list[tuple[list[str], str]] = []
    store = ArtifactStore(tmp_path, repo_id=None)

    def flaky_push(run: str, filenames: list[str], message: str) -> bool:
        pushes.append((list(filenames), message))
        if len(pushes) == 1:
            raise RuntimeError("transient 503")
        return True

    store.push = flaky_push  # type: ignore[method-assign]
    run_cfg = RunConfig(
        name="flaky",
        steps=4,
        budget_minutes=5.0,
        log_every=2,
        validate_every=2,
        checkpoint_every=2,
        upload_every=2,
    )
    with pytest.warns(RuntimeWarning, match="transient 503"):
        result = run_loop(StubTask(), run="flaky", config={}, run_config=run_cfg, store=store)

    assert result.step == 4
    assert result.reason == "target"
    # First periodic push failed (leaving best_dirty=True), second periodic push + final push succeeded.
    assert len(pushes) == 3
    assert "best.pt" in pushes[0][0]
    assert "best.pt" in pushes[1][0]


def test_optimizer_decay_split_and_legacy_1group_migration() -> None:
    from lpap.runtime.optim import make_optimizer

    device = torch.device("cpu")
    model = _base_model(d_ff=64)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    cfg = load(TrainConfig, "train", {"batch_size": 8, "compile": False, "weight_decay": 0.01, "seed": 3})
    task = LPAPTask(model, cfg, ImageSet(raw, device), device=device)

    assert len(task.optimizer.param_groups) == 2
    decay_ids = {id(p) for p in task.optimizer.param_groups[0]["params"]}
    no_decay_ids = {id(p) for p in task.optimizer.param_groups[1]["params"]}
    assert task.optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert task.optimizer.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    assert decay_ids.isdisjoint(no_decay_ids)
    assert decay_ids | no_decay_ids == {id(p) for p in task.all_params}

    # Scalars, biases (including 2-D probe_head.bias), norms, and priors must have zero decay.
    for surr in task.surrogates.values():
        assert id(surr.log_tau) in no_decay_ids
    for res in task.resolvers.values():
        assert id(res.mu0) in no_decay_ids
        assert id(res.log_sig0) in no_decay_ids
        assert id(res.evict_scale) in no_decay_ids
        assert id(res.log_temp) in no_decay_ids
        assert id(res.probe_head.bias) in no_decay_ids
        assert id(res.probe_head.weight) in decay_ids
    assert task.transform.in_mix.skew_param is not None
    assert id(task.transform.in_mix.skew_param) in decay_ids
    assert id(task.transform.bias) in no_decay_ids

    # Simulate loading a legacy 1-group AdamW state dict into a fresh 2-group task.
    legacy_opt = make_optimizer(task.all_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss, _ = task.compute_batch_loss(task.dataset.batch(task.dataset.train[:8]))
    loss.backward()
    legacy_opt.step()
    legacy_state = legacy_opt.state_dict()
    assert len(legacy_state["param_groups"]) == 1

    # Capture per-parameter exp_avg from the legacy optimizer for verification.
    expected_exp_avg = {id(p): legacy_opt.state[p]["exp_avg"].clone() for p in task.all_params}
    migrated = LPAPTask(
        model,
        cfg,
        task.dataset,
        init_weights=task.weights(),
        init_optimizer=legacy_state,
        device=device,
    )
    assert len(migrated.optimizer.param_groups) == 2
    assert migrated.optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert migrated.optimizer.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    for orig_p, new_p in zip(task.all_params, migrated.all_params, strict=True):
        assert migrated.optimizer.state[new_p]["step"] == 1
        assert torch.equal(migrated.optimizer.state[new_p]["exp_avg"], expected_exp_avg[id(orig_p)])
