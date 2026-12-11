"""Reusable inspection, evaluation, energy analysis, and plotting for LPAP v3 runs."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from torch import nn

from lpap.codec import decoded_energy, frontend
from lpap.data import IMAGES_LOCAL, ImageSet, ensure_images, hilbert_unflatten, load_images
from lpap.geometry import PairGeometry, PairSpec
from lpap.losses import signal_l2
from lpap.lpap import ExactCode, exact_code
from lpap.pca import PCATeacher
from lpap.runtime import checkpoint
from lpap.runtime.config import ModelConfig, StorageConfig, from_dict, load_model, load_storage
from lpap.runtime.hub import ArtifactStore, load_hf_token
from lpap.stages._common import (
    PCA_FILE,
    autocast,
    build_energizer,
    build_geometries,
    build_lifters,
    build_renderer,
    build_resolvers,
    build_restorers,
    build_surrogates,
    evaluate_tier_exact,
    extract_weights,
    lossless_pair,
    lossy_pairs,
)
from lpap.teacher import Teacher, teacher_from_payload

DEFAULT_LOCAL_ROOT = Path("/tmp/lpap_local")
TIER_COLORS: tuple[str, ...] = ("#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00")


def mse_to_psnr(mse: float) -> float:
    if not math.isfinite(mse) or mse <= 0.0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def open_local_store(
    root: str | Path = DEFAULT_LOCAL_ROOT,
    *,
    storage: StorageConfig | None = None,
    secrets_path: Path | None = None,
) -> ArtifactStore:
    """Create a local-cache ``ArtifactStore`` backed by HF when a token is available."""
    cfg = storage or load_storage()
    token = load_hf_token(secrets_path)
    return ArtifactStore(Path(root), cfg.artifacts_repo if token else None, token=token)


def find_local_images(root: str | Path = DEFAULT_LOCAL_ROOT, *, storage: StorageConfig | None = None) -> Path:
    """Locate a cached ``images_32x32_gray.pt`` locally, or download it into ``root``."""
    root_path = Path(root)
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        root_path / IMAGES_LOCAL,
        DEFAULT_LOCAL_ROOT / IMAGES_LOCAL,
        repo_root / "lpap_root" / IMAGES_LOCAL,
        repo_root.parent / "lpap_v2" / "lpap_root" / IMAGES_LOCAL,
    ]
    for path in candidates:
        if path.is_file():
            return path
    cfg = storage or load_storage()
    return ensure_images(root_path, bucket=cfg.images_bucket, remote=cfg.images_remote)


def load_local_dataset(
    device: torch.device | str,
    *,
    root: str | Path = DEFAULT_LOCAL_ROOT,
    images_path: Path | None = None,
    storage: StorageConfig | None = None,
) -> ImageSet:
    path = images_path or find_local_images(root, storage=storage)
    return ImageSet(load_images(path), device)


# ---------------------------------------------------------------------------
# Metric log loading & multi-run stitching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSession:
    session: int
    started: float
    start_step: int
    config: dict[str, Any]


@dataclass(frozen=True)
class RunLog:
    run: str
    path: Path
    sessions: tuple[RunSession, ...]
    series: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]

    def get(self, split: str, name: str) -> tuple[np.ndarray, np.ndarray]:
        return self.series.get((split, name), (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)))

    @property
    def max_step(self) -> int:
        best = 0
        for steps, _ in self.series.values():
            if steps.size:
                best = max(best, int(steps[-1]))
        return best

    @property
    def latest_config(self) -> dict[str, Any]:
        return self.sessions[-1].config if self.sessions else {}

    def metric_names(self, split: str | None = None) -> list[str]:
        names = {name for sp, name in self.series if split is None or sp == split}
        return sorted(names)


@dataclass(frozen=True)
class StitchedLog:
    runs: tuple[str, ...]
    boundaries: tuple[tuple[int, str], ...]
    series: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]
    logs: tuple[RunLog, ...]

    def get(self, split: str, name: str) -> tuple[np.ndarray, np.ndarray]:
        return self.series.get((split, name), (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)))

    @property
    def label(self) -> str:
        return " -> ".join(self.runs)


def load_run_log(path: str | Path, *, run: str | None = None) -> RunLog:
    """Read all sessions and metric series from a run's ``log.sqlite`` in one pass."""
    db_path = Path(path)
    run_name = run or db_path.parent.name
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        raw_sessions = conn.execute(
            "SELECT session, started, start_step, config_json FROM sessions ORDER BY session"
        ).fetchall()
        sessions = tuple(
            RunSession(session=int(s), started=float(ts), start_step=int(st), config=json.loads(cfg))
            for s, ts, st, cfg in raw_sessions
        )
        rows = conn.execute("SELECT split, name, step, value FROM metrics ORDER BY split, name, step").fetchall()
    finally:
        conn.close()

    buckets: dict[tuple[str, str], tuple[list[float], list[float]]] = {}
    for split, name, step, value in rows:
        key = (str(split), str(name))
        if key not in buckets:
            buckets[key] = ([], [])
        buckets[key][0].append(float(step))
        buckets[key][1].append(float(value))

    series = {
        key: (np.asarray(steps, dtype=np.float64), np.asarray(vals, dtype=np.float64))
        for key, (steps, vals) in buckets.items()
    }
    return RunLog(run=run_name, path=db_path, sessions=sessions, series=series)


def stitch_logs(logs: Sequence[RunLog]) -> StitchedLog:
    """Concatenate ordered continuation runs onto a single cumulative step axis."""
    if not logs:
        return StitchedLog(runs=(), boundaries=(), series={}, logs=())
    offset = 0
    boundaries: list[tuple[int, str]] = []
    combined: dict[tuple[str, str], tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for idx, log in enumerate(logs):
        if idx > 0:
            boundaries.append((offset, log.run))
        for key, (steps, vals) in log.series.items():
            if not steps.size:
                continue
            shifted = steps + offset
            if key not in combined:
                combined[key] = ([], [])
            combined[key][0].append(shifted)
            combined[key][1].append(vals)
        offset += log.max_step
    merged = {
        key: (np.concatenate(step_chunks), np.concatenate(val_chunks))
        for key, (step_chunks, val_chunks) in combined.items()
    }
    return StitchedLog(
        runs=tuple(log.run for log in logs),
        boundaries=tuple(boundaries),
        series=merged,
        logs=tuple(logs),
    )


def infer_parent_chain(log: RunLog) -> list[str]:
    """Extract an ancestor run name (e.g. ``phase3b_source``) from a run's saved config."""
    cfg = log.latest_config
    for key in ("phase3b_source", "phase3a_source", "phase2_source", "teacher_source"):
        val = cfg.get(key)
        if isinstance(val, str) and val and val != log.run and not val.startswith("phase1"):
            return [val]
    return []


# ---------------------------------------------------------------------------
# Checkpoint & model loading
# ---------------------------------------------------------------------------


@dataclass
class LoadedRun:
    run: str
    filename: str
    stage: str
    step: int | None
    best_metric: float | None
    model: ModelConfig
    device: torch.device
    geometries: dict[str, PairGeometry]
    energizer: nn.Module | None = None
    lifters: nn.Module | None = None
    teacher: Teacher | None = None
    surrogates: nn.ModuleDict | None = None
    resolvers: nn.ModuleDict | None = None
    restorers: nn.ModuleDict | None = None
    renderer: nn.Module | None = None

    @property
    def pca(self) -> PCATeacher | None:
        return self.teacher if isinstance(self.teacher, PCATeacher) else None

    @property
    def lossy_specs(self) -> tuple[PairSpec, ...]:
        return lossy_pairs(self.model)

    @property
    def lossless_spec(self) -> PairSpec:
        return lossless_pair(self.model)

    @property
    def has_codec(self) -> bool:
        return (
            self.can_energize
            and self.resolvers is not None
            and self.restorers is not None
            and self.renderer is not None
        )

    @property
    def can_energize(self) -> bool:
        return self.energizer is not None or (self.lifters is not None and self.teacher is not None)

    @torch.no_grad()
    def energize(self, signal: torch.Tensor) -> torch.Tensor:
        """Produce float32 energies ``(B, N)`` for either Phase 2 (lifters) or Phase 3 (energizer)."""
        if self.energizer is not None:
            return self.energizer(signal).float()
        if self.lifters is not None and self.teacher is not None:
            residuals, _ = self.teacher.residuals_and_targets(signal)
            return self.lifters(residuals)[-1].float()
        raise RuntimeError(f"run {self.run!r} (stage={self.stage}) cannot compute energies")

    @torch.no_grad()
    def reconstruct_lossless(self, energy: torch.Tensor) -> torch.Tensor:
        if self.renderer is None:
            raise RuntimeError(f"run {self.run!r} has no renderer")
        with autocast(self.device):
            return self.renderer(energy).float()

    @torch.no_grad()
    def reconstruct_tier(
        self, energy: torch.Tensor, tier: str
    ) -> tuple[torch.Tensor, torch.Tensor, ExactCode, torch.Tensor, torch.Tensor | None]:
        """Run exact LPAP + resolver + restorer + renderer for one lossy tier.

        Returns ``(recon, restored_energy, code, resolver_logits, surrogate_logits)``.
        """
        if not self.has_codec or self.resolvers is None or self.restorers is None or self.renderer is None:
            raise RuntimeError(f"run {self.run!r} does not contain full codec weights")
        geom = self.geometries[tier]
        tokens = geom.fold(energy.float())
        code = exact_code(energy.float(), geom)
        inputs = frontend(tokens, code, geom, logits=None)
        with autocast(self.device):
            p_logits = self.resolvers[tier](inputs.amplitudes, inputs.dib_weights)
            s_logits = self.surrogates[tier](tokens) if self.surrogates is not None else None
            dec_e = decoded_energy(inputs, p_logits, geom)
            restored = self.restorers[tier](dec_e)
            recon = self.renderer(restored)
        return (
            recon.float(),
            restored.float(),
            code,
            p_logits.float(),
            s_logits.float() if s_logits is not None else None,
        )


def _parse_model_for_inspection(raw: dict[str, Any] | None) -> tuple[ModelConfig, bool]:
    """Parse ``model`` from a checkpoint, tolerating legacy surrogate/resolver keys for read-only inspection."""
    if raw is None:
        return load_model(), False
    patched = dict(raw)
    legacy_surrogate = False
    surr = patched.get("surrogate")
    if isinstance(surr, dict) and "hidden_dim" in surr:
        patched["surrogate"] = {"tau": 0.05, "grad_scale": 0.2, "ckpt_chunk": 0}
        legacy_surrogate = True
    res = patched.get("resolver")
    if isinstance(res, dict):
        res_clean = {k: v for k, v in res.items() if k != "enriched_inputs"}
        res_clean.setdefault("sinkhorn_iters", 8)
        patched["resolver"] = res_clean
    return from_dict(ModelConfig, patched), legacy_surrogate


def load_run_checkpoint(
    store: ArtifactStore,
    run: str,
    *,
    filename: str = "best.pt",
    device: torch.device | str | None = None,
    refresh: bool = False,
) -> LoadedRun:
    """Fetch (if needed) and instantiate a checkpoint for inspection."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fetched = store.fetch(run, filename, refresh=refresh)
    if fetched is None:
        raise FileNotFoundError(f"artifact {run}/{filename} not found locally or remotely")
    payload = checkpoint.load(fetched, map_location="cpu")

    step = int(payload["step"]) if "step" in payload else None
    raw_best = payload.get("best", payload.get("value"))
    best_metric = float(raw_best) if raw_best is not None else None

    # Phase 1 PCA-only artifact (pca.pt)
    if "pca" in payload and "weights" not in payload and "stage" not in payload:
        model, _ = _parse_model_for_inspection(payload.get("model"))
        teacher: Teacher = PCATeacher.from_payload(payload["pca"], device=dev)
        return LoadedRun(
            run=run,
            filename=filename,
            stage="phase1",
            step=step,
            best_metric=best_metric,
            model=model,
            device=dev,
            geometries=build_geometries(model, dev),
            teacher=teacher,
        )

    w = extract_weights(payload)
    stage = str(w.get("stage", "unknown"))
    model, legacy_surrogate = _parse_model_for_inspection(w.get("model"))
    geoms = build_geometries(model, dev)

    energizer = None
    if "energizer" in w:
        energizer = build_energizer(model, dev, projected="in_proj.weight" in w["energizer"])
        energizer.load_state_dict(w["energizer"])
        energizer.eval()

    teacher_loaded: Teacher | None = None
    lifters = None
    if "teacher" in w:
        teacher_loaded = teacher_from_payload(w["teacher"], device=dev)
    if "lifters" in w:
        base_key = f"lifters.{model.pairs[0].name}.in_proj.weight"
        lifters = build_lifters(model, dev, base_projected=base_key in w["lifters"])
        lifters.load_state_dict(w["lifters"])
        lifters.eval()

    surrogates = None
    if "resolvers" in w and not legacy_surrogate:
        surrogates = build_surrogates(model, geoms, dev)
        surrogates.eval()

    resolvers = None
    if "resolvers" in w and any(k.endswith(".probe_head.weight") for k in w["resolvers"]):
        resolvers = build_resolvers(model, geoms, dev)
        resolvers.load_state_dict(w["resolvers"])
        resolvers.eval()

    restorers = None
    if "restorers" in w:
        restorers = build_restorers(model, dev)
        restorers.load_state_dict(w["restorers"])
        restorers.eval()

    renderer = None
    if "renderer" in w:
        renderer = build_renderer(model, dev, projected="in_proj.weight" in w["renderer"])
        renderer.load_state_dict(w["renderer"])
        renderer.eval()

    return LoadedRun(
        run=run,
        filename=filename,
        stage=stage,
        step=step,
        best_metric=best_metric,
        model=model,
        device=dev,
        geometries=geoms,
        energizer=energizer,
        lifters=lifters,
        teacher=teacher_loaded,
        surrogates=surrogates,
        resolvers=resolvers,
        restorers=restorers,
        renderer=renderer,
    )


def load_pca_for_inspection(
    store: ArtifactStore,
    device: torch.device | str,
    *,
    pca_run: str = "phase1-pca",
    refresh: bool = False,
) -> PCATeacher | None:
    path = store.fetch(pca_run, PCA_FILE, refresh=refresh)
    if path is None:
        return None
    payload = checkpoint.load(path, map_location="cpu")
    data = payload["pca"] if "pca" in payload else payload
    return PCATeacher.from_payload(data, device=device)


# ---------------------------------------------------------------------------
# Exact evaluation & PCA apples-to-apples comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TierEval:
    name: str
    bucket_count: int
    k_max: int
    rec: float
    psnr: float
    c_eff: float
    dib_bits: float | None = None
    surr_acc: float | None = None
    surr_wacc: float | None = None
    res_acc: float | None = None
    res_wacc: float | None = None
    kept_share: float | None = None
    support_entropy: float | None = None
    pca_at_c: float | None = None
    pca_at_ceff: float | None = None


@dataclass(frozen=True)
class EvalReport:
    run: str
    filename: str
    n_eval: int
    tiers: tuple[TierEval, ...]
    mean_rec: float
    pca_mean_at_c: float | None
    pca_mean_at_ceff: float | None
    pca_curve_k: np.ndarray | None = None
    pca_curve_mse: np.ndarray | None = None

    def tier(self, name: str) -> TierEval:
        for item in self.tiers:
            if item.name == name:
                return item
        raise KeyError(name)


@torch.no_grad()
def pca_mse_curve(pca: PCATeacher, ds: ImageSet, n_eval: int, *, batch_size: int = 512) -> np.ndarray:
    """Exact PCA reconstruction MSE for every rank ``k = 1..N`` on ``val[:n_eval]``.

    Uses orthonormal Parseval identity: ``MSE(k) = (1/N) * mean_x sum_{j>=k} z_j^2``.
    """
    n_dim = pca.value_count
    sq_sum = torch.zeros(n_dim, device=ds.device, dtype=torch.float64)
    idx = ds.validation[:n_eval]
    for chunk in idx.split(batch_size):
        z = pca.project(ds.batch(chunk)).to(torch.float64)
        sq_sum += z.square().sum(dim=0)
    mean_sq = sq_sum / float(idx.numel())
    # residual[k-1] = sum_{j=k}^{N-1} mean_sq[j] / N
    tail = torch.flip(torch.cumsum(torch.flip(mean_sq, dims=(0,)), dim=0), dims=(0,))
    mse = torch.zeros(n_dim, dtype=torch.float64)
    mse[:-1] = (tail[1:] / float(n_dim)).cpu()
    mse[-1] = 0.0
    return mse.numpy()


@torch.no_grad()
def pca_reconstruct(pca: PCATeacher, signal: torch.Tensor, k: int) -> torch.Tensor:
    """Reconstruct ``signal`` using the top ``k`` principal components."""
    z = pca.project(signal)
    return pca.mean + z[:, :k] @ pca.components[:, :k].T


@torch.no_grad()
def evaluate_run(
    loaded: LoadedRun,
    ds: ImageSet,
    *,
    n_eval: int = 2048,
    batch_size: int = 256,
    pca: PCATeacher | None = None,
) -> EvalReport:
    """Run exact LPAP evaluation across all tiers + apples-to-apples PCA baselines."""
    if not loaded.has_codec or loaded.resolvers is None or loaded.restorers is None or loaded.renderer is None:
        raise RuntimeError(f"run {loaded.run!r} does not contain full codec weights for evaluation")

    idx = ds.validation[:n_eval]
    total_n = int(idx.numel())
    lossy = loaded.lossy_specs
    ll = loaded.lossless_spec

    accum: dict[str, dict[str, float]] = {spec.name: {} for spec in lossy}
    ll_rec_sum = 0.0

    for chunk in idx.split(batch_size):
        b = int(chunk.numel())
        sig = ds.batch(chunk)
        energy = loaded.energize(sig)
        with autocast(loaded.device):
            ll_recon = loaded.renderer(energy)
        ll_rec_sum += float(signal_l2(ll_recon.float(), sig).item()) * b

        for spec in lossy:
            geom = loaded.geometries[spec.name]
            with autocast(loaded.device):
                _, metrics = evaluate_tier_exact(
                    energy,
                    sig,
                    geom,
                    surrogate=loaded.surrogates[spec.name] if loaded.surrogates is not None else None,
                    resolver=loaded.resolvers[spec.name],
                    restorer=loaded.restorers[spec.name],
                    renderer=loaded.renderer,
                )
            bucket = accum[spec.name]
            for key, val in metrics.items():
                bucket[key] = bucket.get(key, 0.0) + float(val.item()) * b

    pca_teacher = pca or loaded.pca
    pca_curve = pca_mse_curve(pca_teacher, ds, total_n) if pca_teacher is not None else None
    pca_k = np.arange(1, loaded.model.value_count + 1) if pca_curve is not None else None

    tiers: list[TierEval] = []
    for spec in lossy:
        avg = {k: v / total_n for k, v in accum[spec.name].items()}
        c_eff = avg["c_eff"]
        pca_c = float(pca_curve[spec.bucket_count - 1]) if pca_curve is not None else None
        ceff_idx = max(1, min(loaded.model.value_count, int(round(c_eff)))) - 1
        pca_ceff = float(pca_curve[ceff_idx]) if pca_curve is not None else None
        tiers.append(
            TierEval(
                name=spec.name,
                bucket_count=spec.bucket_count,
                k_max=spec.k_max,
                rec=avg["rec"],
                psnr=mse_to_psnr(avg["rec"]),
                c_eff=c_eff,
                dib_bits=avg.get("dib_bits"),
                surr_acc=avg.get("surr_acc"),
                surr_wacc=avg.get("surr_wacc"),
                res_acc=avg.get("res_acc"),
                res_wacc=avg.get("res_wacc"),
                kept_share=avg.get("kept_share"),
                support_entropy=avg.get("support_entropy"),
                pca_at_c=pca_c,
                pca_at_ceff=pca_ceff,
            )
        )

    ll_rec = ll_rec_sum / total_n
    tiers.append(
        TierEval(
            name=ll.name,
            bucket_count=ll.bucket_count,
            k_max=ll.k_max,
            rec=ll_rec,
            psnr=mse_to_psnr(ll_rec),
            c_eff=float(ll.bucket_count),
            pca_at_c=0.0 if pca_curve is not None else None,
            pca_at_ceff=0.0 if pca_curve is not None else None,
        )
    )

    mean_rec = sum(t.rec for t in tiers) / len(tiers)
    pca_mean_c = (
        sum(t.pca_at_c for t in tiers if t.pca_at_c is not None) / len(tiers) if pca_curve is not None else None
    )
    pca_mean_ceff = (
        sum(t.pca_at_ceff for t in tiers if t.pca_at_ceff is not None) / len(tiers) if pca_curve is not None else None
    )
    return EvalReport(
        run=loaded.run,
        filename=loaded.filename,
        n_eval=total_n,
        tiers=tuple(tiers),
        mean_rec=mean_rec,
        pca_mean_at_c=pca_mean_c,
        pca_mean_at_ceff=pca_mean_ceff,
        pca_curve_k=pca_k,
        pca_curve_mse=pca_curve,
    )


# ---------------------------------------------------------------------------
# Energy spectrum, selection frequency, and per-image extreme finder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnergyStats:
    run: str
    n_eval: int
    mean: float
    std: float
    kurtosis: float
    eff_dim: float
    quantiles: dict[str, float]
    e_mean: np.ndarray  # (N,)
    slot_std: np.ndarray  # (N,)
    slot_rms: np.ndarray  # (N,)
    order: np.ndarray  # (N,) indices sorting slot_rms descending
    sel_freq: dict[str, np.ndarray]  # tier -> (N,)
    diag_corr: np.ndarray  # (N,) corr(e_i, x_i)
    hist_centers: np.ndarray
    hist_density: np.ndarray
    dead_counts: dict[str, int] = field(default_factory=dict)


@torch.no_grad()
def analyze_energies(
    loaded: LoadedRun,
    ds: ImageSet,
    *,
    n_eval: int = 2048,
    batch_size: int = 256,
) -> EnergyStats:
    """Compute energy distribution, per-slot RMS, LPAP selection frequencies, and pixel correlations."""
    if not loaded.can_energize:
        raise RuntimeError(f"run {loaded.run!r} cannot produce energies")
    idx = ds.validation[:n_eval]
    total_n = int(idx.numel())
    n_dim = loaded.model.value_count
    lossy = loaded.lossy_specs

    sel_counts = {spec.name: torch.zeros(n_dim, device=loaded.device) for spec in lossy}
    e_chunks: list[torch.Tensor] = []
    x_chunks: list[torch.Tensor] = []

    for chunk in idx.split(batch_size):
        sig = ds.batch(chunk)
        e = loaded.energize(sig).float()
        e_chunks.append(e.cpu())
        x_chunks.append(sig.cpu())
        for spec in lossy:
            code = exact_code(e, loaded.geometries[spec.name])
            mask = torch.zeros_like(e, dtype=torch.bool)
            mask.scatter_(1, code.sources, True)
            sel_counts[spec.name] += mask.float().sum(dim=0)

    e_all = torch.cat(e_chunks, dim=0)
    x_all = torch.cat(x_chunks, dim=0)
    e_mean = e_all.mean(dim=0)
    slot_std = e_all.std(dim=0)
    slot_rms = e_all.square().mean(dim=0).sqrt()
    order = torch.argsort(slot_rms, descending=True)

    ec = e_all - e_mean.unsqueeze(0)
    xc = x_all - x_all.mean(dim=0, keepdim=True)
    diag_corr = (ec * xc).mean(dim=0) / (ec.std(dim=0) * xc.std(dim=0) + 1e-8)

    flat = e_all.reshape(-1)
    mean_val = float(flat.mean().item())
    std_val = float(flat.std().item())
    kurt_val = float(((flat - mean_val).pow(4).mean() / (flat.var().pow(2) + 1e-12)).item())
    var_per_slot = e_all.var(dim=0)
    probs = var_per_slot / var_per_slot.sum().clamp_min(1e-12)
    eff_dim = float((1.0 / probs.square().sum()).item())

    abs_e = flat.abs()
    q50, q90, q99 = torch.quantile(abs_e, torch.tensor([0.5, 0.9, 0.99])).tolist()
    quantiles = {"50%": float(q50), "90%": float(q90), "99%": float(q99), "max": float(abs_e.max().item())}

    hist_range = max(7.0, min(14.0, float(math.ceil(q99 * 1.6))))
    bins = np.linspace(-hist_range, hist_range, 141)
    density, edges = np.histogram(flat.numpy(), bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])

    sel_freq = {name: (counts / total_n).cpu().numpy() for name, counts in sel_counts.items()}
    dead_counts = {name: int((freq == 0.0).sum()) for name, freq in sel_freq.items()}

    return EnergyStats(
        run=loaded.run,
        n_eval=total_n,
        mean=mean_val,
        std=std_val,
        kurtosis=kurt_val,
        eff_dim=eff_dim,
        quantiles=quantiles,
        e_mean=e_mean.numpy(),
        slot_std=slot_std.numpy(),
        slot_rms=slot_rms.numpy(),
        order=order.numpy(),
        sel_freq=sel_freq,
        diag_corr=diag_corr.numpy(),
        hist_centers=centers,
        hist_density=density,
        dead_counts=dead_counts,
    )


def slot_overlap(a: EnergyStats, b: EnergyStats, k: int) -> int:
    return len(set(a.order[:k].tolist()) & set(b.order[:k].tolist()))


@dataclass(frozen=True)
class ExtremePicks:
    tier: str
    ceff_k: int
    n_eval: int
    lpap_mse: np.ndarray  # (n_eval,)
    pca_mse: np.ndarray | None  # (n_eval,)
    biggest_wins_vs_pca: tuple[int, ...]
    biggest_losses_vs_pca: tuple[int, ...]
    hardest: tuple[int, ...]
    easiest: tuple[int, ...]


@torch.no_grad()
def find_extreme_images(
    loaded: LoadedRun,
    ds: ImageSet,
    *,
    tier: str | None = None,
    pca: PCATeacher | None = None,
    ceff_k: int | None = None,
    n_eval: int = 2048,
    batch_size: int = 256,
    top_k: int = 8,
) -> ExtremePicks:
    """Rank validation images by LPAP error and by LPAP-vs-PCA advantage at ``tier``."""
    tier_name = tier or loaded.lossy_specs[0].name
    spec = loaded.model.pair(tier_name)
    idx = ds.validation[:n_eval]
    lpap_errs: list[torch.Tensor] = []
    pca_errs: list[torch.Tensor] = []
    pca_teacher = pca or loaded.pca
    k_eff = ceff_k if ceff_k is not None else spec.bucket_count

    # If ceff_k not given, measure actual mean c_eff on first chunk.
    if ceff_k is None and pca_teacher is not None:
        first_e = loaded.energize(ds.batch(idx[: min(batch_size, idx.numel())]))
        geom = loaded.geometries[tier_name]
        code0 = exact_code(first_e, geom)
        counts = torch.bincount(code0.dibs.flatten(), minlength=spec.k_max).float()
        probs = counts / counts.sum().clamp_min(1.0)
        dib_bits = float(-(probs[probs > 0] * probs[probs > 0].log2()).sum().item())
        k_eff = max(1, min(loaded.model.value_count, int(round(spec.bucket_count * (16.0 + dib_bits) / 16.0))))

    for chunk in idx.split(batch_size):
        sig = ds.batch(chunk)
        e = loaded.energize(sig)
        recon, _, _, _, _ = loaded.reconstruct_tier(e, tier_name)
        lpap_errs.append((recon - sig).square().mean(dim=-1).cpu())
        if pca_teacher is not None:
            p_rec = pca_reconstruct(pca_teacher, sig, k_eff)
            pca_errs.append((p_rec - sig).square().mean(dim=-1).cpu())

    lpap_np = torch.cat(lpap_errs, dim=0).numpy()
    hardest = tuple(int(i) for i in np.argsort(-lpap_np)[:top_k])
    easiest = tuple(int(i) for i in np.argsort(lpap_np)[:top_k])

    if pca_errs:
        pca_np = torch.cat(pca_errs, dim=0).numpy()
        delta = pca_np - lpap_np  # positive = LPAP beats PCA
        wins = tuple(int(i) for i in np.argsort(-delta)[:top_k])
        losses = tuple(int(i) for i in np.argsort(delta)[:top_k])
    else:
        pca_np = None
        wins = hardest
        losses = easiest

    return ExtremePicks(
        tier=tier_name,
        ceff_k=k_eff,
        n_eval=int(idx.numel()),
        lpap_mse=lpap_np,
        pca_mse=pca_np,
        biggest_wins_vs_pca=wins,
        biggest_losses_vs_pca=losses,
        hardest=hardest,
        easiest=easiest,
    )


@torch.no_grad()
def compute_renderer_atoms(
    loaded: LoadedRun,
    stats: EnergyStats,
    ranks: Sequence[int],
    *,
    sigma_scale: float = 2.0,
) -> np.ndarray:
    """Compute central-difference 32×32 renderer atoms for the given sorted-RMS ``ranks``."""
    if loaded.renderer is None:
        raise RuntimeError(f"run {loaded.run!r} has no renderer")
    e_mean = torch.from_numpy(stats.e_mean).to(loaded.device, dtype=torch.float32)
    n_atoms = len(ranks)
    ep = e_mean.unsqueeze(0).repeat(n_atoms, 1)
    em = e_mean.unsqueeze(0).repeat(n_atoms, 1)
    for i, rk in enumerate(ranks):
        slot = int(stats.order[rk])
        delta = float(sigma_scale * stats.slot_std[slot])
        ep[i, slot] += delta
        em[i, slot] -= delta
    with autocast(loaded.device):
        diff = 0.5 * (loaded.renderer(ep).float() - loaded.renderer(em).float())
    return hilbert_unflatten(diff).cpu().numpy()


# ---------------------------------------------------------------------------
# Matplotlib figure builders (stateless OO Figure + FigureCanvasAgg)
# ---------------------------------------------------------------------------


def _new_figure(figsize: tuple[float, float], dpi: int = 135) -> Figure:
    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    return fig


def _smooth(y: np.ndarray, window: int = 9) -> np.ndarray:
    if y.size < window or window <= 1:
        return y
    kernel = np.ones(window, dtype=np.float64) / window
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    return np.convolve(np.pad(y, (pad_left, pad_right), mode="edge"), kernel, mode="valid")


def _draw_boundaries(ax: Any, boundaries: Sequence[tuple[int, str]], *, label_top: bool = False) -> None:
    for step, name in boundaries:
        ax.axvline(step / 1000.0, color="#444444", ls="--", lw=1.0, alpha=0.65)
        if label_top:
            ax.text(
                step / 1000.0,
                0.98,
                f" {name}",
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize=7.5,
                color="#333333",
                alpha=0.85,
            )


def plot_training_curves(
    stitched: StitchedLog,
    *,
    eval_report: EvalReport | None = None,
    compare: StitchedLog | None = None,
) -> Figure:
    """2×3 dashboard of reconstruction loss, per-tier MSE, CEs, accuracies, LR/grad, and energy stats."""
    fig = _new_figure((16.5, 9.6), dpi=135)
    fig.suptitle(f"Training & Validation Trajectory — {stitched.label}", fontsize=13, fontweight="bold")
    axes = fig.subplots(2, 3)

    # Panel 1: Overall rec/mean
    ax = axes[0, 0]
    tx, ty = stitched.get("train", "rec/mean")
    vx, vy = stitched.get("validation", "rec/mean")
    if tx.size:
        ax.plot(tx / 1000.0, ty * 1e3, color="#9ecae1", lw=0.9, alpha=0.55, label="train rec/mean")
        if tx.size >= 15:
            ax.plot(tx / 1000.0, _smooth(ty, 15) * 1e3, color="#4292c6", lw=1.3, alpha=0.8)
    if vx.size:
        ax.plot(vx / 1000.0, vy * 1e3, color="#08519c", lw=2.0, label="val rec/mean")
    rvx, rvy = stitched.get("validation", "raw/rec/mean")
    if rvx.size:
        ax.plot(rvx / 1000.0, rvy * 1e3, color="#6baed6", ls=":", lw=1.4, label="val raw rec/mean")
    if compare is not None:
        cvx, cvy = compare.get("validation", "rec/mean")
        if cvx.size:
            ax.plot(cvx / 1000.0, cvy * 1e3, color="#d95f02", ls="--", lw=1.6, label=f"cmp: {compare.label}")
    if eval_report is not None:
        if eval_report.pca_mean_at_c is not None:
            ax.axhline(
                eval_report.pca_mean_at_c * 1e3,
                color="#444444",
                ls="--",
                lw=1.1,
                label=f"PCA@C ({eval_report.pca_mean_at_c * 1e3:.2f})",
            )
        if eval_report.pca_mean_at_ceff is not None:
            ax.axhline(
                eval_report.pca_mean_at_ceff * 1e3,
                color="#1b7837",
                ls=":",
                lw=1.3,
                label=f"PCA@C_eff ({eval_report.pca_mean_at_ceff * 1e3:.2f})",
            )
    _draw_boundaries(ax, stitched.boundaries, label_top=True)
    ax.set_title("Overall Reconstruction MSE (×1e-3)")
    ax.set_xlabel("Step (k)")
    ax.set_ylabel("MSE × 1e-3")
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.5, loc="upper right")

    # Panel 2: Per-tier val MSE
    ax = axes[0, 1]
    tier_metrics = sorted(
        name for sp, name in stitched.series if sp == "validation" and name.startswith("rec/") and name != "rec/mean"
    )
    for i, mname in enumerate(tier_metrics):
        col = TIER_COLORS[i % len(TIER_COLORS)]
        x, y = stitched.get("validation", mname)
        tier_short = mname.split("/", 1)[1]
        ax.plot(x / 1000.0, y * 1e3, color=col, lw=1.8, label=f"{tier_short} ({y[-1] * 1e3:.2f})")
        if eval_report is not None:
            for te in eval_report.tiers:
                if te.name == tier_short and te.pca_at_ceff is not None and te.pca_at_ceff > 0:
                    ax.axhline(te.pca_at_ceff * 1e3, color=col, ls=":", lw=1.0, alpha=0.7)
    _draw_boundaries(ax, stitched.boundaries)
    ax.set_title("Per-Tier Val MSE (×1e-3; dotted = PCA@C_eff)")
    ax.set_xlabel("Step (k)")
    ax.set_ylabel("MSE × 1e-3")
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.5)

    # Panel 3: Surrogate & Resolver CE (+ optional enc_res_ce share)
    ax = axes[0, 2]
    ce_specs = [
        ("train", "loss/surr_ce", "surr_ce (total)", "#d95f02", "-"),
        ("train", "loss/res_ce", "res_ce (total)", "#7570b3", "-"),
        ("train", "loss/enc_res_ce", "enc_res_ce (mean)", "#e7298a", "-."),
    ]
    for sp, key, lbl, col, ls in ce_specs:
        x, y = stitched.get(sp, key)
        if x.size:
            ax.plot(x / 1000.0, y, color=col, ls=ls, lw=1.8, label=f"{lbl} ({y[-1]:.4f})")
    per_tier_ce = sorted(
        name
        for sp, name in stitched.series
        if sp == "train" and (name.startswith("surr_ce/") or name.startswith("res_ce/"))
    )
    for i, mname in enumerate(per_tier_ce):
        x, y = stitched.get("train", mname)
        if x.size:
            ls = "--" if mname.startswith("surr_ce/") else ":"
            ax.plot(x / 1000.0, y, color=TIER_COLORS[i % len(TIER_COLORS)], ls=ls, lw=1.1, alpha=0.8, label=mname)
    sx, sy = stitched.get("train", "loss/enc_res_ce_share")
    if sx.size:
        ax2 = ax.twinx()
        ax2.plot(
            sx / 1000.0,
            sy * 100.0,
            color="#e7298a",
            ls=":",
            lw=1.6,
            alpha=0.85,
            label=f"enc_ce share ({sy[-1] * 100:.1f}%)",
        )
        ax2.set_ylabel("enc_ce share (%)", color="#e7298a", fontsize=8.5)
        ax2.tick_params(axis="y", labelcolor="#e7298a")
        ax2.set_ylim(0.0, max(35.0, float(sy.max()) * 115.0))
        ax2.legend(fontsize=7.0, loc="lower right")
    _draw_boundaries(ax, stitched.boundaries)
    ax.set_title("Surrogate & Resolver Cross-Entropy")
    ax.set_xlabel("Step (k)")
    ax.set_ylabel("CE (nats)")
    if ax.get_legend_handles_labels()[0]:
        ax.set_yscale("log")
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.0, ncol=2, loc="upper right")

    # Panel 4: Val wAcc (weighted accuracy)
    ax = axes[1, 0]
    wacc_names = sorted(
        name
        for sp, name in stitched.series
        if sp == "validation" and (name.startswith("surr_wacc/") or name.startswith("res_wacc/"))
    )
    for i, mname in enumerate(wacc_names):
        x, y = stitched.get("validation", mname)
        if x.size:
            ls = "-" if mname.startswith("surr_wacc/") else "--"
            tier_idx = i % 3
            ax.plot(
                x / 1000.0,
                y * 100.0,
                color=TIER_COLORS[tier_idx],
                ls=ls,
                lw=1.5,
                label=f"{mname} ({y[-1] * 100:.2f}%)",
            )
    _draw_boundaries(ax, stitched.boundaries)
    ax.set_title("Amplitude-Weighted Accuracy (Val)")
    ax.set_xlabel("Step (k)")
    ax.set_ylabel("wAcc (%)")
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.0, loc="lower right")

    # Panel 5: Unweighted Acc + dib_bits on twin axis
    ax = axes[1, 1]
    acc_names = sorted(
        name
        for sp, name in stitched.series
        if sp == "validation" and (name.startswith("surr_acc/") or name.startswith("res_acc/"))
    )
    for i, mname in enumerate(acc_names):
        x, y = stitched.get("validation", mname)
        if x.size:
            ls = "-" if mname.startswith("surr_acc/") else "--"
            ax.plot(x / 1000.0, y * 100.0, color=TIER_COLORS[i % 3], ls=ls, lw=1.4, label=mname)
    dib_names = sorted(name for sp, name in stitched.series if sp == "validation" and name.startswith("dib_bits/"))
    if dib_names:
        ax2 = ax.twinx()
        dx, dy = stitched.get("validation", dib_names[0])
        if dx.size:
            ax2.plot(dx / 1000.0, dy, color="#111111", ls=":", lw=1.5, label=f"{dib_names[0]} ({dy[-1]:.2f})")
            ax2.set_ylabel("dib_bits (tier 0)", fontsize=8.5)
            ax2.legend(fontsize=7.0, loc="upper right")
    _draw_boundaries(ax, stitched.boundaries)
    ax.set_title("Unweighted Accuracy & DIB Entropy")
    ax.set_xlabel("Step (k)")
    ax.set_ylabel("Acc (%)")
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=6.8, loc="lower left", ncol=2)

    # Panel 6: Grad norm (per-group when available), LR, energy_std
    ax = axes[1, 2]
    group_specs = [
        ("grad_norm/rec", "gn/rec", "#e7298a"),
        ("grad_norm/res", "gn/res", "#7570b3"),
        ("grad_norm/surr", "gn/surr", "#d95f02"),
    ]
    has_group_gn = any(stitched.get("train", k)[0].size for k, _, _ in group_specs)
    if has_group_gn:
        for key, lbl, col in group_specs:
            gx, gy = stitched.get("train", key)
            if gx.size:
                ax.plot(gx / 1000.0, gy, color=col, lw=1.2, alpha=0.8, label=f"{lbl} ({gy[-1]:.3f})")
    else:
        gx, gy = stitched.get("train", "grad_norm")
        if gx.size:
            ax.plot(gx / 1000.0, gy, color="#e7298a", lw=1.1, alpha=0.75, label=f"grad_norm ({gy[-1]:.4f})")
    ex, ey = stitched.get("validation", "energy_std")
    lx, ly = stitched.get("train", "lr")
    if lx.size:
        scale = 1e4
        ax.plot(lx / 1000.0, ly * scale, color="#66a61e", ls="--", lw=1.4, label=f"lr ×1e4 ({ly[-1]:.1e})")
    if ex.size:
        ax2 = ax.twinx()
        ax2.plot(ex / 1000.0, ey, color="#08519c", lw=1.8, label=f"val energy_std ({ey[-1]:.3f})")
        ax2.set_ylabel("energy_std", color="#08519c", fontsize=8.5)
        ax2.tick_params(axis="y", labelcolor="#08519c")
        ax2.legend(fontsize=7.2, loc="lower right")
    _draw_boundaries(ax, stitched.boundaries)
    ax.set_title("Stability: grad_norm, LR & energy_std")
    ax.set_xlabel("Step (k)")
    ax.set_ylabel("grad_norm / lr×1e4")
    if has_group_gn:
        ax.set_yscale("log")
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.2, loc="upper left")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return fig


def plot_rate_distortion(report: EvalReport, *, compare: EvalReport | None = None) -> Figure:
    """Rate-distortion comparison (MSE & PSNR vs effective budget C_eff) against full PCA(1..N)."""
    fig = _new_figure((13.5, 4.8), dpi=135)
    fig.suptitle(f"Rate-Distortion vs Exact PCA (val[:{report.n_eval:,}])", fontsize=12.5, fontweight="bold")
    axes = fig.subplots(1, 2)

    lossy_tiers = [t for t in report.tiers if t.k_max > 1]
    ll_tier = next((t for t in report.tiers if t.k_max == 1), None)

    # Left: MSE (log y) vs effective rank / C_eff
    ax = axes[0]
    if report.pca_curve_k is not None and report.pca_curve_mse is not None:
        mask = report.pca_curve_mse > 1e-9
        ax.semilogy(
            report.pca_curve_k[mask],
            report.pca_curve_mse[mask] * 1e3,
            color="#444444",
            lw=2.0,
            label="Exact PCA (rank k)",
        )
    xs = [t.c_eff for t in lossy_tiers]
    ys = [t.rec * 1e3 for t in lossy_tiers]
    ax.semilogy(xs, ys, "o-", color="#08519c", lw=2.0, ms=7, label=f"{report.run} @ C_eff")
    ax.semilogy(
        [t.bucket_count for t in lossy_tiers],
        ys,
        "s--",
        color="#6baed6",
        lw=1.2,
        ms=5,
        alpha=0.8,
        label=f"{report.run} @ raw C",
    )
    for t in lossy_tiers:
        ax.annotate(
            f"{t.name.split('_')[0]}\n({t.rec * 1e3:.2f})",
            (t.c_eff, t.rec * 1e3),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
            color="#08519c",
        )
    if compare is not None:
        c_lossy = [t for t in compare.tiers if t.k_max > 1]
        ax.semilogy(
            [t.c_eff for t in c_lossy],
            [t.rec * 1e3 for t in c_lossy],
            "^:",
            color="#d95f02",
            lw=1.7,
            ms=6.5,
            label=f"{compare.run} @ C_eff",
        )
    if ll_tier is not None:
        ax.axhline(
            ll_tier.rec * 1e3, color="#984ea3", ls=":", lw=1.2, label=f"lossless floor ({ll_tier.rec * 1e3:.2f})"
        )
    ax.set_title("MSE (×1e-3, lower is better)")
    ax.set_xlabel("Effective float16 slots (C_eff)")
    ax.set_ylabel("MSE × 1e-3 (log)")
    x_hi = max(xs) * 1.25 if xs else 720.0
    ax.set_xlim(0, x_hi)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)

    # Right: PSNR (dB) vs C_eff + delta bar inset text
    ax = axes[1]
    if report.pca_curve_k is not None and report.pca_curve_mse is not None:
        mask = (report.pca_curve_mse > 1e-9) & (report.pca_curve_k <= x_hi)
        pca_psnr = 10.0 * np.log10(1.0 / report.pca_curve_mse[mask])
        ax.plot(report.pca_curve_k[mask], pca_psnr, color="#444444", lw=2.0, label="Exact PCA (rank k)")
    ax.plot(xs, [t.psnr for t in lossy_tiers], "o-", color="#08519c", lw=2.0, ms=7, label=f"{report.run} @ C_eff")
    for t in lossy_tiers:
        delta_db = t.psnr - mse_to_psnr(t.pca_at_ceff) if t.pca_at_ceff is not None else 0.0
        sign = "+" if delta_db >= 0 else ""
        ax.annotate(
            f"{t.psnr:.2f} dB ({sign}{delta_db:.2f})",
            (t.c_eff, t.psnr),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=8,
            color="#08519c",
        )
    if compare is not None:
        c_lossy = [t for t in compare.tiers if t.k_max > 1]
        ax.plot(
            [t.c_eff for t in c_lossy],
            [t.psnr for t in c_lossy],
            "^:",
            color="#d95f02",
            lw=1.7,
            ms=6.5,
            label=f"{compare.run} @ C_eff",
        )
    ax.set_title("PSNR (dB, higher is better)")
    ax.set_xlabel("Effective float16 slots (C_eff)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_xlim(0, x_hi)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return fig


@torch.no_grad()
def plot_reconstruction_gallery(
    loaded: LoadedRun,
    ds: ImageSet,
    val_positions: Sequence[int],
    *,
    pca: PCATeacher | None = None,
    ceff_k: int | None = None,
    title: str | None = None,
) -> Figure:
    """Visual grid: Input, LPAP tiers, optional PCA@C_eff(tier 0), and error maps."""
    pos_list = list(val_positions)
    n_cols = len(pos_list)
    idx = ds.validation[torch.tensor(pos_list, device=ds.device, dtype=torch.long)]
    x = ds.batch(idx)
    e = loaded.energize(x)

    rows: list[tuple[str, np.ndarray, str, float, float, list[str] | None]] = [
        ("Input x", hilbert_unflatten(x).cpu().numpy(), "gray", 0.0, 1.0, None)
    ]

    tier0_recon: torch.Tensor | None = None
    tier0_name = loaded.lossy_specs[0].name
    for spec in loaded.lossy_specs:
        rec, _, _, _, _ = loaded.reconstruct_tier(e, spec.name)
        if spec.name == tier0_name:
            tier0_recon = rec
        per_mse = (rec - x).square().mean(dim=-1).cpu().numpy() * 1e3
        rows.append(
            (
                spec.name.split("_")[0],
                hilbert_unflatten(rec.clamp(0, 1)).cpu().numpy(),
                "gray",
                0.0,
                1.0,
                [f"{m:.2f}" for m in per_mse],
            )
        )

    ll_rec = loaded.reconstruct_lossless(e)
    ll_mse = (ll_rec - x).square().mean(dim=-1).cpu().numpy() * 1e3
    rows.append(
        (
            "lossless",
            hilbert_unflatten(ll_rec.clamp(0, 1)).cpu().numpy(),
            "gray",
            0.0,
            1.0,
            [f"{m:.2f}" for m in ll_mse],
        )
    )

    pca_teacher = pca or loaded.pca
    if pca_teacher is not None and tier0_recon is not None:
        k_use = ceff_k or loaded.lossy_specs[0].bucket_count
        p_rec = pca_reconstruct(pca_teacher, x, k_use)
        p_mse = (p_rec - x).square().mean(dim=-1).cpu().numpy() * 1e3
        rows.append(
            (
                f"PCA@{k_use}",
                hilbert_unflatten(p_rec.clamp(0, 1)).cpu().numpy(),
                "gray",
                0.0,
                1.0,
                [f"{m:.2f}" for m in p_mse],
            )
        )
        # Signed advantage: blue = LPAP has lower error, red = PCA has lower error
        lpap_abs = (tier0_recon - x).abs()
        pca_abs = (p_rec - x).abs()
        adv = hilbert_unflatten(pca_abs - lpap_abs).cpu().numpy()
        rows.append((f"|err| PCA−{tier0_name.split('_')[0]}\n(blue=LPAP wins)", adv, "RdBu", -0.25, 0.25, None))

    fig = _new_figure((max(9.0, 1.55 * n_cols + 1.4), 1.55 * len(rows) + 0.8), dpi=135)
    fig.suptitle(
        title or f"{loaded.run} — Reconstructions (numbers = MSE × 1e-3)",
        fontsize=12,
        fontweight="bold",
    )
    axes = fig.subplots(len(rows), n_cols, squeeze=False)
    for r, (label, arr, cmap, vmin, vmax, notes) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(arr[c], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"val[{pos_list[c]}]", fontsize=9)
            if notes is not None:
                ax.set_xlabel(notes[c], fontsize=7.5, labelpad=1.5)
            if c == 0:
                ax.set_ylabel(label, fontsize=8.5, rotation=0, ha="right", va="center", labelpad=8)
    fig.tight_layout(rect=(0.09, 0.0, 1.0, 0.96))
    return fig


@torch.no_grad()
def plot_energy_gallery(
    loaded: LoadedRun,
    stats: EnergyStats,
    ds: ImageSet,
    val_positions: Sequence[int],
) -> Figure:
    """9-row gallery showing Hilbert/sorted energies, kept masks per tier, and tier-0 restoration."""
    pos_list = list(val_positions)
    n_cols = len(pos_list)
    idx = ds.validation[torch.tensor(pos_list, device=ds.device, dtype=torch.long)]
    x = ds.batch(idx)
    e = loaded.energize(x).float()
    ord_t = torch.from_numpy(stats.order).to(loaded.device, dtype=torch.long)

    kept_maps: dict[str, tuple[torch.Tensor, ExactCode]] = {}
    for spec in loaded.lossy_specs:
        code = exact_code(e, loaded.geometries[spec.name])
        mask = torch.zeros_like(e, dtype=torch.bool)
        mask.scatter_(1, code.sources, True)
        kept_maps[spec.name] = (e.masked_fill(~mask, float("nan")), code)

    def squash(arr: np.ndarray) -> np.ndarray:
        return np.arcsinh(arr / 0.25)

    cmap_e = matplotlib.colormaps["RdBu_r"].with_extremes(bad="black")

    tier0 = loaded.lossy_specs[0].name
    tier0_short = tier0.split("_")[0]
    side = int(round(loaded.model.value_count**0.5))
    rows: list[tuple[str, np.ndarray, Any, float, float]] = [
        ("Input x", hilbert_unflatten(x).cpu().numpy(), "gray", 0.0, 1.0),
        (f"Energy e\n(Hilbert {side}×{side})", squash(hilbert_unflatten(e).cpu().numpy()), cmap_e, -3.5, 3.5),
        (
            "Energy e\n(sorted by RMS)",
            squash(e[:, ord_t].reshape(n_cols, side, side).cpu().numpy()),
            cmap_e,
            -3.5,
            3.5,
        ),
        (
            f"{tier0_short} kept\n(Hilbert {side}×{side})",
            squash(hilbert_unflatten(kept_maps[tier0][0]).cpu().numpy()),
            cmap_e,
            -3.5,
            3.5,
        ),
    ]
    for spec in loaded.lossy_specs:
        short = spec.name.split("_")[0]
        rows.append(
            (
                f"{short} kept\n(sorted by RMS)",
                squash(kept_maps[spec.name][0][:, ord_t].reshape(n_cols, side, side).cpu().numpy()),
                cmap_e,
                -3.5,
                3.5,
            )
        )

    if loaded.has_codec:
        rec0, rest0, _, _, _ = loaded.reconstruct_tier(e, tier0)
        rows.append(
            (
                f"{tier0_short} restored ê\n(sorted by RMS)",
                squash(rest0[:, ord_t].reshape(n_cols, side, side).cpu().numpy()),
                cmap_e,
                -3.5,
                3.5,
            )
        )
        rows.append((f"{tier0_short} recon x̂", hilbert_unflatten(rec0.clamp(0, 1)).cpu().numpy(), "gray", 0.0, 1.0))

    fig = _new_figure((max(10.0, 1.55 * n_cols + 1.5), 1.55 * len(rows) + 0.7), dpi=135)
    fig.suptitle(
        f"{loaded.run} — Energy Gallery (asinh(e/0.25), black = dropped)",
        fontsize=12,
        fontweight="bold",
    )
    axes = fig.subplots(len(rows), n_cols, squeeze=False)
    for r, (label, arr, cmap, vmin, vmax) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(arr[c], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"val[{pos_list[c]}]", fontsize=9)
            if c == 0:
                ax.set_ylabel(label, fontsize=8.5, rotation=0, ha="right", va="center", labelpad=8)
    fig.tight_layout(rect=(0.09, 0.0, 1.0, 0.96))
    return fig


def plot_energy_spectrum_and_atoms(
    loaded: LoadedRun,
    stats: EnergyStats,
    *,
    compare_stats: EnergyStats | None = None,
) -> Figure:
    """Top: RMS spectrum, selection rates, log-density, Hilbert RMS map. Bottom: 4×16 renderer atoms."""
    has_atoms = loaded.renderer is not None
    fig = _new_figure((16.0, 11.5 if has_atoms else 4.6), dpi=135)
    title_suffix = f" vs {compare_stats.run}" if compare_stats is not None else ""
    fig.suptitle(
        f"{loaded.run}{title_suffix} — Energy Spectrum, Selection Rates, Distribution"
        + (" & Renderer Atoms" if has_atoms else ""),
        fontsize=13,
        fontweight="bold",
    )

    if has_atoms:
        gs = GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.35], hspace=0.28)
        gs_top = gs[0].subgridspec(1, 4, wspace=0.30)
    else:
        gs_top = GridSpec(1, 4, figure=fig, wspace=0.30)

    # 1. Per-slot RMS
    ax = fig.add_subplot(gs_top[0])
    if compare_stats is not None:
        ax.semilogy(
            compare_stats.slot_rms[compare_stats.order],
            color="#888888",
            ls="--",
            lw=1.5,
            label=compare_stats.run,
        )
    ax.semilogy(stats.slot_rms[stats.order], color="#08519c", lw=2.0, label=stats.run)
    for i, spec in enumerate(loaded.lossy_specs):
        ax.axvline(spec.bucket_count, color=TIER_COLORS[i % len(TIER_COLORS)], ls=":", lw=1.0)
    ax.set_title("Per-slot RMS (sorted)")
    ax.set_xlabel("Slot rank")
    ax.set_ylabel("RMS(e_i)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # 2. Selection frequency
    ax = fig.add_subplot(gs_top[1])
    for i, spec in enumerate(loaded.lossy_specs):
        col = TIER_COLORS[i % len(TIER_COLORS)]
        short = spec.name.split("_")[0]
        if compare_stats is not None and spec.name in compare_stats.sel_freq:
            ax.plot(
                compare_stats.sel_freq[spec.name][compare_stats.order],
                color=col,
                ls="--",
                lw=1.0,
                alpha=0.55,
            )
        ax.plot(stats.sel_freq[spec.name][stats.order], color=col, lw=1.8, label=short)
    ax.set_title("Selection freq" + (" (dashed=cmp)" if compare_stats is not None else ""))
    ax.set_xlabel("Slot rank (sorted by RMS)")
    ax.set_ylabel("P(kept)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # 3. Log-density distribution
    ax = fig.add_subplot(gs_top[2])
    if compare_stats is not None:
        ax.semilogy(
            compare_stats.hist_centers,
            np.maximum(compare_stats.hist_density, 1e-6),
            color="#888888",
            ls="--",
            lw=1.4,
            label=f"{compare_stats.run} (kurt={compare_stats.kurtosis:.1f})",
        )
    ax.semilogy(
        stats.hist_centers,
        np.maximum(stats.hist_density, 1e-6),
        color="#08519c",
        lw=1.8,
        label=f"{stats.run} (kurt={stats.kurtosis:.1f})",
    )
    sig = max(stats.std, 1e-6)
    gauss = np.exp(-0.5 * (stats.hist_centers / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi))
    ax.semilogy(stats.hist_centers, np.maximum(gauss, 1e-6), color="#d95f02", ls=":", lw=1.3, label=f"N(0,{sig:.2f}²)")
    ax.set_title("Energy distribution (log density)")
    ax.set_xlabel("e")
    ax.set_ylim(1e-5, 5.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3)

    # 4. Hilbert spatial map of log10 RMS
    ax = fig.add_subplot(gs_top[3])
    rms_map = hilbert_unflatten(torch.from_numpy(stats.slot_rms).unsqueeze(0))[0].numpy()
    im = ax.imshow(np.log10(rms_map + 1e-6), cmap="viridis", interpolation="nearest")
    ax.set_title("log10 RMS(e_i) in Hilbert 32×32")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if has_atoms:
        n_dim = loaded.model.value_count
        per_row = min(16, max(1, n_dim // 4))
        starts = [0, n_dim // 8, (3 * n_dim) // 8, max(0, n_dim - n_dim // 8)]
        labels = [
            f"Top {starts[0]}..{starts[0] + per_row - 1}\n(always-on)",
            f"Mid {starts[1]}..{starts[1] + per_row - 1}\n(tier-0 adaptive)",
            f"Mid-high {starts[2]}..{starts[2] + per_row - 1}\n(mid tiers)",
            f"Tail {starts[3]}..{starts[3] + per_row - 1}\n(fine / lossless)",
        ]
        bands = [
            (lbl, [min(n_dim - 1, s + offset) for offset in range(per_row)])
            for lbl, s in zip(labels, starts, strict=True)
        ]
        all_ranks = [rk for _, rks in bands for rk in rks]
        atoms = compute_renderer_atoms(loaded, stats, all_ranks)
        gs_bot = gs[1].subgridspec(len(bands), per_row, wspace=0.06, hspace=0.18)
        cursor = 0
        for row_i, (band_title, rks) in enumerate(bands):
            for col_i, rk in enumerate(rks):
                atom_2d = atoms[cursor]
                cursor += 1
                lim = max(float(np.abs(atom_2d).max()), 1e-4)
                ax = fig.add_subplot(gs_bot[row_i, col_i])
                ax.imshow(atom_2d, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"#{rk}", fontsize=7, pad=1.5)
                if col_i == 0:
                    ax.set_ylabel(band_title, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)

    fig.subplots_adjust(left=0.075, right=0.97, top=0.92, bottom=0.04)
    return fig


@torch.no_grad()
def plot_atom_inspector(
    loaded: LoadedRun,
    stats: EnergyStats,
    ds: ImageSet,
    rank: int,
    *,
    val_position: int = 0,
    sigma_scale: float = 2.5,
) -> Figure:
    """Interactive inspection of one basis slot: atom, Hilbert position, tier selection, and ±σ image edit."""
    slot = int(stats.order[rank])
    rms = float(stats.slot_rms[slot])
    std = float(stats.slot_std[slot])
    mean = float(stats.e_mean[slot])
    atom = compute_renderer_atoms(loaded, stats, [rank], sigma_scale=sigma_scale)[0]
    lim = max(float(np.abs(atom).max()), 1e-4)

    # Locate slot in Hilbert 32x32
    onehot = torch.zeros(1, loaded.model.value_count)
    onehot[0, slot] = 1.0
    loc_2d = hilbert_unflatten(onehot)[0].numpy()
    hy, hx = np.unravel_index(int(np.argmax(loc_2d)), loc_2d.shape)

    # Perturb one validation image along this slot
    x = ds.batch(ds.validation[val_position : val_position + 1])
    e = loaded.energize(x).float()
    e_val = float(e[0, slot].item())
    ep = e.clone()
    em = e.clone()
    ep[0, slot] += sigma_scale * std
    em[0, slot] -= sigma_scale * std
    base_img = hilbert_unflatten(loaded.reconstruct_lossless(e).clamp(0, 1))[0].cpu().numpy()
    plus_img = hilbert_unflatten(loaded.reconstruct_lossless(ep).clamp(0, 1))[0].cpu().numpy()
    minus_img = hilbert_unflatten(loaded.reconstruct_lossless(em).clamp(0, 1))[0].cpu().numpy()

    fig = _new_figure((14.5, 3.3), dpi=135)
    sel_summary = "  ".join(f"{k.split('_')[0]}={v[slot] * 100:.1f}%" for k, v in stats.sel_freq.items())
    fig.suptitle(
        f"Slot rank #{rank} (Hilbert index {slot}, pixel ({hy},{hx}))  |  "
        f"mean={mean:+.2f} std={std:.3f} RMS={rms:.3f}  |  "
        f"corr(e,x)={stats.diag_corr[slot]:+.2f}  |  P(kept): {sel_summary}",
        fontsize=10.5,
        fontweight="bold",
    )
    axes = fig.subplots(1, 5)

    axes[0].imshow(atom, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    axes[0].plot(hx, hy, "ko", ms=4, mfc="none", mew=1.2)
    axes[0].set_title(f"Renderer atom (±{sigma_scale:.1f}σ)\ncircle = Hilbert ({hy},{hx})", fontsize=8.5)

    axes[1].imshow(minus_img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title(f"val[{val_position}] − {sigma_scale:.1f}σ", fontsize=8.5)

    axes[2].imshow(base_img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_title(f"val[{val_position}] lossless (e={e_val:+.2f})", fontsize=8.5)

    axes[3].imshow(plus_img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[3].set_title(f"val[{val_position}] + {sigma_scale:.1f}σ", fontsize=8.5)

    diff = plus_img - minus_img
    dlim = max(float(np.abs(diff).max()), 1e-4)
    axes[4].imshow(diff, cmap="RdBu_r", vmin=-dlim, vmax=dlim, interpolation="nearest")
    axes[4].set_title("Effect on image (+σ − −σ)", fontsize=8.5)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    return fig


@torch.no_grad()
def plot_single_image_deep_dive(
    loaded: LoadedRun,
    stats: EnergyStats,
    ds: ImageSet,
    val_position: int,
    *,
    tier: str | None = None,
    pca: PCATeacher | None = None,
    ceff_k: int | None = None,
) -> Figure:
    """Detailed single-image breakdown: LPAP vs PCA, per-slot kept spectrum, DIB & resolver/surrogate hits."""
    tier_name = tier or loaded.lossy_specs[0].name
    tier_short = tier_name.split("_")[0]
    spec = loaded.model.pair(tier_name)
    x = ds.batch(ds.validation[val_position : val_position + 1])
    e = loaded.energize(x).float()
    rec, rest, code, p_logits, s_logits = loaded.reconstruct_tier(e, tier_name)
    ll_rec = loaded.reconstruct_lossless(e)

    lpap_mse = float((rec - x).square().mean().item())
    ll_mse = float((ll_rec - x).square().mean().item())

    pca_teacher = pca or loaded.pca
    k_use = ceff_k or spec.bucket_count
    p_rec = pca_reconstruct(pca_teacher, x, k_use) if pca_teacher is not None else None
    p_mse = float((p_rec - x).square().mean().item()) if p_rec is not None else None

    fig = _new_figure((15.5, 7.2), dpi=135)
    pca_note = (
        f"  |  PCA@{k_use} MSE={p_mse * 1e3:.2f} (Δ={(lpap_mse - p_mse) * 1e3:+.2f})" if p_mse is not None else ""
    )
    fig.suptitle(
        f"{loaded.run} — Deep Dive on val[{val_position}] @ {tier_short}: "
        f"LPAP MSE={lpap_mse * 1e3:.2f} ({mse_to_psnr(lpap_mse):.2f} dB)  |  "
        f"Lossless={ll_mse * 1e3:.2f}{pca_note}",
        fontsize=11.5,
        fontweight="bold",
    )

    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.05], hspace=0.35)
    gs_top = gs[0].subgridspec(1, 5, wspace=0.14)
    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[1.8, 1.0, 1.0], wspace=0.28)

    img_x = hilbert_unflatten(x)[0].cpu().numpy()
    img_rec = hilbert_unflatten(rec.clamp(0, 1))[0].cpu().numpy()
    img_ll = hilbert_unflatten(ll_rec.clamp(0, 1))[0].cpu().numpy()

    panels: list[tuple[str, np.ndarray, str, float, float]] = [
        ("Input x", img_x, "gray", 0.0, 1.0),
        (f"LPAP {tier_short}\nMSE={lpap_mse * 1e3:.2f}", img_rec, "gray", 0.0, 1.0),
        (f"Lossless\nMSE={ll_mse * 1e3:.2f}", img_ll, "gray", 0.0, 1.0),
    ]
    if p_rec is not None and p_mse is not None:
        img_pca = hilbert_unflatten(p_rec.clamp(0, 1))[0].cpu().numpy()
        adv = np.abs(img_pca - img_x) - np.abs(img_rec - img_x)
        panels.append((f"PCA@{k_use}\nMSE={p_mse * 1e3:.2f}", img_pca, "gray", 0.0, 1.0))
        panels.append(("|err| PCA − LPAP\n(blue = LPAP wins)", adv, "RdBu", -0.25, 0.25))
    else:
        err = np.abs(img_rec - img_x)
        side = int(round(loaded.model.value_count**0.5))
        panels.append(("|LPAP − x|", err, "magma", 0.0, 0.35))
        panels.append(
            (
                "Restored ê (sorted)",
                np.arcsinh(rest[0, stats.order].reshape(side, side).cpu().numpy() / 0.25),
                "RdBu_r",
                -3.5,
                3.5,
            )
        )

    for i, (ttl, arr, cmap, vmin, vmax) in enumerate(panels):
        ax = fig.add_subplot(gs_top[i])
        ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(ttl, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom left: Per-slot |e_i| sorted by global RMS, colored kept vs dropped
    ax = fig.add_subplot(gs_bot[0])
    e_sorted = e[0].cpu().numpy()[stats.order]
    kept_mask = np.zeros(loaded.model.value_count, dtype=bool)
    kept_mask[code.sources[0].cpu().numpy()] = True
    kept_sorted = kept_mask[stats.order]
    ranks = np.arange(loaded.model.value_count)
    ax.semilogy(
        ranks[~kept_sorted],
        np.maximum(np.abs(e_sorted[~kept_sorted]), 1e-4),
        ".",
        color="#bbbbbb",
        ms=2.5,
        label=f"dropped ({int((~kept_sorted).sum())})",
    )
    ax.semilogy(
        ranks[kept_sorted],
        np.maximum(np.abs(e_sorted[kept_sorted]), 1e-4),
        ".",
        color="#08519c",
        ms=4.5,
        label=f"kept @ {tier_short} ({int(kept_sorted.sum())})",
    )
    ax.axvline(spec.bucket_count, color="#e41a1c", ls=":", lw=1.0)
    kept_share = float((code.amplitudes.square().sum() / e.square().sum().clamp_min(1e-12)).item())
    ax.set_title(f"|e_i| sorted by global RMS (kept energy share = {kept_share * 100:.1f}%)")
    ax.set_xlabel("Global RMS slot rank")
    ax.set_ylabel("|e_i| (log)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Bottom middle: DIB histogram for this image
    ax = fig.add_subplot(gs_bot[1])
    dibs = code.dibs[0].cpu().numpy()
    counts = np.bincount(dibs, minlength=spec.k_max)
    ax.bar(np.arange(spec.k_max), counts, color="#377eb8", edgecolor="white", linewidth=0.5)
    probs = counts[counts > 0] / counts.sum()
    ent = float(-(probs * np.log2(probs)).sum())
    ax.set_title(f"DIB histogram (H = {ent:.2f} bits, max={int(dibs.max())})")
    ax.set_xlabel("Distance from home bucket (DIB)")
    ax.set_ylabel("Buckets")
    ax.grid(alpha=0.25, axis="y")

    # Bottom right: Surrogate & Resolver hit/miss sorted by |amplitude|
    ax = fig.add_subplot(gs_bot[2])
    amps = code.amplitudes[0].abs().cpu().numpy()
    amp_order = np.argsort(-amps)
    res_ok = (p_logits[0].argmax(dim=-1) == code.probes[0]).cpu().numpy()[amp_order]
    res_acc = float(res_ok.mean() * 100.0)
    bx = np.arange(spec.bucket_count)
    ax.plot(bx, amps[amp_order], color="#333333", lw=1.3, label="|kept amp|")
    res_miss = ~res_ok
    if res_miss.any():
        ax.scatter(
            bx[res_miss],
            amps[amp_order][res_miss],
            color="#e41a1c",
            s=22,
            zorder=5,
            label=f"res miss ({int(res_miss.sum())}, acc={res_acc:.1f}%)",
        )
    else:
        ax.plot([], [], "o", color="#4daf4a", label="res miss (0, 100%)")
    if s_logits is not None:
        surr_ok = (s_logits[0].argmax(dim=-1) == code.local_classes[0]).cpu().numpy()[amp_order]
        surr_miss = ~surr_ok
        surr_acc = float(surr_ok.mean() * 100.0)
        if surr_miss.any():
            ax.scatter(
                bx[surr_miss],
                amps[amp_order][surr_miss],
                facecolors="none",
                edgecolors="#ff7f00",
                s=36,
                lw=1.3,
                zorder=4,
                label=f"surr miss ({int(surr_miss.sum())}, acc={surr_acc:.1f}%)",
            )
    ax.set_title("Bucket errors vs |amplitude|")
    ax.set_xlabel("Bucket rank (by |amplitude|)")
    ax.set_ylabel("|amplitude|")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)

    fig.subplots_adjust(left=0.055, right=0.98, top=0.90, bottom=0.08)
    return fig


# ---------------------------------------------------------------------------
# Resolver error anatomy, lane geometry co-adaptation, and Sudoku headroom
# ---------------------------------------------------------------------------


RESOLVER_ERROR_CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("occ1", "occ=1 singleton", "#d73027"),
    ("occ2_third_probe", "occ=2 3rd probe", "#fc8d59"),
    ("occ2_pigeonhole", "occ=2 pigeonhole", "#fee090"),
    ("occ2_swap_opp", "occ=2 opp-sign swap", "#762a83"),
    ("occ2_swap_same", "occ=2 same-sign swap", "#4575b4"),
    ("occ3plus", "occ≥3 collision", "#999999"),
)


@dataclass(frozen=True)
class ErrorCategoryStats:
    key: str
    label: str
    lane_events: int
    naive_a2_share: float
    true_e2_share: float
    true_e2_mean: float
    e2_to_a2_ratio: float


@dataclass(frozen=True)
class TopErrorLane:
    lane: int
    true_e2_share: float
    naive_a2_share: float
    error_events: int
    top_slots: tuple[int, ...]
    top_ranks: tuple[int, ...]
    top_pair_corr: float | None


@dataclass(frozen=True)
class TierResolverAudit:
    name: str
    bucket_count: int
    probe_count: int
    total_buckets: int
    error_buckets: int
    hard_energy_mse: float
    soft_energy_mse: float
    naive_a2_mse: float
    categories: tuple[ErrorCategoryStats, ...]
    tier_median_abs: float
    occ1_total: int
    occ1_errors: int
    occ1_err_median_abs: float
    occ1_err_p90_abs: float
    occ1_err_max_abs: float
    occ1_true_median_rank: float
    occ1_pred_median_rank: float
    occ1_pred_top_quarter_share: float
    top_lanes: tuple[TopErrorLane, ...]
    top10_lane_e2_share: float
    worst_val_indices: tuple[int, ...]
    rank_err_rate: tuple[float, ...]
    rank_a2_err: tuple[float, ...]
    first_err_rank_median: float | None
    first_err_rank_p10: float | None

    @property
    def error_rate(self) -> float:
        return self.error_buckets / max(self.total_buckets, 1)

    def category(self, key: str) -> ErrorCategoryStats:
        for item in self.categories:
            if item.key == key:
                return item
        raise KeyError(key)


@dataclass(frozen=True)
class ResolverAudit:
    run: str
    n_eval: int
    tiers: tuple[TierResolverAudit, ...]

    def tier(self, name: str) -> TierResolverAudit:
        for item in self.tiers:
            if item.name == name:
                return item
        raise KeyError(name)


@dataclass(frozen=True)
class TierLaneGeometryAudit:
    name: str
    bucket_count: int
    probe_count: int
    top_m_collisions: tuple[tuple[int, int, float], ...]  # (M, actual_pairs, expected_random_pairs)
    collision_score_ratio: float
    collision_score_pct: float
    same_lane_top_corr: float
    same_lane_top_abs_corr: float
    same_lane_top_pair_count: int
    same_lane_all_corr: float
    cross_tier_shared_top_pairs: int


@dataclass(frozen=True)
class LaneGeometryAudit:
    run: str
    n_eval: int
    top_k: int
    global_top_corr: float
    global_top_abs_corr: float
    n_null_perms: int
    tiers: tuple[TierLaneGeometryAudit, ...]

    def tier(self, name: str) -> TierLaneGeometryAudit:
        for item in self.tiers:
            if item.name == name:
                return item
        raise KeyError(name)


@dataclass(frozen=True)
class TierSudokuAudit:
    name: str
    resolver_occ1_acc: float
    linear_occ1_acc: float
    linear_rescue_occ1: float | None
    occ1_fail_checked: int
    linear_rescue_occ2_same: float | None
    occ2_same_checked: int
    linear_rescue_occ2_opp: float | None
    occ2_opp_checked: int


@dataclass(frozen=True)
class SudokuAudit:
    run: str
    n_eval: int
    n_train: int
    r2_bands: tuple[tuple[str, float], ...]
    mean_r2: float
    tiers: tuple[TierSudokuAudit, ...]

    def tier(self, name: str) -> TierSudokuAudit:
        for item in self.tiers:
            if item.name == name:
                return item
        raise KeyError(name)


@dataclass(frozen=True)
class ResolverDiagnostics:
    errors: ResolverAudit
    geometry: LaneGeometryAudit
    sudoku: SudokuAudit


@torch.no_grad()
def _collect_energies(
    loaded: LoadedRun,
    ds: ImageSet,
    indices: torch.Tensor,
    *,
    batch_size: int = 256,
) -> torch.Tensor:
    """Compute float32 energies on CPU for ``indices``."""
    chunks = [loaded.energize(ds.batch(chunk)).float().cpu() for chunk in indices.split(batch_size)]
    return torch.cat(chunks, dim=0)


def _standardized_corr(e_mat: torch.Tensor, cols: torch.Tensor | None = None) -> torch.Tensor:
    """Compute pairwise Pearson correlation matrix for selected (or all) columns of ``e_mat``."""
    sub = e_mat[:, cols] if cols is not None else e_mat
    centered = sub - sub.mean(dim=0, keepdim=True)
    std = centered.std(dim=0, keepdim=True).clamp_min(1e-8)
    normed = centered / std
    denom = max(sub.shape[0] - 1, 1)
    return (normed.T @ normed) / float(denom)


def _lane_collision_score(rms_sq_f64: torch.Tensor, table: torch.Tensor) -> float:
    """Compute ``sum_{lanes} sum_{p<q} rms^2[lane, p] * rms^2[lane, q]``."""
    vals = rms_sq_f64[table]
    lane_sum = vals.sum(dim=1)
    lane_sq_sum = vals.square().sum(dim=1)
    return float((0.5 * (lane_sum.square() - lane_sq_sum)).sum().item())


def _get_lane_predictor(
    lane_id: int,
    *,
    lt_cpu: torch.Tensor,
    prec: torch.Tensor,
    mu_tr: torch.Tensor,
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    if lane_id not in cache:
        sites = lt_cpu[lane_id]
        p_aa = prec[sites][:, sites]
        p_ab = prec[sites].clone()
        p_ab[:, sites] = 0.0
        w_l = -torch.linalg.solve(p_aa, p_ab)
        cache[lane_id] = (w_l, mu_tr[0, sites])
    return cache[lane_id]


def _eval_sudoku_occ1(
    b_idx: torch.Tensor,
    s_idx: torch.Tensor,
    *,
    lanes: torch.Tensor,
    amps: torch.Tensor,
    true_p: torch.Tensor,
    x_va: torch.Tensor,
    lt_cpu: torch.Tensor,
    prec: torch.Tensor,
    mu_tr: torch.Tensor,
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> float:
    if b_idx.numel() == 0:
        return 0.0
    l_vals = lanes[b_idx, s_idx]
    correct = 0
    for lane_id in torch.unique(l_vals).tolist():
        sel = l_vals == lane_id
        bi = b_idx[sel]
        si = s_idx[sel]
        w_l, mu_l = _get_lane_predictor(lane_id, lt_cpu=lt_cpu, prec=prec, mu_tr=mu_tr, cache=cache)
        pred_lane = x_va[bi] @ w_l.T + mu_l.unsqueeze(0)
        obs = amps[bi, si].unsqueeze(1)
        best_p = (pred_lane - obs).square().argmin(dim=-1)
        correct += int((best_p == true_p[bi, si]).sum().item())
    return correct / float(b_idx.numel())


def _eval_sudoku_swaps(
    mask: torch.Tensor,
    *,
    b0: torch.Tensor,
    l0: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    x_va: torch.Tensor,
    lt_cpu: torch.Tensor,
    prec: torch.Tensor,
    mu_tr: torch.Tensor,
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
    max_samples: int,
    gen: torch.Generator,
) -> tuple[float | None, int]:
    idx = torch.nonzero(mask, as_tuple=False).flatten()
    if idx.numel() == 0:
        return None, 0
    if idx.numel() > max_samples:
        idx = idx[torch.randperm(idx.numel(), generator=gen)[:max_samples]]
    sb, sl = b0[idx], l0[idx]
    st0, st1 = t0[idx], t1[idx]
    sa0, sa1 = a0[idx], a1[idx]
    rescued = 0
    for lane_id in torch.unique(sl).tolist():
        sel = sl == lane_id
        w_l, mu_l = _get_lane_predictor(lane_id, lt_cpu=lt_cpu, prec=prec, mu_tr=mu_tr, cache=cache)
        pred_lane = x_va[sb[sel]] @ w_l.T + mu_l.unsqueeze(0)
        row_ar = torch.arange(pred_lane.shape[0])
        e0 = pred_lane[row_ar, st0[sel]]
        e1 = pred_lane[row_ar, st1[sel]]
        # Unswapped cost < swapped cost iff (a0 - a1) * (e0 - e1) > 0
        rescued += int((((sa0[sel] - sa1[sel]) * (e0 - e1)) > 0.0).sum().item())
    return rescued / float(idx.numel()), int(idx.numel())


@torch.no_grad()
def audit_resolver_errors(
    loaded: LoadedRun,
    ds: ImageSet,
    *,
    n_eval: int = 2048,
    batch_size: int = 256,
    energies: torch.Tensor | None = None,
) -> ResolverAudit:
    """Decompose true energy MSE ``||dec_e - oracle_e||^2`` and naive ``a^2`` by lane collision category."""
    if not loaded.has_codec or loaded.resolvers is None:
        raise RuntimeError(f"run {loaded.run!r} requires full codec weights for resolver audit")

    e_val = (
        energies.float().cpu()
        if energies is not None
        else _collect_energies(loaded, ds, ds.validation[:n_eval], batch_size=batch_size)
    )
    n_samples, d_dim = e_val.shape
    rms = e_val.square().mean(dim=0).sqrt()
    order = torch.argsort(rms, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(d_dim)

    corr_full = _standardized_corr(e_val)
    top_quarter = max(1, d_dim // 4)
    tiers_out: list[TierResolverAudit] = []

    for spec in loaded.lossy_specs:
        geom = loaded.geometries[spec.name]
        c_cnt, p_cnt = geom.bucket_count, geom.probe_count
        resolver = loaded.resolvers[spec.name]
        lt_dev = geom.lane_table
        lt_cpu = lt_dev.cpu()

        cat_events = {key: 0 for key, _, _ in RESOLVER_ERROR_CATEGORIES}
        cat_e2 = {key: 0.0 for key, _, _ in RESOLVER_ERROR_CATEGORIES}
        cat_a2 = {key: 0.0 for key, _, _ in RESOLVER_ERROR_CATEGORIES}

        lane_e2_total = torch.zeros(c_cnt, dtype=torch.float64)
        lane_a2_total = torch.zeros(c_cnt, dtype=torch.float64)
        lane_err_events = torch.zeros(c_cnt, dtype=torch.long)

        rank_err_counts = torch.zeros(c_cnt, dtype=torch.long)
        rank_a2_total = torch.zeros(c_cnt, dtype=torch.float64)
        first_err_ranks = torch.full((n_samples,), c_cnt, dtype=torch.long)

        per_img_hard_e2 = torch.zeros(n_samples, dtype=torch.float64)
        hard_e2_sum = 0.0
        soft_e2_sum = 0.0
        naive_a2_sum = 0.0
        err_buckets_total = 0

        tier_abs_chunks: list[torch.Tensor] = []
        occ1_total = 0
        occ1_abs_chunks: list[torch.Tensor] = []
        occ1_true_ranks: list[torch.Tensor] = []
        occ1_pred_ranks: list[torch.Tensor] = []

        buckets_idx = torch.arange(c_cnt, device=loaded.device).unsqueeze(0)

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            eb = e_val[start:end].to(loaded.device)
            bsz = eb.shape[0]
            code = exact_code(eb, geom)
            inputs = frontend(geom.fold(eb), code, geom, logits=None)
            with autocast(loaded.device):
                p_logits = resolver(inputs.amplitudes, inputs.dib_weights)
                dec_soft = decoded_energy(inputs, p_logits, geom)

            pred_p = p_logits.float().argmax(dim=-1)
            lanes = (buckets_idx - code.dibs) % c_cnt
            pred_sources = lt_dev[lanes, pred_p]

            oracle_e = eb.new_zeros(bsz, d_dim).scatter_add(1, code.sources, code.amplitudes)
            dec_hard = eb.new_zeros(bsz, d_dim).scatter_add(1, pred_sources, code.amplitudes)

            diff_hard_sq = (dec_hard - oracle_e).square()
            diff_soft_sq = (dec_soft.float() - oracle_e).square()
            hard_e2_sum += float(diff_hard_sq.sum().item())
            soft_e2_sum += float(diff_soft_sq.sum().item())
            per_img_hard_e2[start:end] = diff_hard_sq.sum(dim=-1).to(torch.float64).cpu()

            # Per-(image, lane) exact hard energy error & naive a^2 error (disjoint lane partition).
            lane_e2 = diff_hard_sq[:, lt_dev].sum(dim=-1)  # (bsz, C)
            wrong = pred_p != code.probes
            err_buckets_total += int(wrong.sum().item())
            amps_sq = code.amplitudes.square()
            naive_a2_sum += float((amps_sq * wrong.float()).sum().item())

            # Per-image bucket rank by |amplitude| (0 = loudest surviving bucket in image).
            amp_order = torch.argsort(code.amplitudes.abs(), dim=-1, descending=True)
            wrong_by_rank = wrong.gather(1, amp_order)
            a2_by_rank = amps_sq.gather(1, amp_order)
            rank_err_counts += wrong_by_rank.long().sum(dim=0).cpu()
            rank_a2_total += (a2_by_rank * wrong_by_rank.float()).to(torch.float64).sum(dim=0).cpu()
            first_err_b = torch.where(wrong_by_rank, buckets_idx, torch.full_like(buckets_idx, c_cnt)).amin(dim=-1)
            first_err_ranks[start:end] = first_err_b.cpu()

            lane_a2 = eb.new_zeros(bsz, c_cnt).scatter_add_(1, lanes, amps_sq * wrong.float())
            lane_wrong_cnt = torch.zeros(bsz, c_cnt, device=loaded.device, dtype=torch.long)
            lane_wrong_cnt.scatter_add_(1, lanes, wrong.long())
            occ_lane = torch.zeros(bsz, c_cnt, device=loaded.device, dtype=torch.long)
            occ_lane.scatter_add_(1, lanes, torch.ones_like(lanes))

            lane_has_err = lane_wrong_cnt > 0
            lane_e2_total += lane_e2.to(torch.float64).sum(dim=0).cpu()
            lane_a2_total += lane_a2.to(torch.float64).sum(dim=0).cpu()
            lane_err_events += lane_has_err.long().sum(dim=0).cpu()

            # Category 1: occ == 1
            m_occ1_err = (occ_lane == 1) & lane_has_err
            cat_events["occ1"] += int(m_occ1_err.sum().item())
            cat_e2["occ1"] += float(lane_e2[m_occ1_err].sum().item())
            cat_a2["occ1"] += float(lane_a2[m_occ1_err].sum().item())

            # occ == 1 amplitude & rank diagnostics
            occ_b = occ_lane.gather(1, lanes)
            occ1_total += int((occ_b == 1).sum().item())
            tier_abs_chunks.append(code.amplitudes.abs().cpu())
            occ1_wrong_b = (occ_b == 1) & wrong
            if occ1_wrong_b.any():
                occ1_abs_chunks.append(code.amplitudes.abs()[occ1_wrong_b].cpu())
                occ1_true_ranks.append(rank[code.sources[occ1_wrong_b].cpu()])
                occ1_pred_ranks.append(rank[pred_sources[occ1_wrong_b].cpu()])

            # Category 6: occ >= 3
            m_occ3_err = (occ_lane >= 3) & lane_has_err
            cat_events["occ3plus"] += int(m_occ3_err.sum().item())
            cat_e2["occ3plus"] += float(lane_e2[m_occ3_err].sum().item())
            cat_a2["occ3plus"] += float(lane_a2[m_occ3_err].sum().item())

            # Categories 2..5: occ == 2 (vectorized pairing via sorted (batch_idx * C + lane))
            occ2_err_b = (occ_b == 2) & lane_has_err.gather(1, lanes)
            if occ2_err_b.any():
                bi, si = torch.nonzero(occ2_err_b, as_tuple=True)
                li = lanes[bi, si]
                keys = bi * c_cnt + li
                perm = torch.argsort(keys)
                bi, si, li = bi[perm], si[perm], li[perm]
                b0, s0, l0 = bi[0::2], si[0::2], li[0::2]
                s1 = si[1::2]

                t0, t1 = code.probes[b0, s0], code.probes[b0, s1]
                p0, p1 = pred_p[b0, s0], pred_p[b0, s1]
                a0, a1 = code.amplitudes[b0, s0], code.amplitudes[b0, s1]
                e2_pair = lane_e2[b0, l0]
                a2_pair = lane_a2[b0, l0]

                is_swap = (p0 == t1) & (p1 == t0)
                is_same_sign = (a0 * a1) >= 0.0
                m_swap_same = is_swap & is_same_sign
                m_swap_opp = is_swap & (~is_same_sign)
                m_pigeon = (~is_swap) & (p0 == p1)
                m_third = (~is_swap) & (~m_pigeon)

                for key, mask in (
                    ("occ2_swap_same", m_swap_same),
                    ("occ2_swap_opp", m_swap_opp),
                    ("occ2_pigeonhole", m_pigeon),
                    ("occ2_third_probe", m_third),
                ):
                    if mask.any():
                        cat_events[key] += int(mask.sum().item())
                        cat_e2[key] += float(e2_pair[mask].sum().item())
                        cat_a2[key] += float(a2_pair[mask].sum().item())

        denom_nd = float(n_samples * d_dim)
        cats: list[ErrorCategoryStats] = []
        for key, label, _ in RESOLVER_ERROR_CATEGORIES:
            e2 = cat_e2[key]
            a2 = cat_a2[key]
            cats.append(
                ErrorCategoryStats(
                    key=key,
                    label=label,
                    lane_events=cat_events[key],
                    naive_a2_share=a2 / naive_a2_sum if naive_a2_sum > 0.0 else 0.0,
                    true_e2_share=e2 / hard_e2_sum if hard_e2_sum > 0.0 else 0.0,
                    true_e2_mean=e2 / denom_nd,
                    e2_to_a2_ratio=e2 / a2 if a2 > 0.0 else 0.0,
                )
            )

        tier_abs_all = torch.cat(tier_abs_chunks)
        tier_median_abs = float(tier_abs_all.median().item())
        if occ1_abs_chunks:
            occ1_abs = torch.cat(occ1_abs_chunks)
            occ1_tr = torch.cat(occ1_true_ranks)
            occ1_pr = torch.cat(occ1_pred_ranks)
            occ1_med_abs = float(occ1_abs.median().item())
            occ1_p90_abs = float(torch.quantile(occ1_abs, 0.9).item())
            occ1_max_abs = float(occ1_abs.max().item())
            occ1_true_med_rk = float(occ1_tr.float().median().item())
            occ1_pred_med_rk = float(occ1_pr.float().median().item())
            occ1_pred_topq = float((occ1_pr < top_quarter).float().mean().item())
        else:
            occ1_med_abs = occ1_p90_abs = occ1_max_abs = 0.0
            occ1_true_med_rk = occ1_pred_med_rk = occ1_pred_topq = 0.0

        # Top error lanes by true hard energy MSE
        top_k_lanes = min(10, c_cnt)
        lane_order = torch.argsort(lane_e2_total, descending=True)
        top_lanes: list[TopErrorLane] = []
        for l_idx in lane_order[:top_k_lanes].tolist():
            slots_in_lane = lt_cpu[l_idx]
            slot_rms_vals = rms[slots_in_lane]
            top_local = torch.argsort(slot_rms_vals, descending=True)[: min(2, p_cnt)]
            top_slots = tuple(int(slots_in_lane[j].item()) for j in top_local)
            top_ranks = tuple(int(rank[s].item()) for s in top_slots)
            pair_corr = float(corr_full[top_slots[0], top_slots[1]].item()) if len(top_slots) >= 2 else None
            top_lanes.append(
                TopErrorLane(
                    lane=l_idx,
                    true_e2_share=float(lane_e2_total[l_idx].item()) / hard_e2_sum if hard_e2_sum > 0.0 else 0.0,
                    naive_a2_share=float(lane_a2_total[l_idx].item()) / naive_a2_sum if naive_a2_sum > 0.0 else 0.0,
                    error_events=int(lane_err_events[l_idx].item()),
                    top_slots=top_slots,
                    top_ranks=top_ranks,
                    top_pair_corr=pair_corr,
                )
            )
        top10_share = (
            float(lane_e2_total[lane_order[:top_k_lanes]].sum().item()) / hard_e2_sum if hard_e2_sum > 0.0 else 0.0
        )
        worst_idx = tuple(int(i) for i in torch.argsort(per_img_hard_e2, descending=True)[: min(8, n_samples)].tolist())
        rank_err_rate = tuple(float(c) / float(max(n_samples, 1)) for c in rank_err_counts.tolist())
        rank_a2_err = tuple(float(v) / denom_nd for v in rank_a2_total.tolist())
        has_err = first_err_ranks < c_cnt
        if has_err.any():
            fer = first_err_ranks[has_err].float()
            first_err_med: float | None = float(fer.median().item())
            first_err_p10: float | None = float(torch.quantile(fer, 0.1).item())
        else:
            first_err_med = None
            first_err_p10 = None

        tiers_out.append(
            TierResolverAudit(
                name=spec.name,
                bucket_count=c_cnt,
                probe_count=p_cnt,
                total_buckets=n_samples * c_cnt,
                error_buckets=err_buckets_total,
                hard_energy_mse=hard_e2_sum / denom_nd,
                soft_energy_mse=soft_e2_sum / denom_nd,
                naive_a2_mse=naive_a2_sum / denom_nd,
                categories=tuple(cats),
                tier_median_abs=tier_median_abs,
                occ1_total=occ1_total,
                occ1_errors=cat_events["occ1"],
                occ1_err_median_abs=occ1_med_abs,
                occ1_err_p90_abs=occ1_p90_abs,
                occ1_err_max_abs=occ1_max_abs,
                occ1_true_median_rank=occ1_true_med_rk,
                occ1_pred_median_rank=occ1_pred_med_rk,
                occ1_pred_top_quarter_share=occ1_pred_topq,
                top_lanes=tuple(top_lanes),
                top10_lane_e2_share=top10_share,
                worst_val_indices=worst_idx,
                rank_err_rate=rank_err_rate,
                rank_a2_err=rank_a2_err,
                first_err_rank_median=first_err_med,
                first_err_rank_p10=first_err_p10,
            )
        )

    return ResolverAudit(run=loaded.run, n_eval=n_samples, tiers=tuple(tiers_out))


@torch.no_grad()
def audit_lane_geometry(
    loaded: LoadedRun,
    ds: ImageSet,
    *,
    n_eval: int = 2048,
    batch_size: int = 256,
    n_null_perms: int = 200,
    seed: int = 0,
    energies: torch.Tensor | None = None,
) -> LaneGeometryAudit:
    """Audit Energizer/permutation co-adaptation: top-RMS collision avoidance, same-lane correlation, cross-tier overlap."""
    if not loaded.can_energize:
        raise RuntimeError(f"run {loaded.run!r} cannot produce energies for lane geometry audit")

    e_val = (
        energies.float().cpu()
        if energies is not None
        else _collect_energies(loaded, ds, ds.validation[:n_eval], batch_size=batch_size)
    )
    n_samples, d_dim = e_val.shape
    rms_sq = e_val.square().mean(dim=0)  # (D,)
    order = torch.argsort(rms_sq, descending=True)

    top_k = min(128, d_dim)
    top_slots = order[:top_k]
    corr_full = _standardized_corr(e_val)
    corr_top = corr_full[top_slots][:, top_slots]
    triu_i, triu_j = torch.triu_indices(top_k, top_k, offset=1)
    global_top_corr = float(corr_top[triu_i, triu_j].mean().item()) if triu_i.numel() else 0.0
    global_top_abs_corr = float(corr_top[triu_i, triu_j].abs().mean().item()) if triu_i.numel() else 0.0

    # Precompute same-lane top-K pair sets per tier for cross-tier overlap checks.
    lossy = loaded.lossy_specs
    tier_lane_of: dict[str, torch.Tensor] = {}
    tier_top_pairs: dict[str, set[tuple[int, int]]] = {}
    for spec in lossy:
        lt = loaded.geometries[spec.name].lane_table.cpu()  # (C, P)
        lane_of = torch.empty(d_dim, dtype=torch.long)
        lane_of[lt.flatten()] = torch.arange(spec.bucket_count).repeat_interleave(lt.shape[1])
        tier_lane_of[spec.name] = lane_of

        top_lanes = lane_of[top_slots]
        same_top = top_lanes[triu_i] == top_lanes[triu_j]
        pairs = set()
        for a, b in zip(triu_i[same_top].tolist(), triu_j[same_top].tolist(), strict=True):
            sa, sb = int(top_slots[a].item()), int(top_slots[b].item())
            pairs.add((sa, sb) if sa < sb else (sb, sa))
        tier_top_pairs[spec.name] = pairs

    m_candidates = tuple(dict.fromkeys(min(m, d_dim) for m in (32, 64, 128) if m <= d_dim or m == 32))
    gen = torch.Generator().manual_seed(seed)
    rms_sq_f64 = rms_sq.to(torch.float64)

    tiers_out: list[TierLaneGeometryAudit] = []
    for spec in lossy:
        geom = loaded.geometries[spec.name]
        c_cnt, p_cnt = geom.bucket_count, geom.probe_count
        lt = geom.lane_table.cpu()
        lane_of = tier_lane_of[spec.name]

        # Top-M colliding pairs vs analytical random expectation: C(M,2) * (P-1) / (D-1)
        m_stats: list[tuple[int, int, float]] = []
        for m in m_candidates:
            m_lanes = lane_of[order[:m]]
            counts = torch.bincount(m_lanes, minlength=c_cnt)
            actual_pairs = int((counts * (counts - 1) // 2).sum().item())
            expected = (m * (m - 1) / 2.0) * (p_cnt - 1) / max(d_dim - 1, 1)
            m_stats.append((m, actual_pairs, float(expected)))

        # Energy-weighted collision score: sum_{lanes} 0.5 * ((sum rms_i^2)^2 - sum rms_i^4)
        actual_score = _lane_collision_score(rms_sq_f64, lt)
        null_scores = np.empty(max(1, n_null_perms), dtype=np.float64)
        for k_idx in range(null_scores.size):
            perm = torch.randperm(d_dim, generator=gen).reshape(c_cnt, p_cnt)
            null_scores[k_idx] = _lane_collision_score(rms_sq_f64, perm)
        null_mean = float(null_scores.mean())
        score_ratio = actual_score / null_mean if null_mean > 0.0 else 1.0
        score_pct = float((null_scores <= actual_score).mean() * 100.0)

        # Same-lane correlation among top-K pairs
        top_lanes = lane_of[top_slots]
        same_top = top_lanes[triu_i] == top_lanes[triu_j]
        if same_top.any():
            vals_top = corr_top[triu_i[same_top], triu_j[same_top]]
            same_top_corr = float(vals_top.mean().item())
            same_top_abs = float(vals_top.abs().mean().item())
            same_top_cnt = int(same_top.sum().item())
        else:
            same_top_corr = same_top_abs = 0.0
            same_top_cnt = 0

        # Same-lane correlation across all C * C(P, 2) pairs
        if p_cnt >= 2:
            pi, pj = torch.triu_indices(p_cnt, p_cnt, offset=1)
            all_same_vals = corr_full[lt[:, pi], lt[:, pj]]
            same_all_corr = float(all_same_vals.mean().item())
        else:
            same_all_corr = 0.0

        # Cross-tier shared top-K pairs
        other_pairs: set[tuple[int, int]] = set()
        for other_spec in lossy:
            if other_spec.name != spec.name:
                other_pairs |= tier_top_pairs[other_spec.name]
        shared = len(tier_top_pairs[spec.name] & other_pairs)

        tiers_out.append(
            TierLaneGeometryAudit(
                name=spec.name,
                bucket_count=c_cnt,
                probe_count=p_cnt,
                top_m_collisions=tuple(m_stats),
                collision_score_ratio=score_ratio,
                collision_score_pct=score_pct,
                same_lane_top_corr=same_top_corr,
                same_lane_top_abs_corr=same_top_abs,
                same_lane_top_pair_count=same_top_cnt,
                same_lane_all_corr=same_all_corr,
                cross_tier_shared_top_pairs=shared,
            )
        )

    return LaneGeometryAudit(
        run=loaded.run,
        n_eval=n_samples,
        top_k=top_k,
        global_top_corr=global_top_corr,
        global_top_abs_corr=global_top_abs_corr,
        n_null_perms=n_null_perms,
        tiers=tuple(tiers_out),
    )


@torch.no_grad()
def audit_sudoku_headroom(
    loaded: LoadedRun,
    ds: ImageSet,
    *,
    n_eval: int = 2048,
    n_train: int = 4096,
    batch_size: int = 256,
    ridge: float = 1e-3,
    max_samples: int = 1000,
    seed: int = 0,
    energies: torch.Tensor | None = None,
) -> SudokuAudit:
    """Fit a regularized linear precision matrix on train energies and test lane-masked Sudoku recovery."""
    if not loaded.has_codec or loaded.resolvers is None:
        raise RuntimeError(f"run {loaded.run!r} requires full codec weights for Sudoku headroom audit")

    e_val = (
        energies.float().cpu()
        if energies is not None
        else _collect_energies(loaded, ds, ds.validation[:n_eval], batch_size=batch_size)
    )
    n_tr_eff = min(n_train, int(ds.train.numel()))
    e_tr = _collect_energies(loaded, ds, ds.train[:n_tr_eff], batch_size=batch_size)

    n_samples, d_dim = e_val.shape
    mu_tr = e_tr.mean(dim=0, keepdim=True)
    x_tr = (e_tr - mu_tr).to(torch.float64)
    x_va = (e_val - mu_tr).to(torch.float32)

    cov = (x_tr.T @ x_tr) / float(max(n_tr_eff - 1, 1))
    prec = torch.linalg.inv(cov + ridge * torch.eye(d_dim, dtype=torch.float64)).to(torch.float32)

    # Leave-one-out linear R^2 per coordinate on val energies.
    px = x_va @ prec.T
    e_hat = x_va - px / prec.diag().clamp_min(1e-8).unsqueeze(0) + mu_tr
    var_va = e_val.var(dim=0).clamp_min(1e-12)
    r2_per_slot = 1.0 - (e_val - e_hat).square().mean(dim=0) / var_va

    rms = e_val.square().mean(dim=0).sqrt()
    order = torch.argsort(rms, descending=True)
    b1, b2, b3 = max(1, d_dim // 8), max(2, d_dim // 4), max(3, d_dim // 2)
    band_edges = [(0, b1), (b1, b2), (b2, b3), (b3, d_dim)]
    r2_bands = tuple((f"{lo}–{hi}", float(r2_per_slot[order[lo:hi]].mean().item())) for lo, hi in band_edges if lo < hi)
    mean_r2 = float(r2_per_slot.mean().item())

    gen = torch.Generator().manual_seed(seed)
    tiers_out: list[TierSudokuAudit] = []

    for spec in loaded.lossy_specs:
        geom = loaded.geometries[spec.name]
        c_cnt = geom.bucket_count
        resolver = loaded.resolvers[spec.name]
        lt_cpu = geom.lane_table.cpu()
        buckets_idx = torch.arange(c_cnt, device=loaded.device).unsqueeze(0)

        all_amps: list[torch.Tensor] = []
        all_true_p: list[torch.Tensor] = []
        all_pred_p: list[torch.Tensor] = []
        all_lanes: list[torch.Tensor] = []
        all_occ: list[torch.Tensor] = []

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            eb = e_val[start:end].to(loaded.device)
            code = exact_code(eb, geom)
            inputs = frontend(geom.fold(eb), code, geom, logits=None)
            with autocast(loaded.device):
                logits = resolver(inputs.amplitudes, inputs.dib_weights)
            pred_p = logits.float().argmax(dim=-1)
            lanes = (buckets_idx - code.dibs) % c_cnt
            occ_lane = torch.zeros(eb.shape[0], c_cnt, device=loaded.device, dtype=torch.long)
            occ_lane.scatter_add_(1, lanes, torch.ones_like(lanes))
            occ_b = occ_lane.gather(1, lanes)

            all_amps.append(code.amplitudes.cpu())
            all_true_p.append(code.probes.cpu())
            all_pred_p.append(pred_p.cpu())
            all_lanes.append(lanes.cpu())
            all_occ.append(occ_b.cpu())

        amps = torch.cat(all_amps, dim=0)
        true_p = torch.cat(all_true_p, dim=0)
        pred_p = torch.cat(all_pred_p, dim=0)
        lanes = torch.cat(all_lanes, dim=0)
        occ = torch.cat(all_occ, dim=0)

        # Cache exact zero-leakage lane-masked linear weights W_l: (P, D) per queried lane.
        w_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        # occ = 1 overall accuracy & rescue on Resolver failures
        occ1_mask = occ == 1
        res_occ1_acc = float((pred_p[occ1_mask] == true_p[occ1_mask]).float().mean().item()) if occ1_mask.any() else 1.0
        all_b, all_s = torch.nonzero(occ1_mask, as_tuple=True)
        if all_b.numel() > max_samples:
            pick = torch.randperm(all_b.numel(), generator=gen)[:max_samples]
            all_b, all_s = all_b[pick], all_s[pick]
        lin_occ1_acc = _eval_sudoku_occ1(
            all_b,
            all_s,
            lanes=lanes,
            amps=amps,
            true_p=true_p,
            x_va=x_va,
            lt_cpu=lt_cpu,
            prec=prec,
            mu_tr=mu_tr,
            cache=w_cache,
        )

        fail_b, fail_s = torch.nonzero(occ1_mask & (pred_p != true_p), as_tuple=True)
        if fail_b.numel() > max_samples:
            pick = torch.randperm(fail_b.numel(), generator=gen)[:max_samples]
            fail_b, fail_s = fail_b[pick], fail_s[pick]
        occ1_fail_n = int(fail_b.numel())
        lin_rescue_occ1 = (
            _eval_sudoku_occ1(
                fail_b,
                fail_s,
                lanes=lanes,
                amps=amps,
                true_p=true_p,
                x_va=x_va,
                lt_cpu=lt_cpu,
                prec=prec,
                mu_tr=mu_tr,
                cache=w_cache,
            )
            if occ1_fail_n > 0
            else None
        )

        # occ = 2 swap rescue (same-sign and opposite-sign separately)
        # Keep only lanes where BOTH occ==2 buckets were wrong (necessary for a swap)
        lane_w = torch.zeros(n_samples, c_cnt, dtype=torch.long)
        lane_w.scatter_add_(1, lanes, (pred_p != true_p).long())
        occ2_both_err = (occ == 2) & (lane_w.gather(1, lanes) == 2)
        swap_same_rescue: float | None = None
        swap_opp_rescue: float | None = None
        swap_same_n = 0
        swap_opp_n = 0

        if occ2_both_err.any():
            bi, si = torch.nonzero(occ2_both_err, as_tuple=True)
            li = lanes[bi, si]
            perm = torch.argsort(bi * c_cnt + li)
            bi, si, li = bi[perm], si[perm], li[perm]
            b0, s0, l0 = bi[0::2], si[0::2], li[0::2]
            s1 = si[1::2]
            t0, t1 = true_p[b0, s0], true_p[b0, s1]
            p0, p1 = pred_p[b0, s0], pred_p[b0, s1]
            a0, a1 = amps[b0, s0], amps[b0, s1]
            is_swap = (p0 == t1) & (p1 == t0)

            same_sign = (a0 * a1) >= 0.0
            swap_same_rescue, swap_same_n = _eval_sudoku_swaps(
                is_swap & same_sign,
                b0=b0,
                l0=l0,
                t0=t0,
                t1=t1,
                a0=a0,
                a1=a1,
                x_va=x_va,
                lt_cpu=lt_cpu,
                prec=prec,
                mu_tr=mu_tr,
                cache=w_cache,
                max_samples=max_samples,
                gen=gen,
            )
            swap_opp_rescue, swap_opp_n = _eval_sudoku_swaps(
                is_swap & (~same_sign),
                b0=b0,
                l0=l0,
                t0=t0,
                t1=t1,
                a0=a0,
                a1=a1,
                x_va=x_va,
                lt_cpu=lt_cpu,
                prec=prec,
                mu_tr=mu_tr,
                cache=w_cache,
                max_samples=max_samples,
                gen=gen,
            )

        tiers_out.append(
            TierSudokuAudit(
                name=spec.name,
                resolver_occ1_acc=res_occ1_acc,
                linear_occ1_acc=lin_occ1_acc,
                linear_rescue_occ1=lin_rescue_occ1,
                occ1_fail_checked=occ1_fail_n,
                linear_rescue_occ2_same=swap_same_rescue,
                occ2_same_checked=swap_same_n,
                linear_rescue_occ2_opp=swap_opp_rescue,
                occ2_opp_checked=swap_opp_n,
            )
        )

    return SudokuAudit(
        run=loaded.run,
        n_eval=n_samples,
        n_train=n_tr_eff,
        r2_bands=r2_bands,
        mean_r2=mean_r2,
        tiers=tuple(tiers_out),
    )


@torch.no_grad()
def run_resolver_diagnostics(
    loaded: LoadedRun,
    ds: ImageSet,
    *,
    n_eval: int = 2048,
    n_train: int = 4096,
    batch_size: int = 256,
    n_null_perms: int = 200,
) -> ResolverDiagnostics:
    """Run error decomposition, lane geometry, and Sudoku headroom audits sharing one val energy pass."""
    e_val = _collect_energies(loaded, ds, ds.validation[:n_eval], batch_size=batch_size)
    errors = audit_resolver_errors(loaded, ds, n_eval=n_eval, batch_size=batch_size, energies=e_val)
    geometry = audit_lane_geometry(
        loaded, ds, n_eval=n_eval, batch_size=batch_size, n_null_perms=n_null_perms, energies=e_val
    )
    sudoku = audit_sudoku_headroom(loaded, ds, n_eval=n_eval, n_train=n_train, batch_size=batch_size, energies=e_val)
    return ResolverDiagnostics(errors=errors, geometry=geometry, sudoku=sudoku)


def plot_resolver_error_breakdown(
    audit: ResolverAudit,
    *,
    compare: ResolverAudit | None = None,
) -> Figure:
    """3-panel Resolver error anatomy: naive a^2 vs true ||Δe||^2 share, absolute energy MSE, occ=1 prior bias."""
    fig = _new_figure((16.2, 4.7), dpi=135)
    title_cmp = f" vs {compare.run}" if compare is not None else ""
    fig.suptitle(
        f"{audit.run}{title_cmp} — Resolver Error Anatomy (val[:{audit.n_eval:,}])",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.35, 1.0, 1.05]})
    tiers = audit.tiers
    n_t = len(tiers)
    tier_labels = [t.name.split("_")[0] for t in tiers]

    # Panel 1: Stacked horizontal bars comparing Naive a^2 share vs True ||Δe||^2 share per tier
    ax = axes[0]
    y_positions: list[float] = []
    y_labels: list[str] = []
    bars_data: list[tuple[float, ...]] = []
    for idx, t in enumerate(tiers):
        base_y = (n_t - 1 - idx) * 2.5
        y_positions.extend([base_y + 0.45, base_y - 0.45])
        y_labels.extend([f"{t.name.split('_')[0]} naive a²", f"{t.name.split('_')[0]} true ‖Δe‖²"])
        bars_data.append(tuple(c.naive_a2_share * 100.0 for c in t.categories))
        bars_data.append(tuple(c.true_e2_share * 100.0 for c in t.categories))

    lefts = np.zeros(len(y_positions), dtype=np.float64)
    for cat_i, (_, cat_lbl, color) in enumerate(RESOLVER_ERROR_CATEGORIES):
        widths = np.array([row[cat_i] for row in bars_data], dtype=np.float64)
        ax.barh(y_positions, widths, left=lefts, height=0.72, color=color, edgecolor="white", lw=0.6, label=cat_lbl)
        for row_i, w in enumerate(widths):
            if w >= 9.0:
                txt_col = "white" if color in ("#d73027", "#762a83", "#4575b4") else "#222222"
                ax.text(
                    lefts[row_i] + w / 2.0,
                    y_positions[row_i],
                    f"{w:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    fontweight="bold",
                    color=txt_col,
                )
        lefts += widths

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8.2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Resolver error (%)")
    ax.set_title("Naive a² vs True Energy ‖Δe‖² Share")
    ax.grid(alpha=0.2, axis="x")
    ax.legend(fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)

    # Panel 2: Absolute True Hard vs Soft Energy MSE (×1e-3) + optional comparison run
    ax = axes[1]
    x = np.arange(n_t)
    w = 0.26 if compare is not None else 0.34
    hard_vals = [t.hard_energy_mse * 1e3 for t in tiers]
    soft_vals = [t.soft_energy_mse * 1e3 for t in tiers]
    if compare is not None:
        cmp_hard = []
        for t in tiers:
            try:
                cmp_hard.append(compare.tier(t.name).hard_energy_mse * 1e3)
            except KeyError:
                cmp_hard.append(0.0)
        b_cmp = ax.bar(
            x - w, cmp_hard, width=w, color="#cccccc", edgecolor="#666666", lw=0.7, label=f"{compare.run} hard"
        )
        b_hard = ax.bar(x, hard_vals, width=w, color="#08519c", label=f"{audit.run} hard")
        b_soft = ax.bar(x + w, soft_vals, width=w, color="#6baed6", label=f"{audit.run} soft")
        for bars in (b_cmp, b_hard, b_soft):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    else:
        b_hard = ax.bar(x - w / 2.0, hard_vals, width=w, color="#08519c", label="Hard argmax ‖Δe‖²")
        b_soft = ax.bar(x + w / 2.0, soft_vals, width=w, color="#6baed6", label="Soft scatter ‖Δe‖²")
        for bars in (b_hard, b_soft):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels)
    ax.set_ylabel("Energy MSE ×1e-3")
    max_mse_bar = max([*hard_vals, *soft_vals, *(cmp_hard if compare is not None else []), 1e-3])
    ax.set_ylim(0, max_mse_bar * 1.22)
    ax.set_title("True Resolver Energy MSE vs Oracle")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel 3: occ=1 prior-bias shift (true vs predicted median RMS rank + relative |a|)
    ax = axes[2]
    true_rk = [t.occ1_true_median_rank for t in tiers]
    pred_rk = [t.occ1_pred_median_rank for t in tiers]
    bw = 0.34
    ax.bar(x - bw / 2.0, true_rk, width=bw, color="#4daf4a", label="True slot median rank")
    ax.bar(x + bw / 2.0, pred_rk, width=bw, color="#e41a1c", alpha=0.85, label="Pred slot median rank")
    for i, t in enumerate(tiers):
        amp_ratio = t.occ1_err_median_abs / max(t.tier_median_abs, 1e-8)
        top_y = max(true_rk[i], pred_rk[i])
        ax.text(
            i,
            top_y + max(top_y * 0.04, 8.0),
            f"|a|={amp_ratio:.2f}×med\n({t.occ1_errors:,} errs)",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#333333",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels)
    ax.set_ylabel("Global RMS rank (lower = higher energy)")
    ax.set_title("occ=1 Errors: Prior-Bias Rank Shift")
    ax.set_ylim(0, max([*true_rk, *pred_rk, 10.0]) * 1.28)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=7.3, loc="upper left")

    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.93))
    return fig


def plot_resolver_error_by_rank(
    audit: ResolverAudit,
    *,
    compare: ResolverAudit | None = None,
    n_bins: int = 32,
) -> Figure:
    """Heatmap + histograms of Resolver errors as a function of bucket |amp| rank.

    Top panel: 2D heatmap of error rate (%) by ``(tier, |amp| rank)``, with evicted
    ranks ``r >= C`` masked in gray and per-tier median first-error rank marked.
    Bottom-left: overlaid binned error-rate (%) histogram per tier on the shared
    rank axis (exposing matched-rank tier ordering vs evicted-tail effects).
    Bottom-right: overlaid binned ``a²`` error-mass histogram (×1e-3 per bin),
    highlighting which ranks carry the actual squared-amplitude error mass.
    """
    tiers = audit.tiers
    n_t = len(tiers)
    if n_t == 0:
        fig = _new_figure((8.0, 3.0))
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "No tiers to display", ha="center", va="center")
        ax.axis("off")
        return fig

    cmp_map = {t.name: t for t in compare.tiers} if compare is not None else {}
    max_c = max(t.bucket_count for t in tiers)
    bin_w = max(1, (max_c + max(1, n_bins) - 1) // max(1, n_bins))
    actual_bins = (max_c + bin_w - 1) // bin_w

    def _bin_rate_pct(t: TierResolverAudit) -> tuple[np.ndarray, np.ndarray]:
        rates = np.asarray(t.rank_err_rate, dtype=np.float64) * 100.0
        n_tier_bins = (t.bucket_count + bin_w - 1) // bin_w
        edges = np.arange(n_tier_bins + 1, dtype=np.float64) * bin_w
        edges[-1] = float(t.bucket_count)
        vals = np.empty(n_tier_bins, dtype=np.float64)
        for j in range(n_tier_bins):
            lo = j * bin_w
            hi = min((j + 1) * bin_w, t.bucket_count)
            vals[j] = float(rates[lo:hi].mean()) if hi > lo else 0.0
        return edges, vals

    def _bin_a2_mass(t: TierResolverAudit) -> tuple[np.ndarray, np.ndarray]:
        a2 = np.asarray(t.rank_a2_err, dtype=np.float64) * 1e3
        n_tier_bins = (t.bucket_count + bin_w - 1) // bin_w
        edges = np.arange(n_tier_bins + 1, dtype=np.float64) * bin_w
        edges[-1] = float(t.bucket_count)
        vals = np.empty(n_tier_bins, dtype=np.float64)
        for j in range(n_tier_bins):
            lo = j * bin_w
            hi = min((j + 1) * bin_w, t.bucket_count)
            vals[j] = float(a2[lo:hi].sum()) if hi > lo else 0.0
        return edges, vals

    fig = _new_figure((13.8, 6.8))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.2], hspace=0.44, wspace=0.22)
    title_extra = f" vs {compare.run} (dashed)" if compare is not None else ""
    fig.suptitle(
        f"Resolver Errors by Bucket |amp| Rank — {audit.run} (N={audit.n_eval:,}){title_extra}",
        fontsize=11.5,
        fontweight="bold",
        y=0.97,
    )

    # Panel 1 (top, full width): 2D Heatmap of Error Rate (%) by (Tier, |amp| rank)
    ax_hm = fig.add_subplot(gs[0, :])
    heat = np.full((n_t, actual_bins), np.nan, dtype=np.float64)
    for i, t in enumerate(tiers):
        _, vals = _bin_rate_pct(t)
        heat[i, : len(vals)] = vals

    valid_vals = heat[np.isfinite(heat)]
    vmax = max(float(valid_vals.max()) if valid_vals.size else 1.0, 1.0)
    cmap = matplotlib.colormaps["YlOrRd"].with_extremes(bad="#efefef")
    im = ax_hm.imshow(
        np.ma.masked_invalid(heat),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        extent=(0.0, float(actual_bins * bin_w), float(n_t) - 0.5, -0.5),
    )
    ax_hm.set_yticks(np.arange(n_t))
    ax_hm.set_yticklabels([f"{t.name} (P={t.probe_count})" for t in tiers], fontsize=9.0)
    ax_hm.set_xlim(0.0, float(max_c))
    ax_hm.set_xlabel("Bucket |amp| rank (0 = loudest surviving bucket in image)")
    ax_hm.set_title(f"Error Rate Heatmap (%) — {bin_w}-rank bins (gray = evicted r ≥ C)", fontsize=10.0)

    # Mark tier boundaries, evicted regions, and median first-error rank per row
    for i, t in enumerate(tiers):
        if t.bucket_count < max_c:
            ax_hm.plot([t.bucket_count, t.bucket_count], [i - 0.48, i + 0.48], color="#666666", lw=1.2, ls=":")
            ax_hm.text(
                0.5 * (t.bucket_count + max_c),
                i,
                f"evicted (r ≥ {t.bucket_count})",
                ha="center",
                va="center",
                fontsize=8.0,
                color="#777777",
                style="italic",
            )
        if t.first_err_rank_median is not None:
            med = t.first_err_rank_median
            ax_hm.plot([med, med], [i - 0.44, i + 0.44], color="#08306b", lw=2.0)
            x_off = max(4.0, max_c * 0.012)
            ha = "left" if med + x_off < t.bucket_count * 0.82 else "right"
            tx = med + x_off if ha == "left" else max(2.0, med - x_off)
            ax_hm.text(
                tx,
                i,
                f"1st-err med #{med:.0f}",
                ha=ha,
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="#08306b",
                bbox={"facecolor": "white", "edgecolor": "#08306b", "alpha": 0.82, "pad": 1.4, "lw": 0.6},
            )

    cbar = fig.colorbar(im, ax=ax_hm, pad=0.015, fraction=0.025)
    cbar.set_label("Error rate (%)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.0)

    tier_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b"]

    # Panel 2 (bottom-left): Error-rate histogram (%) vs bucket |amp| rank
    ax_rate = fig.add_subplot(gs[1, 0])
    max_rate_y = 1.0
    for i, t in enumerate(tiers):
        color = tier_colors[i % len(tier_colors)]
        edges, vals = _bin_rate_pct(t)
        vals_ext = np.append(vals, vals[-1])
        med_str = f", 1st med #{t.first_err_rank_median:.0f}" if t.first_err_rank_median is not None else ""
        label = f"{t.name} ({t.error_rate * 100:.2f}%{med_str})"
        ax_rate.step(edges, vals_ext, where="post", color=color, lw=1.8, label=label)
        ax_rate.fill_between(edges, 0.0, vals_ext, step="post", color=color, alpha=0.10)
        if vals.size:
            max_rate_y = max(max_rate_y, float(vals.max()))
        if t.name in cmp_map:
            c_edges, c_vals = _bin_rate_pct(cmp_map[t.name])
            c_ext = np.append(c_vals, c_vals[-1])
            ax_rate.step(c_edges, c_ext, where="post", color=color, lw=1.2, ls="--", alpha=0.75)
            if c_vals.size:
                max_rate_y = max(max_rate_y, float(c_vals.max()))

    ax_rate.set_xlim(0.0, float(max_c))
    ax_rate.set_ylim(0.0, max_rate_y * 1.15)
    ax_rate.set_xlabel("Bucket |amp| rank (0 = loudest)")
    ax_rate.set_ylabel("Error rate (%)")
    ax_rate.set_title("Error-Rate Histogram by Rank (matched-rank tier comparison)", fontsize=9.8)
    ax_rate.grid(alpha=0.25)
    ax_rate.legend(fontsize=7.6, loc="upper left")

    # Panel 3 (bottom-right): a² error-mass histogram (×1e-3 per bin) vs bucket |amp| rank
    ax_a2 = fig.add_subplot(gs[1, 1])
    max_a2_y = 1e-3
    for i, t in enumerate(tiers):
        color = tier_colors[i % len(tier_colors)]
        edges, vals = _bin_a2_mass(t)
        vals_ext = np.append(vals, vals[-1])
        label = f"{t.name} (Σ a² err = {t.naive_a2_mse * 1e3:.2f}×1e-3)"
        ax_a2.step(edges, vals_ext, where="post", color=color, lw=1.8, label=label)
        ax_a2.fill_between(edges, 0.0, vals_ext, step="post", color=color, alpha=0.12)
        if vals.size:
            max_a2_y = max(max_a2_y, float(vals.max()))
        if t.name in cmp_map:
            c_edges, c_vals = _bin_a2_mass(cmp_map[t.name])
            c_ext = np.append(c_vals, c_vals[-1])
            ax_a2.step(c_edges, c_ext, where="post", color=color, lw=1.2, ls="--", alpha=0.75)
            if c_vals.size:
                max_a2_y = max(max_a2_y, float(c_vals.max()))

    ax_a2.set_xlim(0.0, float(max_c))
    ax_a2.set_ylim(0.0, max_a2_y * 1.18)
    ax_a2.set_xlabel("Bucket |amp| rank (0 = loudest)")
    ax_a2.set_ylabel(f"a² error mass ×1e-3 (per {bin_w}-rank bin)")
    ax_a2.set_title("Energy-Weighted Error Histogram (a² · 1[wrong] by Rank)", fontsize=9.8)
    ax_a2.grid(alpha=0.25)
    ax_a2.legend(fontsize=7.6, loc="upper right")

    fig.subplots_adjust(top=0.89, bottom=0.09, left=0.08, right=0.95)
    return fig


def plot_lane_geometry_and_sudoku(
    geom_audit: LaneGeometryAudit,
    sudoku_audit: SudokuAudit | None = None,
    *,
    compare_geom: LaneGeometryAudit | None = None,
    compare_sudoku: SudokuAudit | None = None,
) -> Figure:
    """3-panel lane co-adaptation & Sudoku headroom: collision avoidance, same-lane correlation, linear rescue."""
    fig = _new_figure((16.2, 4.7), dpi=135)
    title_cmp = f" vs {compare_geom.run}" if compare_geom is not None else ""
    fig.suptitle(
        f"{geom_audit.run}{title_cmp} — Lane Co-Adaptation & Linear Sudoku Headroom (val[:{geom_audit.n_eval:,}])",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    axes = fig.subplots(1, 3)
    tiers = geom_audit.tiers
    n_t = len(tiers)
    x = np.arange(n_t)
    tier_labels = [t.name.split("_")[0] for t in tiers]

    # Panel 1: Energy-weighted collision score ratio vs random permutation null (1.0x = random)
    ax = axes[0]
    ratios = [t.collision_score_ratio for t in tiers]
    if compare_geom is not None:
        w = 0.34
        cmp_r = []
        for t in tiers:
            try:
                cmp_r.append(compare_geom.tier(t.name).collision_score_ratio)
            except KeyError:
                cmp_r.append(1.0)
        ax.bar(x - w / 2.0, cmp_r, width=w, color="#cccccc", edgecolor="#666666", lw=0.7, label=compare_geom.run)
        bars = ax.bar(x + w / 2.0, ratios, width=w, color="#08519c", label=geom_audit.run)
    else:
        bars = ax.bar(x, ratios, width=0.48, color="#08519c", label=geom_audit.run)
    ax.axhline(1.0, color="#444444", ls="--", lw=1.2, label="Random permutation (1.0×)")
    for bar, t in zip(bars, tiers, strict=True):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.03,
            f"{h:.2f}×\n(p{t.collision_score_pct:.0f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels)
    ax.set_ylabel("Collision score / random null")
    ax.set_ylim(0, max(max(ratios, default=1.0), 1.15) * 1.25)
    ax.set_title("Top-RMS Lane Collision Avoidance")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=7.4, loc="upper right")

    # Panel 2: Same-lane vs global correlation (anti-swap adaptation)
    ax = axes[1]
    top_corrs = [t.same_lane_top_corr for t in tiers]
    all_corrs = [t.same_lane_all_corr for t in tiers]
    w = 0.34
    b1 = ax.bar(x - w / 2.0, top_corrs, width=w, color="#377eb8", label=f"Same-lane top-{geom_audit.top_k}")
    b2 = ax.bar(x + w / 2.0, all_corrs, width=w, color="#9ecae1", label="Same-lane all pairs")
    ax.axhline(
        geom_audit.global_top_corr,
        color="#e41a1c",
        ls="--",
        lw=1.3,
        label=f"Global top-{geom_audit.top_k} ({geom_audit.global_top_corr:+.3f})",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.006 if h >= 0 else -0.006
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + offset, f"{h:+.2f}", ha="center", va=va, fontsize=7.3)
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels)
    ax.set_ylabel("Mean pairwise Pearson corr")
    y_hi = max([*top_corrs, *all_corrs, 0.05])
    y_lo = min([*top_corrs, *all_corrs, geom_audit.global_top_corr, 0.0])
    ax.set_ylim(y_lo - 0.04, y_hi * 1.28 + 0.02)
    ax.set_title("Emergent Same-Lane Correlation")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel 3: Lane-masked linear Sudoku rescue rate on Resolver errors
    ax = axes[2]
    if sudoku_audit is None:
        ax.text(0.5, 0.5, "Sudoku audit unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        occ1_rescue = [(t.linear_rescue_occ1 or 0.0) * 100.0 for t in sudoku_audit.tiers]
        swap_same = [(t.linear_rescue_occ2_same or 0.0) * 100.0 for t in sudoku_audit.tiers]
        swap_opp = [(t.linear_rescue_occ2_opp or 0.0) * 100.0 for t in sudoku_audit.tiers]
        w3 = 0.25
        b_o1 = ax.bar(x - w3, occ1_rescue, width=w3, color="#d73027", label="occ=1 errors rescued")
        b_ss = ax.bar(x, swap_same, width=w3, color="#4575b4", label="occ=2 same-sign swaps")
        b_so = ax.bar(x + w3, swap_opp, width=w3, color="#762a83", label="occ=2 opp-sign swaps")
        if compare_sudoku is not None:
            cmp_o1 = []
            for t in sudoku_audit.tiers:
                try:
                    cmp_o1.append((compare_sudoku.tier(t.name).linear_rescue_occ1 or 0.0) * 100.0)
                except KeyError:
                    cmp_o1.append(0.0)
            ax.plot(x - w3, cmp_o1, "ko", ms=4.5, label=f"{compare_sudoku.run} occ=1")
        for bars in (b_o1, b_ss, b_so):
            for bar in bars:
                h = bar.get_height()
                if h > 0.5:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        h + 1.2,
                        f"{h:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.0,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([t.name.split("_")[0] for t in sudoku_audit.tiers])
        ax.set_ylabel("Linear Sudoku rescue (%)")
        ax.set_ylim(0, max([*occ1_rescue, *swap_same, *swap_opp, 25.0]) * 1.38)
        r2_str = " · ".join(f"{lbl}:{val:.2f}" for lbl, val in sudoku_audit.r2_bands)
        ax.set_title(f"Linear Sudoku Rescue on Fails\n(LOO R²: {r2_str})", fontsize=9.2)
        ax.grid(alpha=0.25, axis="y")
        ax.legend(fontsize=7.0, loc="upper right")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return fig
