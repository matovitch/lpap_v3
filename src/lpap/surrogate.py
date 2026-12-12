"""SoftLPAPSurrogate: differentiable relaxation of exact LPAP with learnable τ (FOUNDATION §2.1)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from jaxtyping import Float
from torch import nn
from torch.nn import functional as F

from lpap.geometry import PairGeometry

RMS_EPS = 1e-8
MAG_EPS = 1e-10
SLOT_EPS = 1e-8
PROB_EPS = 1e-7

_COMPILED_ROLL_STEP: Callable[..., tuple[torch.Tensor, ...]] | None = None


@dataclass(frozen=True)
class SurrogateConfig:
    """SoftLPAP knobs. ``tau`` is per lossy pair (or length-1 to broadcast) used as init for learnable τ."""

    tau: tuple[float, ...] = (0.05,)
    grad_scale: float = 0.2

    def __post_init__(self) -> None:
        if not self.tau:
            raise ValueError("surrogate.tau must be a non-empty list")
        if any(t <= 0.0 for t in self.tau):
            raise ValueError(f"surrogate.tau entries must be positive, got {self.tau!r}")
        if self.grad_scale < 0.0:
            raise ValueError(f"surrogate.grad_scale must be non-negative, got {self.grad_scale!r}")

    def tau_for(self, pair_index: int) -> float:
        """Resolve SoftLPAP temperature init for lossy pair ``pair_index`` (0-based)."""
        if len(self.tau) == 1:
            return self.tau[0]
        if not 0 <= pair_index < len(self.tau):
            raise ValueError(f"pair_index {pair_index} out of range for surrogate.tau (len {len(self.tau)})")
        return self.tau[pair_index]


def _soft_lpap_roll_step(
    lane_mag: torch.Tensor,
    lane_valid: torch.Tensor,
    lane_dist: torch.Tensor,
    bucket_mag: torch.Tensor,
    bucket_valid: torch.Tensor,
    bucket_dist: torch.Tensor,
    inv_tau: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One branchless triangular SoftLPAP roll step (width ``r`` → ``r + 1``)."""
    slot_exp = torch.softmax(lane_mag * inv_tau, dim=-1) * lane_valid
    slot_w = slot_exp / slot_exp.sum(dim=-1, keepdim=True).clamp_min(SLOT_EPS)
    cand_mag = (slot_w * lane_mag).sum(dim=-1)
    cand_valid = (slot_w * lane_valid).sum(dim=-1)
    cand_dist = (slot_w[..., None, None] * lane_dist).sum(dim=2)

    p_swap = torch.sigmoid((cand_mag - bucket_mag) * inv_tau) * cand_valid
    p_keep = 1.0 - p_swap

    new_bucket_mag = p_keep * bucket_mag + p_swap * cand_mag
    new_bucket_valid = p_keep * bucket_valid + p_swap * cand_valid
    # Kept incumbent keeps DIB in 0..r-1; incoming candidate advanced +1 bucket so DIB shifts to 1..r.
    new_bucket_dist = F.pad(p_keep[..., None, None] * bucket_dist, (0, 0, 0, 1)) + F.pad(
        p_swap[..., None, None] * cand_dist, (0, 0, 1, 0)
    )

    sw = p_swap.unsqueeze(-1) * slot_w
    stay = 1.0 - sw
    new_lane_mag = stay * lane_mag + sw * bucket_mag.unsqueeze(-1)
    new_lane_valid = stay * lane_valid + sw * bucket_valid.unsqueeze(-1)
    # Non-swapping lane items advanced +1 bucket (DIB 1..r); evicted incumbent sits at bucket DIB 0..r-1.
    new_lane_dist = F.pad(stay[..., None, None] * lane_dist, (0, 0, 1, 0)) + F.pad(
        sw[..., None, None] * bucket_dist.unsqueeze(2), (0, 0, 0, 1)
    )
    return new_lane_mag, new_lane_valid, new_lane_dist, new_bucket_mag, new_bucket_valid, new_bucket_dist


def _get_compiled_roll_step() -> Callable[..., tuple[torch.Tensor, ...]]:
    global _COMPILED_ROLL_STEP
    if _COMPILED_ROLL_STEP is None:
        _COMPILED_ROLL_STEP = torch.compile(_soft_lpap_roll_step, dynamic=True)
    return _COMPILED_ROLL_STEP


class SoftLPAPSurrogate(nn.Module):
    """Differentiable SoftLPAP with a learnable positive temperature ``tau``.

    Maps folded tokens ``(B, C, P)`` → local-class log-probabilities
    ``(B, C, k_max·P)`` (class ``c = d·P + p``) by unrolling ``k_max`` soft
    displacement rolls in fp32 with triangular DIB width ``1 .. k_max``.

    Call with ``train_tau=False`` (default) for LPAP STE into the energizer: ``tau``
    is detached so reconstruction does not update it. Call with ``train_tau=True``
    on detached tokens for hard-LPAP CE that updates only ``tau``.
    ``grad_scale`` scales the backward gradient into ``tokens`` (STE path only).
    """

    _eye_p: torch.Tensor
    log_tau: nn.Parameter

    def __init__(
        self,
        geometry: PairGeometry,
        config: SurrogateConfig,
        *,
        pair_index: int = 0,
        compile_step: bool = False,
    ) -> None:
        super().__init__()
        if geometry.is_lossless:
            raise ValueError("the lossless pair has no surrogate")
        self.k_max = geometry.k_max
        self.probe_count = geometry.probe_count
        tau0 = float(config.tau_for(pair_index))
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau0), dtype=torch.float32))
        self.grad_scale = config.grad_scale
        self.compile_step = compile_step
        self.register_buffer("_eye_p", torch.eye(geometry.probe_count, dtype=torch.float32), persistent=False)

    @property
    def tau(self) -> torch.Tensor:
        """Positive SoftLPAP temperature (0-dim)."""
        return self.log_tau.exp()

    def _run_step(
        self,
        work_mag: torch.Tensor,
        work_valid: torch.Tensor,
        work_dist: torch.Tensor,
        bucket_mag: torch.Tensor,
        bucket_valid: torch.Tensor,
        bucket_dist: torch.Tensor,
        inv_tau: torch.Tensor,
        use_compiled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lm = torch.roll(work_mag, shifts=1, dims=1)
        lv = torch.roll(work_valid, shifts=1, dims=1)
        ld = torch.roll(work_dist, shifts=1, dims=1)
        if use_compiled:
            if lm.shape[0] > 1:
                for tensor in (lm, lv, ld, bucket_mag, bucket_valid, bucket_dist):
                    torch._dynamo.mark_dynamic(tensor, 0)
            torch._dynamo.mark_dynamic(ld, 3)
            torch._dynamo.mark_dynamic(bucket_dist, 2)
            step_fn: Any = _get_compiled_roll_step()
        else:
            step_fn = _soft_lpap_roll_step
        return step_fn(lm, lv, ld, bucket_mag, bucket_valid, bucket_dist, inv_tau)

    def forward(
        self,
        tokens: Float[torch.Tensor, "batch c p"],
        *,
        train_tau: bool = False,
    ) -> Float[torch.Tensor, "batch c classes"]:
        batch, buckets, probes = tokens.shape
        tau = self.tau if train_tau else self.tau.detach()
        inv_tau = 1.0 / tau
        # CE path keeps a separate autograd graph through tau — stay eager to avoid a
        # second TorchInductor compile (host RAM / OOM risk alongside the STE graph).
        use_compiled = self.compile_step and tokens.is_cuda and not train_tau

        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            tokens_f = tokens.float()
            rms = tokens_f.square().mean(dim=(-2, -1), keepdim=True).add(RMS_EPS).sqrt()
            mag = (tokens_f.square() + MAG_EPS).sqrt() / rms

            slot_w0 = torch.softmax(mag * inv_tau, dim=-1)
            bucket_mag = (slot_w0 * mag).sum(dim=-1)
            bucket_valid = torch.ones_like(bucket_mag)
            bucket_dist = slot_w0.unsqueeze(2)
            work_valid = 1.0 - slot_w0
            work_mag = work_valid * mag
            work_dist = self._eye_p.view(1, 1, probes, 1, probes).expand(batch, buckets, probes, 1, probes)

            for _ in range(self.k_max - 1):
                work_mag, work_valid, work_dist, bucket_mag, bucket_valid, bucket_dist = self._run_step(
                    work_mag,
                    work_valid,
                    work_dist,
                    bucket_mag,
                    bucket_valid,
                    bucket_dist,
                    inv_tau,
                    use_compiled,
                )

            logits = bucket_dist.flatten(-2).clamp_min(PROB_EPS).log()
            # Scale only the token STE path; do not shrink CE grads into tau.
            if not train_tau and self.grad_scale != 1.0 and torch.is_grad_enabled() and logits.requires_grad:
                logits = logits.detach() + self.grad_scale * (logits - logits.detach())
            return logits
