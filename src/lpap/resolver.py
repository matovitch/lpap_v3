"""Resolver: infers the probe of every bucket from the whole code (renamed from v2 decoder)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import nn

from lpap.geometry import PairGeometry
from lpap.transformer import TransformerBlock

RMS_EPS = 1e-6
LOG_SCALE = 0.1
RICH_FEATURE_COUNT = 10


@dataclass(frozen=True)
class ResolverConfig:
    hidden_dim: int
    layer_count: int
    head_count: int
    enriched_inputs: bool | None = None


class Resolver(nn.Module):
    """``(a, w)`` → probe logits ``(B, C, P)`` over the collision set ``S(b, d_b)``.

    Never receives probe information. Buckets fed from the same source lane
    share the lane embedding, so they can coordinate on distinct probes.
    When ``config.enriched_inputs`` is enabled, each bucket token also receives
    an explicit bucket embedding ``b`` and a smooth MLP over multi-scale log
    amplitude, eviction-floor & geometric-mean margins, same-lane occupancy
    ``occ_b`` (including ``1 / occ_b`` singleton contrast), and both magnitude
    and signed same-lane contrast — all derived strictly from ``(a, w)``.
    """

    def __init__(self, geometry: PairGeometry, config: ResolverConfig) -> None:
        super().__init__()
        if geometry.is_lossless:
            raise ValueError("the lossless pair has no resolver")
        hidden = config.hidden_dim
        self.probe_count = geometry.probe_count
        self.enriched_inputs = bool(config.enriched_inputs)
        self.amplitude = nn.Linear(1, hidden)
        self.source_lane = nn.Embedding(geometry.bucket_count, hidden)
        self.dib = nn.Linear(geometry.k_max, hidden, bias=False)
        if self.enriched_inputs:
            self.bucket = nn.Embedding(geometry.bucket_count, hidden)
            self.rich_features = nn.Sequential(
                nn.Linear(RICH_FEATURE_COUNT, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            )
            # Zero-init residual additions so step 0 preserves baseline source_lane alignment.
            nn.init.zeros_(self.bucket.weight)
            nn.init.zeros_(self.rich_features[-1].weight)
            nn.init.zeros_(self.rich_features[-1].bias)
        self.blocks = nn.ModuleList(TransformerBlock(hidden, config.head_count) for _ in range(config.layer_count))
        self.output_norm = nn.LayerNorm(hidden)
        self.output = nn.Linear(hidden, geometry.probe_count)
        self.register_buffer("source_lanes", geometry.source_lanes().cpu(), persistent=False)

    def _compute_rich_features(
        self,
        amp_f: Float[torch.Tensor, "batch c"],
        a_sq: Float[torch.Tensor, "batch c"],
        rms: Float[torch.Tensor, "batch 1"],
        normed_f: Float[torch.Tensor, "batch c"],
        dib_weights: Float[torch.Tensor, "batch c k"],
    ) -> Float[torch.Tensor, "batch c 10"]:
        """Detached fp32 features derived solely from ``(amplitudes, dib_weights)``.

        Detached from ``(amplitudes, dib_weights)`` so ``resolver_through`` keeps
        clean linear input gradients into the Energizer while ``res_ce`` still trains
        ``self.rich_features`` on the exact forward features.
        """
        amp_f = amp_f.detach()
        a_sq = a_sq.detach()
        rms = rms.detach()
        normed_f = normed_f.detach()
        w_f = dib_weights.detach().float()
        batch, bucket_count = amp_f.shape
        src_idx = self.source_lanes.reshape(1, -1).expand(batch, -1)

        lane_occ = w_f.new_zeros(batch, bucket_count).scatter_add(1, src_idx, w_f.flatten(1))
        occ_b = (w_f * lane_occ[:, self.source_lanes]).sum(dim=-1)
        occ_safe = occ_b.clamp_min(RMS_EPS)

        lane_e2 = w_f.new_zeros(batch, bucket_count).scatter_add(1, src_idx, (w_f * a_sq.unsqueeze(-1)).flatten(1))
        lane_mean_sq = (w_f * lane_e2[:, self.source_lanes]).sum(dim=-1) / occ_safe

        lane_sum_n = w_f.new_zeros(batch, bucket_count).scatter_add(
            1, src_idx, (w_f * normed_f.unsqueeze(-1)).flatten(1)
        )
        lane_mean_n = (w_f * lane_sum_n[:, self.source_lanes]).sum(dim=-1) / occ_safe

        log_a = 0.5 * torch.log(a_sq + RMS_EPS)
        min_sq = a_sq.amin(dim=-1, keepdim=True)
        scaled = normed_f / LOG_SCALE

        return torch.stack(
            (
                normed_f,
                torch.asinh(scaled),
                0.5 * torch.log1p(scaled.square()),
                torch.log(rms).expand_as(amp_f),
                log_a - 0.5 * torch.log(min_sq + RMS_EPS),
                log_a - log_a.mean(dim=-1, keepdim=True),
                torch.log1p(occ_b.clamp_min(0.0)),
                1.0 / occ_b.clamp_min(0.5),
                log_a - 0.5 * torch.log(lane_mean_sq + RMS_EPS),
                torch.asinh((normed_f - lane_mean_n) / LOG_SCALE),
            ),
            dim=-1,
        )

    def forward(
        self,
        amplitudes: Float[torch.Tensor, "batch c"],
        dib_weights: Float[torch.Tensor, "batch c k"],
    ) -> Float[torch.Tensor, "batch c p"]:
        amp_f = amplitudes.float()
        a_sq = amp_f.square()
        rms = a_sq.mean(dim=-1, keepdim=True).add(RMS_EPS).sqrt()
        normed_f = amp_f / rms
        normed = normed_f.to(amplitudes.dtype)
        lanes = self.source_lane(self.source_lanes)
        hidden = (
            self.amplitude(normed.unsqueeze(-1))
            + torch.einsum("bck,ckh->bch", dib_weights.to(lanes.dtype), lanes)
            + self.dib(dib_weights.to(self.dib.weight.dtype))
        )
        if self.enriched_inputs:
            rich = self._compute_rich_features(amp_f, a_sq, rms, normed_f, dib_weights).to(amplitudes.dtype)
            hidden = hidden + self.bucket.weight.unsqueeze(0) + self.rich_features(rich)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.output_norm(hidden))
