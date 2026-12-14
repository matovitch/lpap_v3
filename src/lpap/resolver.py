"""Resolver: Reverse-Cascade Bayesian probe inference from the transmitted LPAP code."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import nn
from torch.nn import functional as F

from lpap.geometry import PairGeometry
from lpap.transformer import TransformerBlock

RMS_EPS = 1e-6
LOG_SCALE = 0.1
RICH_FEATURE_COUNT = 16


@dataclass(frozen=True)
class ResolverConfig:
    hidden_dim: int
    layer_count: int
    head_count: int
    sinkhorn_iters: int = 8
    min_log_sig: float = -2.5

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.layer_count <= 0:
            raise ValueError(f"layer_count must be positive, got {self.layer_count}")
        if self.head_count <= 0 or self.hidden_dim % self.head_count != 0:
            raise ValueError(f"head_count={self.head_count} must evenly divide hidden_dim={self.hidden_dim}")
        if self.sinkhorn_iters < 0:
            raise ValueError(f"sinkhorn_iters must be non-negative, got {self.sinkhorn_iters}")
        if not math.isfinite(self.min_log_sig) or self.min_log_sig >= 2.0:
            raise ValueError(f"min_log_sig must be finite and < 2.0, got {self.min_log_sig}")


def log_evict_prob(M: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Exact differentiable ``log P(|X| <= M)`` for ``X ~ N(mu, sigma^2)``, fp32-safe."""
    sig = sigma.clamp_min(1e-4)
    inv_s = 1.0 / (sig * math.sqrt(2.0))
    p = 0.5 * (torch.erf((M - mu) * inv_s) - torch.erf((-M - mu) * inv_s))
    dist = F.relu(mu.abs() - M)
    asymp = -0.5 * (dist / sig).square() - 1.5
    return torch.where(p > 1e-5, p.clamp_min(1e-6).log(), asymp).clamp(-30.0, 0.0)


def _sinkhorn_step(
    log_q: torch.Tensor,
    log_s: torch.Tensor,
    log_slack_mass: torch.Tensor,
    w_f: torch.Tensor,
    source_lanes: torch.Tensor,
    src_idx_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, bucket_count, probe_count = log_q.shape
    log_q = log_q - torch.logsumexp(log_q, dim=-1, keepdim=True)
    log_s = log_s - torch.logsumexp(log_s, dim=-1, keepdim=True) + log_slack_mass
    q = log_q.exp()
    weighted_q = (w_f.unsqueeze(-1) * q.unsqueeze(-2)).reshape(batch, -1, probe_count)
    col_sum = log_s.exp() + q.new_zeros(batch, bucket_count, probe_count).scatter_add(1, src_idx_p, weighted_q)
    log_col = col_sum.clamp_min(1e-12).log()
    col_b = (w_f.unsqueeze(-1) * log_col[:, source_lanes]).sum(dim=2)
    return log_q - col_b, log_s - log_col


_compiled_sinkhorn_step = torch.compile(_sinkhorn_step)


@torch.compiler.disable
def sinkhorn_slack_zero(
    score: torch.Tensor,
    w_f: torch.Tensor,
    source_lanes: torch.Tensor,
    n_iters: int = 8,
    *,
    compile_step: bool = False,
) -> torch.Tensor:
    """Differentiable Slack-0 Partial-Matching Sinkhorn in fp32.

    Every bucket row sums to 1; each lane's virtual evicted row has score 0 and
    sums to ``P - m_l``; every ``(lane l, probe p)`` column sums to 1 across its
    surviving buckets plus the slack row. Differentiable w.r.t. both ``score``
    and soft ``w_f``.

    Loops outside any outer ``torch.compile`` graph and optionally compiles a
    single Sinkhorn iteration so TorchInductor never unrolls ``n_iters`` copies.
    """
    batch, bucket_count, probe_count = score.shape
    log_q = score.float()
    src_idx = source_lanes.reshape(1, -1).expand(batch, -1)
    src_idx_p = src_idx.unsqueeze(-1).expand(batch, -1, probe_count)

    m_l = w_f.new_zeros(batch, bucket_count).scatter_add(1, src_idx, w_f.flatten(1))
    log_slack_mass = (float(probe_count) - m_l).clamp_min(1e-4).log().unsqueeze(-1)
    log_s = log_q.new_zeros(batch, bucket_count, probe_count)
    step_fn = _compiled_sinkhorn_step if (compile_step and score.is_cuda) else _sinkhorn_step

    for _ in range(n_iters):
        log_q, log_s = step_fn(log_q, log_s, log_slack_mass, w_f, source_lanes, src_idx_p)

    return log_q - torch.logsumexp(log_q, dim=-1, keepdim=True)


class PerLaneProbeHead(nn.Module):
    """Per-lane per-probe bilinear classifier ``W[l, p] @ h_b + b[l, p]`` via batched GEMM.

    Exact and differentiable for arbitrary soft ``dib_weights`` without
    materializing ``(B, C, K, P, d)``.
    """

    def __init__(self, geometry: PairGeometry, hidden_dim: int) -> None:
        super().__init__()
        bucket_count, probe_count = geometry.bucket_count, geometry.probe_count
        self.probe_count = probe_count
        self.k_max = geometry.k_max
        self.weight = nn.Parameter(torch.randn(bucket_count, probe_count, hidden_dim) * (hidden_dim**-0.5))
        self.bias = nn.Parameter(torch.zeros(bucket_count, probe_count))
        self.register_buffer("source_lanes", geometry.source_lanes().cpu(), persistent=False)

    def forward(
        self,
        h: Float[torch.Tensor, "batch c d"],
        dib_weights: Float[torch.Tensor, "batch c k"],
    ) -> Float[torch.Tensor, "batch c p"]:
        batch, bucket_count, hidden = h.shape
        k_max, probe_count = self.k_max, self.probe_count
        w_src = self.weight[self.source_lanes].reshape(bucket_count, k_max * probe_count, hidden).transpose(1, 2)
        scores = torch.bmm(h.transpose(0, 1), w_src).transpose(0, 1).reshape(batch, bucket_count, k_max, probe_count)
        b_src = self.bias[self.source_lanes]
        w = dib_weights.to(scores.dtype)
        return (w.unsqueeze(-1) * (scores + b_src.unsqueeze(0))).sum(dim=2)


class Resolver(nn.Module):
    """``(a, w)`` → fp32 probe log-probabilities ``(B, C, P)`` over the collision set ``S(b, d_b)``.

    Never receives probe information. Combines:
    1. A per-coordinate Gaussian marginal + exact LPAP eviction-ceiling prior
       ``s_keep - λ·log P(|e| <= M_l)`` where ``M_l = min_{j in W(l)} |a_j|``.
    2. A compact bucket Transformer over raw & RMS-normalized amplitudes,
       source-lane / DIB / bucket embeddings, detached window & lane stats, and
       detached Bayes features.
    3. A per-lane batched-GEMM ``PerLaneProbeHead`` adding contextual residuals.
    4. Differentiable Slack-0 Sinkhorn enforcing per-lane mutual exclusion while
       accounting for evicted probes.
    """

    def __init__(self, geometry: PairGeometry, config: ResolverConfig) -> None:
        super().__init__()
        if geometry.is_lossless:
            raise ValueError("the lossless pair has no resolver")
        bucket_count = geometry.bucket_count
        probe_count = geometry.probe_count
        k_max = geometry.k_max
        hidden = config.hidden_dim

        self.probe_count = probe_count
        self.k_max = k_max
        self.sinkhorn_iters = config.sinkhorn_iters
        self.min_log_sig = float(config.min_log_sig)

        self.amp_proj = nn.Linear(2, hidden)
        self.source_lane = nn.Embedding(bucket_count, hidden)
        self.dib = nn.Linear(k_max, hidden, bias=False)
        self.bucket = nn.Embedding(bucket_count, hidden)
        self.rich_features = nn.Sequential(
            nn.Linear(RICH_FEATURE_COUNT, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        nn.init.zeros_(self.bucket.weight)
        nn.init.zeros_(self.rich_features[-1].weight)
        nn.init.zeros_(self.rich_features[-1].bias)

        self.mu0 = nn.Parameter(torch.zeros(bucket_count, probe_count))
        self.log_sig0 = nn.Parameter(torch.full((bucket_count, probe_count), -0.5))
        self.evict_scale = nn.Parameter(torch.ones(1))
        self.bayes_proj = nn.Linear(probe_count * 2, hidden)
        nn.init.zeros_(self.bayes_proj.weight)
        nn.init.zeros_(self.bayes_proj.bias)

        self.blocks = nn.ModuleList(
            TransformerBlock(hidden, config.head_count, token_count=bucket_count) for _ in range(config.layer_count)
        )
        self.output_norm = nn.LayerNorm(hidden)
        self.probe_head = PerLaneProbeHead(geometry, hidden)
        self.log_temp = nn.Parameter(torch.zeros(1))
        self.register_buffer("source_lanes", geometry.source_lanes().cpu(), persistent=False)

    def _compute_features(
        self,
        amp_f: Float[torch.Tensor, "batch c"],
        a_sq: Float[torch.Tensor, "batch c"],
        rms: Float[torch.Tensor, "batch 1"],
        normed_f: Float[torch.Tensor, "batch c"],
        w_f: Float[torch.Tensor, "batch c k"],
    ) -> tuple[Float[torch.Tensor, "batch c 16"], Float[torch.Tensor, "batch c"]]:
        """Detached fp32 window/lane features and per-bucket eviction ceiling ``M_b``."""
        af = amp_f.detach()
        sq = a_sq.detach()
        rf = rms.detach()
        nf = normed_f.detach()
        wf = w_f.detach()
        batch, bucket_count = af.shape
        src_idx = self.source_lanes.reshape(1, -1).expand(batch, -1)

        lane_occ = wf.new_zeros(batch, bucket_count).scatter_add(1, src_idx, wf.flatten(1))
        occ_b = (wf * lane_occ[:, self.source_lanes]).sum(dim=-1)
        occ_safe = occ_b.clamp_min(RMS_EPS)

        lane_e2 = wf.new_zeros(batch, bucket_count).scatter_add(1, src_idx, (wf * sq.unsqueeze(-1)).flatten(1))
        lane_mean_sq = (wf * lane_e2[:, self.source_lanes]).sum(dim=-1) / occ_safe

        lane_sum_n = wf.new_zeros(batch, bucket_count).scatter_add(1, src_idx, (wf * nf.unsqueeze(-1)).flatten(1))
        lane_mean_n = (wf * lane_sum_n[:, self.source_lanes]).sum(dim=-1) / occ_safe

        log_a = 0.5 * torch.log(sq + RMS_EPS)
        log_rms = torch.log(rf).expand_as(af)
        min_sq = sq.amin(dim=-1, keepdim=True)
        scaled = nf / LOG_SCALE
        scaled_raw = af / LOG_SCALE

        # Exact cyclic LPAP probe window W(l) = {l, ..., l + k_max - 1} mod C.
        padded = torch.cat((sq, sq[:, : self.k_max - 1]), dim=1)
        log_win = 0.5 * torch.log(padded.unfold(1, self.k_max, 1) + RMS_EPS)
        ceil_log_b = (wf * log_win.amin(dim=-1)[:, self.source_lanes]).sum(dim=-1)
        wmean_b = (wf * log_win.mean(dim=-1)[:, self.source_lanes]).sum(dim=-1)
        wmax_b = (wf * log_win.amax(dim=-1)[:, self.source_lanes]).sum(dim=-1)
        m_b = ceil_log_b.exp()

        feats = torch.stack(
            (
                af,
                torch.asinh(scaled_raw),
                nf,
                torch.asinh(scaled),
                0.5 * torch.log1p(scaled.square()),
                log_rms,
                log_a - 0.5 * torch.log(min_sq + RMS_EPS),
                log_a - log_a.mean(dim=-1, keepdim=True),
                torch.log1p(occ_b.clamp_min(0.0)),
                1.0 / occ_b.clamp_min(0.5),
                log_a - 0.5 * torch.log(lane_mean_sq + RMS_EPS),
                torch.asinh((nf - lane_mean_n) / LOG_SCALE),
                log_a - ceil_log_b,
                ceil_log_b - log_rms,
                log_a - wmean_b,
                wmax_b - log_a,
            ),
            dim=-1,
        )
        return feats, m_b

    def forward(
        self,
        amplitudes: Float[torch.Tensor, "batch c"],
        dib_weights: Float[torch.Tensor, "batch c k"],
    ) -> Float[torch.Tensor, "batch c p"]:
        amp_f = amplitudes.float()
        a_sq = amp_f.square()
        rms = a_sq.mean(dim=-1, keepdim=True).add(RMS_EPS).sqrt()
        normed_f = amp_f / rms
        w_f = dib_weights.float()

        with torch.no_grad():
            rich, m_b = self._compute_features(amp_f, a_sq, rms, normed_f, w_f)

        mu_b = torch.einsum("bck,ckp->bcp", w_f, self.mu0[self.source_lanes])
        sig_b = torch.einsum("bck,ckp->bcp", w_f, self.log_sig0.clamp(self.min_log_sig, 2.0).exp()[self.source_lanes])
        s_keep0 = (-0.5 * ((amp_f.unsqueeze(-1) - mu_b) / sig_b).square() - sig_b.log()).clamp(-50.0, 10.0)
        s_drop0 = log_evict_prob(m_b.unsqueeze(-1), mu_b, sig_b)
        bayes_skip = s_keep0 - self.evict_scale * s_drop0

        dtype = self.amp_proj.weight.dtype
        w_in = dib_weights.to(dtype)
        amp_pair = torch.stack((amp_f, normed_f), dim=-1).to(dtype)
        lanes = self.source_lane.weight[self.source_lanes]
        # Detached Bayes token features keep resolver_through input grads clean while res_ce trains bayes_proj.
        bayes_in = torch.cat((s_keep0.detach().clamp(-10.0, 5.0), s_drop0.detach().clamp(-10.0, 0.0)), dim=-1) / 5.0

        hidden = (
            self.amp_proj(amp_pair)
            + torch.einsum("bck,ckh->bch", w_in, lanes)
            + self.dib(w_in)
            + self.bucket.weight.unsqueeze(0)
            + self.rich_features(rich.to(dtype))
            + self.bayes_proj(bayes_in.to(dtype))
        )
        for block in self.blocks:
            hidden = block(hidden)

        logits = self.probe_head(self.output_norm(hidden), dib_weights).float() + bayes_skip
        if self.sinkhorn_iters > 0:
            temp = self.log_temp.clamp(-1.5, 2.0).exp()
            return sinkhorn_slack_zero(
                logits * temp,
                w_f,
                self.source_lanes,
                n_iters=self.sinkhorn_iters,
                compile_step=torch.compiler.is_compiling(),
            )
        return logits
