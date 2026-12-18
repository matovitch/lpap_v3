"""Sudoku-Hybrid Resolver: amplitude-leak-free coordinate message passing + global self-masked Transformer.

Architecture (strictly ``d(logits)/d(amplitudes) == 0``):
  1. ``mp_before`` rounds of zero-mean centered ``CoordMP`` with exact Robin Hood
     forward eviction-window quiet evidence + Slack-0 Partial-Matching Sinkhorn.
  2. ``layer_count`` self-masked global Transformer blocks over belief-weighted
     canonical coordinate embeddings + zero-init residual candidate dot-product scoring.
  3. ``mp_after`` final rounds of ``CoordMP`` + Sinkhorn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import nn
from torch.nn import functional as F

from lpap.geometry import PairGeometry
from lpap.transformer import SelfMaskedTransformerBlock

EMA_MOMENTUM = 0.05


@dataclass(frozen=True)
class ResolverConfig:
    """TOML-configurable balance between CoordMP, global Transformer, and Sinkhorn."""

    hidden_dim: int = 128
    layer_count: int = 2
    head_count: int = 4
    mlp_multiplier: int = 2
    mp_before: int = 1
    mp_after: int = 2
    mp_hidden_dim: int = 32
    sinkhorn_iters: int = 8
    sinkhorn_mid_iters: int = 4
    share_graph: bool = True

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.layer_count < 0:
            raise ValueError(f"layer_count must be non-negative, got {self.layer_count}")
        if self.head_count <= 0 or self.hidden_dim % self.head_count != 0:
            raise ValueError(f"head_count={self.head_count} must evenly divide hidden_dim={self.hidden_dim}")
        if self.mlp_multiplier <= 0:
            raise ValueError(f"mlp_multiplier must be positive, got {self.mlp_multiplier}")
        if self.mp_before < 0 or self.mp_after < 0:
            raise ValueError(f"mp_before/mp_after must be non-negative, got {self.mp_before}/{self.mp_after}")
        if self.mp_before + self.mp_after + self.layer_count == 0:
            raise ValueError("resolver must have at least one MP round or Transformer layer")
        if self.mp_hidden_dim <= 0:
            raise ValueError(f"mp_hidden_dim must be positive, got {self.mp_hidden_dim}")
        if self.sinkhorn_iters < 0 or self.sinkhorn_mid_iters < 0:
            raise ValueError(
                f"sinkhorn_iters/sinkhorn_mid_iters must be non-negative, got {self.sinkhorn_iters}/{self.sinkhorn_mid_iters}"
            )


def rank_sign_features(
    amplitudes: Float[torch.Tensor, "batch c"],
) -> tuple[Float[torch.Tensor, "batch c"], Float[torch.Tensor, "batch c"]]:
    """Detached linear magnitude rank in ``[0, 1]`` and sign in ``{-1, +1}`` (``d(feat)/da == 0``)."""
    a = amplitudes.detach().float()
    c = a.shape[-1]
    order = a.abs().argsort(dim=-1)
    ranks = torch.empty_like(a)
    grid = torch.linspace(0.0, 1.0, c, device=a.device, dtype=a.dtype).expand_as(a)
    ranks.scatter_(-1, order, grid)
    signs = torch.where(a >= 0.0, 1.0, -1.0)
    return ranks, signs


def lane_occupancy(
    dib_weights: Float[torch.Tensor, "batch c k"],
    source_lanes: torch.Tensor,
) -> Float[torch.Tensor, "batch c"]:
    """Expected surviving occupancy of each bucket's source lane."""
    batch, bucket_count, _ = dib_weights.shape
    w = dib_weights.float()
    flat_lanes = source_lanes.reshape(1, -1).expand(batch, -1)
    lane_mass = w.new_zeros(batch, bucket_count).scatter_add(1, flat_lanes, w.flatten(1))
    return (w * lane_mass[:, source_lanes]).sum(dim=-1)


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
    surviving buckets plus the slack row. When ``n_iters == 0``, falls back to
    plain row-wise ``log_softmax``.
    """
    log_q = score.float()
    if n_iters <= 0:
        return F.log_softmax(log_q, dim=-1)

    batch, bucket_count, probe_count = log_q.shape
    src_idx = source_lanes.reshape(1, -1).expand(batch, -1)
    src_idx_p = src_idx.unsqueeze(-1).expand(batch, -1, probe_count)

    m_l = w_f.new_zeros(batch, bucket_count).scatter_add(1, src_idx, w_f.flatten(1))
    log_slack_mass = (float(probe_count) - m_l).clamp_min(1e-4).log().unsqueeze(-1)
    log_s = log_q.new_zeros(batch, bucket_count, probe_count)
    step_fn = _compiled_sinkhorn_step if (compile_step and score.is_cuda) else _sinkhorn_step

    for _ in range(n_iters):
        log_q, log_s = step_fn(log_q, log_s, log_slack_mass, w_f, source_lanes, src_idx_p)

    return log_q - torch.logsumexp(log_q, dim=-1, keepdim=True)


class CoordGraph(nn.Module):
    """Canonical ``N x N`` unsigned & signed coordinate affinity graph + embeddings.

    Shared across all lossy tiers when ``ResolverConfig.share_graph`` is enabled;
    each tier indexes into it via its own ``lane_table`` permutation.
    """

    def __init__(self, value_count: int, hidden_dim: int) -> None:
        super().__init__()
        scale = 1.0 / math.sqrt(value_count)
        self.adj_u = nn.Parameter(torch.randn(value_count, value_count) * scale)
        self.adj_s = nn.Parameter(torch.randn(value_count, value_count) * scale)
        self.coord_emb = nn.Embedding(value_count, hidden_dim)
        nn.init.normal_(self.coord_emb.weight, std=hidden_dim**-0.5)


class Resolver(nn.Module):
    """Sudoku-Hybrid probe resolver (``mp_before`` MP → ``layer_count`` TF → ``mp_after`` MP)."""

    diag_mask: torch.Tensor
    source_lanes: torch.Tensor
    flat_perm: torch.Tensor
    window_buckets: torch.Tensor
    ema_u: torch.Tensor
    ema_initialized: torch.Tensor

    def __init__(
        self,
        geometry: PairGeometry,
        config: ResolverConfig,
        *,
        shared_graph: CoordGraph | None = None,
        compile_sinkhorn: bool = False,
    ) -> None:
        super().__init__()
        if geometry.is_lossless:
            raise ValueError("Resolver is only defined for lossy pairs (not lossless)")
        self.value_count = geometry.value_count
        self.bucket_count = geometry.bucket_count
        self.probe_count = geometry.probe_count
        self.k_max = geometry.k_max
        self.hidden_dim = config.hidden_dim
        self.layer_count = config.layer_count
        self.mp_before = config.mp_before
        self.mp_after = config.mp_after
        self.n_mp = config.mp_before + config.mp_after
        self.sinkhorn_iters = config.sinkhorn_iters
        self.sinkhorn_mid_iters = config.sinkhorn_mid_iters
        self.compile_sinkhorn = compile_sinkhorn

        self.shared_graph = (
            shared_graph if shared_graph is not None else CoordGraph(geometry.value_count, config.hidden_dim)
        )

        n, c, p, k_max = geometry.value_count, geometry.bucket_count, geometry.probe_count, geometry.k_max
        same_lane_mask = torch.kron(torch.eye(c, dtype=torch.bool), torch.ones(p, p, dtype=torch.bool))
        self.register_buffer("diag_mask", same_lane_mask, persistent=False)
        self.register_buffer("source_lanes", geometry.source_lanes().cpu(), persistent=False)
        self.register_buffer("flat_perm", geometry.lane_table.reshape(-1).cpu(), persistent=False)
        # Forward Robin Hood eviction window per lane l: buckets (l + d) mod C for d = 0..k_max-1.
        win = (torch.arange(c)[:, None] + torch.arange(k_max)[None, :]) % c
        self.register_buffer("window_buckets", win, persistent=False)

        # 5 zero-mean centered channels: [q, q*rank, quiet_evid, q*sign, q*sign*rank].
        self.register_buffer("ema_u", torch.zeros(self.n_mp, n, 5))
        self.register_buffer("ema_initialized", torch.zeros(self.n_mp, dtype=torch.bool))

        # Per-round MLP sees: 5 msgs + rank + sign + sat + rho_drop + log_q = 10 inputs.
        self.step_mlps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(10, config.mp_hidden_dim),
                nn.GELU(),
                nn.Linear(config.mp_hidden_dim, 1),
            )
            for _ in range(self.n_mp)
        )
        self.step_temp = nn.Parameter(torch.zeros(self.n_mp))

        # Stage 2: self-masked global Transformer over belief-weighted canonical coord embeddings.
        if self.layer_count > 0:
            self.tf_feat = nn.Linear(6, config.hidden_dim)
            self.tf_blocks = nn.ModuleList(
                SelfMaskedTransformerBlock(
                    config.hidden_dim,
                    config.head_count,
                    token_count=c,
                    mlp_multiplier=config.mlp_multiplier,
                )
                for _ in range(self.layer_count)
            )
            self.tf_out_norm = nn.LayerNorm(config.hidden_dim)
            self.tf_q_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
            self.tf_cand_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
            # Zero-init residual scale so Stage 2 starts as clean identity on top of Stage 1.
            self.tf_scale = nn.Parameter(torch.zeros(1))
            self.tf_temp = nn.Parameter(torch.zeros(1))

    def _scatter_gather_mix(
        self,
        r_idx: int,
        q: torch.Tensor,
        w_f: torch.Tensor,
        lanes: torch.Tensor,
        ranks: torch.Tensor,
        signs: torch.Tensor,
        rho_drop: torch.Tensor,
        adj_u: torch.Tensor,
        adj_s: torch.Tensor,
    ) -> torch.Tensor:
        bs, c, p = q.shape
        n = self.value_count
        r_b = ranks.unsqueeze(-1)
        s_b = signs.unsqueeze(-1)
        ch = torch.stack((q, q * r_b, q * s_b, q * (s_b * r_b)), dim=-1)  # (B, C, P, 4)

        if w_f.requires_grad:
            qw = w_f.unsqueeze(-1).unsqueeze(-1) * ch.unsqueeze(2)
            idx = self.source_lanes.reshape(1, -1, 1, 1).expand(bs, -1, p, 4)
            u4 = ch.new_zeros(bs, c, p, 4).scatter_add(1, idx, qw.reshape(bs, c * self.k_max, p, 4))
        else:
            idx = lanes[:, :, None, None].expand(bs, c, p, 4)
            u4 = ch.new_zeros(bs, c, p, 4).scatter_add(1, idx, ch)

        # 5th channel: exact Robin Hood eviction-window quiet evidence = (1 - u_active) * (1 - rho_drop[lane]).
        u_active = u4[..., 0].clamp(0.0, 1.0)
        quiet_evid = (1.0 - u_active) * (1.0 - rho_drop).unsqueeze(-1)
        u5 = torch.cat((u4[..., :2], quiet_evid.unsqueeze(-1), u4[..., 2:]), dim=-1)  # (B, C, P, 5)
        u_flat = u5.reshape(bs, n, 5)

        if self.training:
            b_mean = u_flat.mean(dim=0)
            if not w_f.requires_grad:
                with torch.no_grad():
                    alpha = torch.where(
                        self.ema_initialized[r_idx],
                        b_mean.new_tensor(EMA_MOMENTUM),
                        b_mean.new_tensor(1.0),
                    )
                    self.ema_u[r_idx].copy_(torch.lerp(self.ema_u[r_idx], b_mean.detach(), alpha))
                    self.ema_initialized[r_idx] = True
            u_flat = u_flat - b_mean.unsqueeze(0)
        else:
            u_flat = u_flat - self.ema_u[r_idx].unsqueeze(0)

        u_in = u_flat.to(adj_u.dtype)
        msg_u = torch.matmul(u_in[..., :3].transpose(1, 2), adj_u).transpose(1, 2)
        msg_s = torch.matmul(u_in[..., 3:].transpose(1, 2), adj_s).transpose(1, 2)
        msg = torch.cat((msg_u, msg_s), dim=-1).float().view(bs, c, p, 5)

        if w_f.requires_grad:
            gathered = msg[:, self.source_lanes]
            out = (w_f[:, :, :, None, None] * gathered).sum(dim=2)
        else:
            out = msg.gather(1, lanes[:, :, None, None].expand(bs, c, p, 5))
        out_signed = out[..., 3:] * signs[:, :, None, None]
        return torch.cat((out[..., :3], out_signed), dim=-1)

    def forward(
        self,
        amplitudes: Float[torch.Tensor, "batch c"],
        dib_weights: Float[torch.Tensor, "batch c k"],
    ) -> Float[torch.Tensor, "batch c p"]:
        ranks, signs = rank_sign_features(amplitudes)
        w_f = dib_weights.float()
        bs, c = amplitudes.shape
        p = self.probe_count
        d = self.hidden_dim
        dibs = w_f.argmax(dim=-1)
        lanes = self.source_lanes[torch.arange(c, device=amplitudes.device).view(1, c), dibs]

        # Normalized lane saturation in [0, 1]: (occ - 1) / (P - 1).
        occ = lane_occupancy(w_f.detach(), self.source_lanes)
        sat = ((occ - 1.0) / max(p - 1, 1)).clamp(0.0, 1.0)
        # Exact Robin Hood eviction-window rank upper bound per lane l in [0, 1].
        rho_drop = ranks[:, self.window_buckets].min(dim=-1).values
        rho_b = rho_drop.gather(1, lanes)

        sat_feat = sat[:, :, None, None].expand(bs, c, p, 1)
        rho_feat = rho_b[:, :, None, None].expand(bs, c, p, 1)
        r_feat = ranks[:, :, None, None].expand(bs, c, p, 1)
        s_feat = signs[:, :, None, None].expand(bs, c, p, 1)

        adj_u: torch.Tensor | None = None
        adj_s: torch.Tensor | None = None
        if self.n_mp > 0:
            raw_u = self.shared_graph.adj_u.index_select(0, self.flat_perm).index_select(1, self.flat_perm)
            raw_s = self.shared_graph.adj_s.index_select(0, self.flat_perm).index_select(1, self.flat_perm)
            adj_u = raw_u.masked_fill(self.diag_mask, 0.0)
            adj_s = raw_s.masked_fill(self.diag_mask, 0.0)
            m_dtype = raw_u.dtype
        else:
            m_dtype = self.shared_graph.coord_emb.weight.dtype

        log_q = torch.full((bs, c, p), -math.log(p), device=amplitudes.device, dtype=torch.float32)
        q = log_q.exp()
        score = torch.zeros_like(log_q)

        # Stage 1: mp_before rounds of CoordMP + Sinkhorn.
        for r_idx in range(self.mp_before):
            assert adj_u is not None and adj_s is not None
            msgs = self._scatter_gather_mix(r_idx, q, w_f, lanes, ranks, signs, rho_drop, adj_u, adj_s)
            inp = torch.cat((msgs, r_feat, s_feat, sat_feat, rho_feat, log_q.unsqueeze(-1).clamp(-6.0, 0.0)), dim=-1)
            delta = self.step_mlps[r_idx](inp.to(m_dtype)).squeeze(-1).float()
            score = score + delta
            temp = self.step_temp[r_idx].clamp(-1.5, 2.5).exp()
            is_final = self.layer_count == 0 and self.mp_after == 0 and r_idx == self.mp_before - 1
            n_it = self.sinkhorn_iters if is_final else self.sinkhorn_mid_iters
            log_q = sinkhorn_slack_zero(
                score * temp, w_f, self.source_lanes, n_iters=n_it, compile_step=self.compile_sinkhorn
            )
            q = log_q.exp()

        # Stage 2: self-masked global Transformer over belief-weighted canonical coord embeddings.
        if self.layer_count > 0:
            lane_e = self.shared_graph.coord_emb.weight.index_select(0, self.flat_perm).view(c, p, d).to(m_dtype)
            if w_f.requires_grad:
                cand_e = torch.einsum("bck,ckpd->bcpd", w_f.to(m_dtype), lane_e[self.source_lanes])
            else:
                cand_e = lane_e[lanes]
            ent = -(q * log_q.clamp_min(-10.0)).sum(dim=-1) / max(math.log(p), 1e-6)
            b_feats = torch.stack((ranks, signs, ranks * signs, sat, rho_b, ent), dim=-1).to(m_dtype)
            h = (q.to(m_dtype).unsqueeze(-1) * cand_e).sum(dim=2) + self.tf_feat(b_feats)
            for blk in self.tf_blocks:
                h = blk(h)
            hq = self.tf_q_proj(self.tf_out_norm(h))
            hk = self.tf_cand_proj(cand_e)
            delta_tf = (torch.einsum("bcd,bcpd->bcp", hq, hk).float() * (d**-0.5)) * self.tf_scale.float()
            score = score + delta_tf
            tf_n_it = self.sinkhorn_iters if self.mp_after == 0 else self.sinkhorn_mid_iters
            log_q = sinkhorn_slack_zero(
                score * self.tf_temp.clamp(-1.5, 2.5).exp(),
                w_f,
                self.source_lanes,
                n_iters=tf_n_it,
                compile_step=self.compile_sinkhorn,
            )
            q = log_q.exp()

        # Stage 3: mp_after final rounds of CoordMP + Sinkhorn.
        for r_idx in range(self.mp_before, self.n_mp):
            assert adj_u is not None and adj_s is not None
            msgs = self._scatter_gather_mix(r_idx, q, w_f, lanes, ranks, signs, rho_drop, adj_u, adj_s)
            inp = torch.cat((msgs, r_feat, s_feat, sat_feat, rho_feat, log_q.unsqueeze(-1).clamp(-6.0, 0.0)), dim=-1)
            delta = self.step_mlps[r_idx](inp.to(m_dtype)).squeeze(-1).float()
            score = score + delta
            temp = self.step_temp[r_idx].clamp(-1.5, 2.5).exp()
            n_it = self.sinkhorn_iters if r_idx == self.n_mp - 1 else self.sinkhorn_mid_iters
            log_q = sinkhorn_slack_zero(
                score * temp, w_f, self.source_lanes, n_iters=n_it, compile_step=self.compile_sinkhorn
            )
            q = log_q.exp()

        return log_q
