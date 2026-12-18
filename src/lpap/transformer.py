"""Pre-norm self-masked Transformer block for cross-bucket Sudoku inference."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SelfMaskedTransformerBlock(nn.Module):
    """Pre-norm multi-head self-attention with diagonal self-masking (``k != b``) + GELU FFN."""

    attn_mask: torch.Tensor

    def __init__(
        self,
        hidden_dim: int,
        head_count: int,
        *,
        token_count: int,
        mlp_multiplier: int = 2,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or head_count <= 0 or hidden_dim % head_count != 0:
            raise ValueError(f"head_count={head_count} must positively divide hidden_dim={hidden_dim}")
        if token_count <= 1:
            raise ValueError(f"token_count must be > 1 for self-masked attention, got {token_count}")
        if mlp_multiplier <= 0:
            raise ValueError(f"mlp_multiplier must be positive, got {mlp_multiplier}")
        self.head_count = head_count
        self.head_dim = hidden_dim // head_count
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_multiplier * hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_multiplier * hidden_dim, hidden_dim),
        )
        mask = ~torch.eye(token_count, dtype=torch.bool)
        self.register_buffer("attn_mask", mask.view(1, 1, token_count, token_count), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, count, hidden = tokens.shape
        query, key, value = (
            part.view(batch, count, self.head_count, self.head_dim).transpose(1, 2)
            for part in self.qkv(self.norm1(tokens)).chunk(3, dim=-1)
        )
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=self.attn_mask)
        attended = attended.transpose(1, 2).reshape(batch, count, hidden)
        tokens = tokens + self.proj(attended)
        return tokens + self.ffn(self.norm2(tokens))
