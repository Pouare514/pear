"""
2D Rotary Position Embeddings (2D-RoPE) & 2D Topology-Engram (DeepSeek Engram adapted to 2D).

- `RotaryEmbedding2D`: applies orthogonal 2D rotations on (row, col) subspaces
  for grid tokens while leaving prefix tokens (puzzle/direction) unrotated.
- `TopologyEngram2D`: O(1) color-permutation-invariant lookup over 3x3 local
  equality patterns so low-level corners, edges, and shapes are visible at layer 0.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pear.grid_codec import MAX_GRID_SIZE, PAD_TOKEN


class RotaryEmbedding2D(nn.Module):
    """
    2D Rotary Position Embedding for flattened H x W grids.
    Splits `head_dim` into two halves: first half encodes row, second half encodes col.
    """

    def __init__(
        self,
        head_dim: int,
        max_grid_size: int = MAX_GRID_SIZE,
        theta: float = 100.0,
        hybrid_nope: bool = True,
    ):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim must be divisible by 4 for 2D-RoPE, got {head_dim}")

        self.head_dim = head_dim
        self.max_grid_size = max_grid_size
        self.theta = theta
        self.hybrid_nope = hybrid_nope

        d_axis = head_dim // 2  # half for row, half for col
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_axis, 2, dtype=torch.float32) / d_axis))

        coords = torch.arange(max_grid_size, dtype=torch.float32)
        rows = coords.unsqueeze(1).expand(max_grid_size, max_grid_size).reshape(-1)
        cols = coords.unsqueeze(0).expand(max_grid_size, max_grid_size).reshape(-1)

        angles_r = rows.unsqueeze(1) * inv_freq.unsqueeze(0)  # [N, head_dim // 4]
        angles_c = cols.unsqueeze(1) * inv_freq.unsqueeze(0)  # [N, head_dim // 4]
        angles = torch.cat([angles_r, angles_c], dim=-1)      # [N, head_dim // 2]
        angles_2d = angles.view(max_grid_size, max_grid_size, -1)

        self.register_buffer("cos_cached", angles_2d.cos(), persistent=False)
        self.register_buffer("sin_cached", angles_2d.sin(), persistent=False)

    def _rotate_grid(self, x: torch.Tensor, grid_hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """
        Apply interleaved pair rotation to `x` of shape [B, H, N_grid, head_dim].
        Interleaving keeps row and col subspaces strictly decoupled, and `grid_hw`
        slices exact `(r, c)` coordinates for dynamic canvases `(h, w) <= max_grid_size`.
        """
        n_grid = x.shape[-2]
        if grid_hw is not None:
            gh, gw = grid_hw
            cos = self.cos_cached[:gh, :gw].reshape(gh * gw, -1)
            sin = self.sin_cached[:gh, :gw].reshape(gh * gw, -1)
        else:
            side = int(math.isqrt(n_grid))
            if side * side == n_grid and side <= self.max_grid_size:
                cos = self.cos_cached[:side, :side].reshape(n_grid, -1)
                sin = self.sin_cached[:side, :side].reshape(n_grid, -1)
            else:
                cos = self.cos_cached.reshape(-1, self.cos_cached.shape[-1])[:n_grid]
                sin = self.sin_cached.reshape(-1, self.sin_cached.shape[-1])[:n_grid]

        cos = cos.to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
        sin = sin.to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)

        x_pairs = x.view(*x.shape[:-1], self.head_dim // 2, 2)
        x_even = x_pairs[..., 0]
        x_odd = x_pairs[..., 1]

        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return torch.stack([out_even, out_odd], dim=-1).flatten(-2)

    def _apply_all_heads(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        n_prefix: int = 0,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if n_prefix == 0:
            return self._rotate_grid(q, grid_hw=grid_hw), self._rotate_grid(k, grid_hw=grid_hw)

        q_pre, q_grid = q[:, :, :n_prefix, :], q[:, :, n_prefix:, :]
        k_pre, k_grid = k[:, :, :n_prefix, :], k[:, :, n_prefix:, :]

        q_rot = torch.cat([q_pre, self._rotate_grid(q_grid, grid_hw=grid_hw)], dim=2)
        k_rot = torch.cat([k_pre, self._rotate_grid(k_grid, grid_hw=grid_hw)], dim=2)
        return q_rot, k_rot

    def apply(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        n_prefix: int = 0,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply 2D-RoPE to `q` and `k` of shape [B, n_heads, n_prefix + H*W, head_dim].
        Prefix tokens are left unrotated. When `hybrid_nope=True`, only the first
        half of heads receive 2D-RoPE while the second half remain unrotated (NoPE)
        for content/coordinate-addressed reflections, rotations, and transpositions.
        """
        if self.hybrid_nope and q.shape[1] >= 2:
            n_rope = q.shape[1] // 2
            q_rot, k_rot = self._apply_all_heads(q[:, :n_rope], k[:, :n_rope], n_prefix=n_prefix, grid_hw=grid_hw)
            return torch.cat([q_rot, q[:, n_rope:]], dim=1), torch.cat([k_rot, k[:, n_rope:]], dim=1)
        return self._apply_all_heads(q, k, n_prefix=n_prefix, grid_hw=grid_hw)


class TopologyEngram2D(nn.Module):
    """
    O(1) color-permutation-invariant 2D topological pattern lookup.

    For each cell (r, c), encodes:
    - `topo_id` (0..255): 8-bit mask of whether each of the 8 neighbors matches the center value.
    - `struct_id` (0..15): 4-bit mask of {is_bg, is_pad, has_diff_fg_cardinal, is_isolated_cardinal}.

    Both codes are strictly invariant under any permutation of foreground colors 1..9.
    """

    _NEIGHBORS_8 = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )
    _CARDINALS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, d_model: int, pad_token: int = PAD_TOKEN):
        super().__init__()
        self.d_model = d_model
        self.pad_token = pad_token

        self.topo_emb = nn.Embedding(256, d_model)
        self.struct_emb = nn.Embedding(16, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.1))

        nn.init.normal_(self.topo_emb.weight, std=0.02)
        nn.init.normal_(self.struct_emb.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.02)

    @torch.no_grad()
    def compute_codes(self, grid_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            grid_tokens: [B, H, W] integer grid with values in 0..pad_token.
        Returns:
            topo_id: [B, H, W] in 0..255
            struct_id: [B, H, W] in 0..15
        """
        _, h, w = grid_tokens.shape
        padded = F.pad(grid_tokens, (1, 1, 1, 1), value=self.pad_token)

        topo_id = torch.zeros_like(grid_tokens, dtype=torch.long)
        for bit, (dr, dc) in enumerate(self._NEIGHBORS_8):
            nbr = padded[:, 1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
            topo_id = topo_id | ((nbr == grid_tokens).to(torch.long) << bit)

        is_bg = (grid_tokens == 0).to(torch.long)
        is_pad = (grid_tokens == self.pad_token).to(torch.long)

        has_diff_fg = torch.zeros_like(grid_tokens, dtype=torch.bool)
        has_same_cardinal = torch.zeros_like(grid_tokens, dtype=torch.bool)
        for dr, dc in self._CARDINALS_4:
            nbr = padded[:, 1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
            has_diff_fg |= (nbr != grid_tokens) & (nbr != 0) & (nbr != self.pad_token)
            has_same_cardinal |= (nbr == grid_tokens)

        is_isolated = (~has_same_cardinal).to(torch.long)
        struct_id = is_bg | (is_pad << 1) | (has_diff_fg.to(torch.long) << 2) | (is_isolated << 3)
        return topo_id, struct_id

    def forward(self, grid_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            grid_tokens: [B, H, W]
        Returns:
            engram_features: [B, H*W, d_model]
        """
        topo_id, struct_id = self.compute_codes(grid_tokens)
        feats = self.topo_emb(topo_id) + self.struct_emb(struct_id)
        feats = self.proj(feats) * self.gate
        return feats.flatten(1, 2)
