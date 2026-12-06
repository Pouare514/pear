"""
Pilier 3 — Delta-Titans Task Memory (Qwen 3.5 Gated DeltaNet + DeepMind Titans + HMS).

Infers a compact task-rule representation dynamically from demonstration pairs
`(demo_inputs, demo_outputs)` via a Gated Delta Rule associative memory, plus a
persistent Hippocampal Task Bank for analogical warm-starting across tasks.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pear.grid_codec import MAX_GRID_SIZE, PAD_TOKEN, VOCAB_SIZE
from pear.mhc_core import RMSNorm


class _ConvBlock2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class _CrossPairBlock(nn.Module):
    """Pre-RMSNorm Self-Attention + SwiGLU block for joint in<->out 2D grid reasoning."""

    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = RMSNorm(dim)
        self.w_gate_up = nn.Linear(dim, dim * 4, bias=False)
        self.w_down = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        u = self.norm1(x)
        qkv = self.qkv(u).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(bsz, seq_len, dim))

        gate, up = self.w_gate_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x


class PairEncoder2D(nn.Module):
    """
    Encodes each demonstration pair `(input_grid, output_grid)` into a fixed
    `d_model` vector using 2D CoordConv (canvas + grid-relative coords) and
    masked global, changed-cell, and grid-relative 2x2 quadrant pooling.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int = VOCAB_SIZE,
        pad_token: int = PAD_TOKEN,
        max_grid_size: int = MAX_GRID_SIZE,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.pad_token = pad_token
        self.max_grid_size = max_grid_size
        d_conv = max(32, d_model // 2)

        self.own_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.own_emb.weight, std=0.02)
        self.emb_norm = RMSNorm(d_model)

        # 3 * d_model + 6 spatial/diff channels: r_ctr, c_ctr, r_canvas, c_canvas, occ_diff, cell_changed
        self.in_proj = nn.Conv2d(d_model * 3 + 6, d_conv, kernel_size=1, bias=False)
        self.conv1 = _ConvBlock2D(d_conv)
        self.conv2 = _ConvBlock2D(d_conv)
        # Token-transition co-occurrence histogram encoder [V*V -> d_conv]
        self.trans_proj = nn.Linear(vocab_size * vocab_size, d_conv, bias=False)
        self.trans_norm = RMSNorm(d_conv)

        # Global non-local in <-> out Cross-Grid 2D Attention (8x8 active-bbox resampling)
        self.cross_grid_size = 8
        n_cross_heads = 4 if (d_conv % 4 == 0) else 2
        self.cross_in_proj = nn.Linear(d_model, d_conv, bias=False)
        self.cross_pos_emb = nn.Parameter(torch.randn(1, self.cross_grid_size * self.cross_grid_size, d_conv) * 0.02)
        self.cross_role_emb = nn.Parameter(torch.randn(2, 1, d_conv) * 0.02)
        self.cross_blocks = nn.ModuleList([_CrossPairBlock(d_conv, n_heads=n_cross_heads) for _ in range(2)])
        self.cross_norm = RMSNorm(d_conv)

        # Per-color spatial moments + shape stats [158 -> d_conv]
        self.moment_proj = nn.Linear(158, d_conv, bias=False)
        self.moment_norm = RMSNorm(d_conv)

        # Dual 4x4 -> 4x4 spatial transport operator [512 -> d_conv]
        self.transport_proj = nn.Linear(512, d_conv, bias=False)
        self.transport_norm = RMSNorm(d_conv)

        # 7 local conv pools + transition + moments + transport + 3 cross-grid pools = 13 * d_conv
        self.out_proj = nn.Linear(d_conv * 13, d_model, bias=False)
        self.norm = RMSNorm(d_model)

        r_idx = torch.arange(max_grid_size, dtype=torch.float32).view(1, 1, max_grid_size, 1)
        c_idx = torch.arange(max_grid_size, dtype=torch.float32).view(1, 1, 1, max_grid_size)
        self.register_buffer("r_idx_cached", r_idx, persistent=False)
        self.register_buffer("c_idx_cached", c_idx, persistent=False)

    def _compute_spatial_channels(
        self,
        in_flat: torch.Tensor,
        out_flat: torch.Tensor,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute grid-relative coordinates `[BK, 6, H, W]` and relative `[0, 1]`
        row/col maps so even small grids (e.g. 5x5) span [-1, 1] and split cleanly
        into 2x2 quadrants.
        """
        bk, h, w = in_flat.shape
        device = in_flat.device
        active = (in_flat != self.pad_token) | (out_flat != self.pad_token)  # [BK, H, W]

        if h == self.max_grid_size and w == self.max_grid_size:
            r_idx = self.r_idx_cached.to(device=device)
            c_idx = self.c_idx_cached.to(device=device)
        else:
            r_idx = torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h, 1)
            c_idx = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, 1, w)

        # Active bounding height/width per sample (index of last active row/col)
        active_r = active.any(dim=2).float()  # [BK, H]
        active_c = active.any(dim=1).float()  # [BK, W]
        max_r = (active_r * r_idx.view(1, h)).amax(dim=1).clamp_min(1.0).view(bk, 1, 1, 1)
        max_c = (active_c * c_idx.view(1, w)).amax(dim=1).clamp_min(1.0).view(bk, 1, 1, 1)

        r_rel = r_idx / max_r  # [BK, 1, H, 1] in [0, 1] inside active bbox
        c_rel = c_idx / max_c  # [BK, 1, 1, W] in [0, 1] inside active bbox
        r_ctr = (2.0 * r_rel - 1.0).expand(bk, 1, h, w)
        c_ctr = (2.0 * c_rel - 1.0).expand(bk, 1, h, w)

        r_canvas = (r_idx / max(h - 1, 1)).expand(bk, 1, h, w)
        c_canvas = (c_idx / max(w - 1, 1)).expand(bk, 1, h, w)
        in_occ = (in_flat != self.pad_token).float().unsqueeze(1)
        out_occ = (out_flat != self.pad_token).float().unsqueeze(1)
        occ_diff = out_occ - in_occ
        cell_changed = (in_flat != out_flat).float().unsqueeze(1)

        spatial = torch.cat(
            [
                r_ctr * 0.25,
                c_ctr * 0.25,
                r_canvas.expand(bk, 1, h, w) * 0.15,
                c_canvas.expand(bk, 1, h, w) * 0.15,
                occ_diff * 0.2,
                cell_changed * 0.2,
            ],
            dim=1,
        ).to(dtype=dtype)
        return spatial, active, r_rel.expand(bk, 1, h, w), c_rel.expand(bk, 1, h, w)

    def _compute_transition_features(
        self,
        in_flat: torch.Tensor,
        out_flat: torch.Tensor,
        active: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute row-normalized (in_token, out_token) co-occurrence features over active cells."""
        bk = in_flat.shape[0]
        v = self.vocab_size
        pair_idx = in_flat.clamp(0, v - 1) * v + out_flat.clamp(0, v - 1)  # [BK, H, W]
        hist = torch.zeros((bk, v * v), device=in_flat.device, dtype=torch.float32)
        hist.scatter_add_(1, pair_idx.flatten(1), active.flatten(1).float())
        hist_2d = hist.view(bk, v, v)
        row_sum = hist_2d.sum(dim=-1, keepdim=True).clamp_min(1.0)
        hist_norm = (hist_2d / row_sum).flatten(1).to(dtype=dtype)
        return self.trans_norm(F.silu(self.trans_proj(hist_norm)))

    def _make_active_sampling_grid(self, occ_mask: torch.Tensor, grid_size: int) -> torch.Tensor:
        """Build a normalized [-1, 1] grid_sample grid covering each sample's active bbox."""
        bk, h, w = occ_mask.shape
        device = occ_mask.device
        r_idx = torch.arange(h, device=device, dtype=torch.float32)
        c_idx = torch.arange(w, device=device, dtype=torch.float32)

        active_r = occ_mask.any(dim=2).float()
        active_c = occ_mask.any(dim=1).float()
        has_r = active_r.any(dim=1)
        has_c = active_c.any(dim=1)
        max_r = torch.where(
            has_r,
            (active_r * r_idx.view(1, h)).amax(dim=1).clamp_min(1.0),
            torch.zeros(bk, device=device, dtype=torch.float32),
        ).view(bk, 1, 1)
        max_c = torch.where(
            has_c,
            (active_c * c_idx.view(1, w)).amax(dim=1).clamp_min(1.0),
            torch.zeros(bk, device=device, dtype=torch.float32),
        ).view(bk, 1, 1)

        steps = torch.linspace(0.0, 1.0, grid_size, device=device, dtype=torch.float32)
        u = steps.view(1, grid_size, 1).expand(bk, grid_size, grid_size)
        v = steps.view(1, 1, grid_size).expand(bk, grid_size, grid_size)

        grid_y = 2.0 * (u * max_r) / max(h - 1, 1) - 1.0
        grid_x = 2.0 * (v * max_c) / max(w - 1, 1) - 1.0
        return torch.stack([grid_x, grid_y], dim=-1)  # [BK, G, G, 2]

    def _resample_active_bbox(
        self,
        feat_2d: torch.Tensor,
        occ_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Bilinearly resample each grid's active bounding box onto an 8x8 spatial sequence."""
        grid = self._make_active_sampling_grid(occ_mask, self.cross_grid_size)
        sampled = F.grid_sample(
            feat_2d.float(),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).to(feat_2d.dtype)  # [BK, C, 8, 8]
        return sampled.flatten(2).transpose(1, 2)  # [BK, 64, C]

    def _grid_color_moments(self, grid_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-color (0..9) spatial moments [BK, 50] and active bbox height/width."""
        bk, h, w = grid_flat.shape
        device = grid_flat.device
        occ = grid_flat != self.pad_token
        r_idx = torch.arange(h, device=device, dtype=torch.float32)
        c_idx = torch.arange(w, device=device, dtype=torch.float32)

        has_any = occ.any(dim=1).any(dim=1)
        active_r = occ.any(dim=2).float()
        active_c = occ.any(dim=1).float()
        raw_max_r = (active_r * r_idx.view(1, h)).amax(dim=1)
        raw_max_c = (active_c * c_idx.view(1, w)).amax(dim=1)
        h_bbox = torch.where(has_any, raw_max_r + 1.0, torch.ones(bk, device=device, dtype=torch.float32)).unsqueeze(1)
        w_bbox = torch.where(has_any, raw_max_c + 1.0, torch.ones(bk, device=device, dtype=torch.float32)).unsqueeze(1)

        denom_r = raw_max_r.clamp_min(1.0).view(bk, 1, 1)
        denom_c = raw_max_c.clamp_min(1.0).view(bk, 1, 1)
        r_norm = (2.0 * (r_idx.view(1, h, 1) / denom_r) - 1.0).unsqueeze(1)  # [BK, 1, H, 1]
        c_norm = (2.0 * (c_idx.view(1, 1, w) / denom_c) - 1.0).unsqueeze(1)  # [BK, 1, 1, W]

        colors = torch.arange(10, device=device, dtype=grid_flat.dtype).view(1, 10, 1, 1)
        mask = ((grid_flat.unsqueeze(1) == colors) & occ.unsqueeze(1)).float()  # [BK, 10, H, W]
        total_occ = occ.float().sum(dim=(1, 2)).clamp_min(1.0).unsqueeze(1)  # [BK, 1]
        cnt = mask.sum(dim=(2, 3))  # [BK, 10]
        frac = cnt / total_occ
        denom_cnt = cnt.clamp_min(1.0)
        has_col = (cnt > 0).float()

        mean_r = ((mask * r_norm).sum(dim=(2, 3)) / denom_cnt) * has_col
        mean_c = ((mask * c_norm).sum(dim=(2, 3)) / denom_cnt) * has_col
        var_r = ((mask * (r_norm - mean_r.unsqueeze(-1).unsqueeze(-1)).pow(2)).sum(dim=(2, 3)) / denom_cnt) * has_col
        var_c = ((mask * (c_norm - mean_c.unsqueeze(-1).unsqueeze(-1)).pow(2)).sum(dim=(2, 3)) / denom_cnt) * has_col
        std_r = (var_r + 1e-6).sqrt() * has_col
        std_c = (var_c + 1e-6).sqrt() * has_col

        mom = torch.stack([frac, mean_r, mean_c, std_r, std_c], dim=-1).flatten(1)  # [BK, 50]
        return mom, h_bbox, w_bbox

    def _compute_spatial_moments(
        self,
        in_flat: torch.Tensor,
        out_flat: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute per-color spatial moments (in, out, diff) + shape ratios [BK, d_conv]."""
        in_mom, h_in, w_in = self._grid_color_moments(in_flat)
        out_mom, h_out, w_out = self._grid_color_moments(out_flat)
        diff_mom = out_mom - in_mom
        shape_stats = torch.cat(
            [
                h_in / 30.0,
                w_in / 30.0,
                h_out / 30.0,
                w_out / 30.0,
                (h_out - h_in) / 30.0,
                (w_out - w_in) / 30.0,
                (h_out / h_in).clamp(max=5.0) / 5.0,
                (w_out / w_in).clamp(max=5.0) / 5.0,
            ],
            dim=-1,
        )
        feats = torch.cat([in_mom, out_mom, diff_mom, shape_stats], dim=-1).to(dtype=dtype)  # [BK, 158]
        return self.moment_norm(F.silu(self.moment_proj(feats)))

    def _pool_4x4_active(self, grid_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool color one-hot [BK, 16, 10] and bg/fg occupancy [BK, 16, 2] on a 4x4 active bbox."""
        occ = grid_flat != self.pad_token
        grid_12 = self._make_active_sampling_grid(occ, grid_size=12)

        oh = F.one_hot(grid_flat.clamp(0, 9), 10).permute(0, 3, 1, 2).float() * occ.unsqueeze(1).float()
        occ_ch = torch.stack(
            [
                ((grid_flat == 0) & occ).float(),
                ((grid_flat > 0) & occ).float(),
            ],
            dim=1,
        )
        ch12 = torch.cat([oh, occ_ch], dim=1)  # [BK, 12, H, W]
        sampled = F.grid_sample(
            ch12,
            grid_12,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # [BK, 12, 12, 12]
        pooled = F.avg_pool2d(sampled, kernel_size=3, stride=3)  # [BK, 12, 4, 4]
        tokens = pooled.flatten(2).transpose(1, 2)  # [BK, 16, 12]
        return tokens[..., :10], tokens[..., 10:]

    def _compute_spatial_transport(
        self,
        in_flat: torch.Tensor,
        out_flat: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute Dual 4x4->4x4 color-matched and foreground-occupancy spatial transport matrices."""
        in_col, in_occ = self._pool_4x4_active(in_flat)
        out_col, out_occ = self._pool_4x4_active(out_flat)

        ic = F.normalize(in_col - in_col.mean(dim=1, keepdim=True), dim=-1, eps=1e-6)
        oc = F.normalize(out_col - out_col.mean(dim=1, keepdim=True), dim=-1, eps=1e-6)
        m_col = torch.bmm(ic, oc.transpose(1, 2)).flatten(1)  # [BK, 256]

        io = F.normalize(in_occ - in_occ.mean(dim=1, keepdim=True), dim=-1, eps=1e-6)
        oo = F.normalize(out_occ - out_occ.mean(dim=1, keepdim=True), dim=-1, eps=1e-6)
        m_occ = torch.bmm(io, oo.transpose(1, 2)).flatten(1)  # [BK, 256]

        mat = torch.cat([m_col, m_occ], dim=-1).to(dtype=dtype)  # [BK, 512]
        return self.transport_norm(F.silu(self.transport_proj(mat)))

    def forward(
        self,
        demo_inputs: torch.Tensor,
        demo_outputs: torch.Tensor,
        token_emb: Optional[nn.Embedding] = None,
    ) -> torch.Tensor:
        """
        Args:
            demo_inputs: [B, K, H, W]
            demo_outputs: [B, K, H, W]
            token_emb: Optional shared embedding module.
        Returns:
            pair_feats: [B, K, d_model]
        """
        bsz, k, h, w = demo_inputs.shape
        emb = token_emb if token_emb is not None else self.own_emb

        in_flat = demo_inputs.reshape(bsz * k, h, w)
        out_flat = demo_outputs.reshape(bsz * k, h, w)

        in_e = self.emb_norm(emb(in_flat))
        out_e = self.emb_norm(emb(out_flat))
        grid_feats = torch.cat([in_e, out_e, out_e - in_e], dim=-1).permute(0, 3, 1, 2)  # [BK, 3D, H, W]

        spatial, active, r_rel, c_rel = self._compute_spatial_channels(in_flat, out_flat, grid_feats.dtype)
        x = torch.cat([grid_feats, spatial], dim=1)  # [BK, 3D+6, H, W]

        feat = self.in_proj(x)
        feat = self.conv1(feat)
        feat = self.conv2(feat)

        active_4d = active.unsqueeze(1)  # [BK, 1, H, W]
        active_f = active_4d.to(feat.dtype)

        denom = active_f.sum(dim=(2, 3)).clamp_min(1.0)
        mean_pool = (feat * active_f).sum(dim=(2, 3)) / denom

        has_any = active.any(dim=-1).any(dim=-1, keepdim=True)  # [BK, 1]
        masked_feat = feat.masked_fill(~active_4d, -1e4)
        max_pool = torch.where(has_any, masked_feat.amax(dim=(2, 3)), torch.zeros_like(mean_pool))

        # Changed-pixel pooling focuses directly on cells that moved or changed color
        diff_mask = ((in_flat != out_flat) & active).unsqueeze(1).to(feat.dtype)
        diff_pool = (feat * diff_mask).sum(dim=(2, 3)) / diff_mask.sum(dim=(2, 3)).clamp_min(1.0)

        # Grid-relative 2x2 quadrant pooling
        top_m = r_rel < 0.5
        bot_m = ~top_m
        left_m = c_rel < 0.5
        right_m = ~left_m
        quads = []
        for qm in (
            active_4d & top_m & left_m,
            active_4d & top_m & right_m,
            active_4d & bot_m & left_m,
            active_4d & bot_m & right_m,
        ):
            qf = qm.to(feat.dtype)
            quads.append((feat * qf).sum(dim=(2, 3)) / qf.sum(dim=(2, 3)).clamp_min(1.0))

        trans_feat = self._compute_transition_features(in_flat, out_flat, active, feat.dtype)
        moment_feat = self._compute_spatial_moments(in_flat, out_flat, feat.dtype)
        transport_feat = self._compute_spatial_transport(in_flat, out_flat, feat.dtype)

        # Global non-local in <-> out Cross-Grid 2D Attention over resampled 8x8 grids
        in_c = self.cross_in_proj(in_e).permute(0, 3, 1, 2)
        out_c = self.cross_in_proj(out_e).permute(0, 3, 1, 2)
        in_tok = self._resample_active_bbox(in_c, in_flat != self.pad_token) + self.cross_pos_emb + self.cross_role_emb[0]
        out_tok = self._resample_active_bbox(out_c, out_flat != self.pad_token) + self.cross_pos_emb + self.cross_role_emb[1]
        cross_seq = torch.cat([in_tok, out_tok], dim=1)  # [BK, 128, d_conv]
        for blk in self.cross_blocks:
            cross_seq = blk(cross_seq)
        cross_seq = self.cross_norm(cross_seq)
        n_cross = self.cross_grid_size * self.cross_grid_size
        in_ctx = cross_seq[:, :n_cross, :]
        out_ctx = cross_seq[:, n_cross:, :]
        in_ctx_mean = in_ctx.mean(dim=1)
        out_ctx_mean = out_ctx.mean(dim=1)
        ctx_diff_mean = (out_ctx - in_ctx).mean(dim=1)

        pooled = torch.cat(
            [
                mean_pool,
                max_pool,
                diff_pool,
                *quads,
                trans_feat,
                moment_feat,
                transport_feat,
                in_ctx_mean,
                out_ctx_mean,
                ctx_diff_mean,
            ],
            dim=-1,
        )
        out = self.norm(self.out_proj(pooled))
        return out.view(bsz, k, self.d_model)


class DeltaTitansMemory(nn.Module):
    """
    Fast-weight associative rule memory updated sequentially across demonstration
    pairs via the Gated Delta Rule:
        S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
    """

    def __init__(
        self,
        d_model: int,
        n_puzzle_tokens: int = 8,
        d_k: int = 128,
        d_v: int = 128,
        vocab_size: int = VOCAB_SIZE,
        pad_token: int = PAD_TOKEN,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_puzzle_tokens = n_puzzle_tokens
        self.d_k = d_k
        self.d_v = d_v

        self.pair_encoder = PairEncoder2D(d_model=d_model, vocab_size=vocab_size, pad_token=pad_token)
        self.k_proj = nn.Linear(d_model, d_k, bias=False)
        self.v_proj = nn.Linear(d_model, d_v, bias=False)
        self.alpha_proj = nn.Linear(d_model, 1)
        self.beta_proj = nn.Linear(d_model, 1)

        # Initialize alpha bias > 0 for strong retention by default
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.zeros_(self.beta_proj.bias)

        self.read_queries = nn.Parameter(torch.randn(n_puzzle_tokens, d_k) * 0.02)
        self.read_proj = nn.Linear(d_v, d_model, bias=False)
        self.pair_rule_proj = nn.Linear(d_model, n_puzzle_tokens * d_model, bias=False)
        self.delta_gate = nn.Parameter(torch.tensor(0.25))
        self.read_norm = RMSNorm(d_model)
        self.rule_scale = nn.Parameter(torch.tensor(0.25))

    @property
    def signature_dim(self) -> int:
        return self.n_puzzle_tokens * self.d_v

    def forward(
        self,
        demo_inputs: torch.Tensor,
        demo_outputs: torch.Tensor,
        demo_mask: Optional[torch.Tensor] = None,
        token_emb: Optional[nn.Embedding] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            demo_inputs: [B, K, H, W]
            demo_outputs: [B, K, H, W]
            demo_mask: Optional [B, K] boolean/float mask (1 = valid pair, 0 = pad)
            token_emb: Optional shared token embedding
        Returns:
            rule_tokens: [B, n_puzzle_tokens, d_model]
            task_sig: [B, n_puzzle_tokens * d_v] normalized signature
            mean_surprise: scalar tensor tracking average Delta surprise
        """
        pair_feats = self.pair_encoder(demo_inputs, demo_outputs, token_emb=token_emb)
        bsz, k_pairs, _ = pair_feats.shape
        device = pair_feats.device

        keys = F.normalize(self.k_proj(pair_feats).float(), dim=-1)  # [B, K, d_k]
        vals = self.v_proj(pair_feats).float()  # [B, K, d_v]
        alphas = torch.sigmoid(self.alpha_proj(pair_feats).float())  # [B, K, 1]
        betas = torch.sigmoid(self.beta_proj(pair_feats).float())  # [B, K, 1]

        s_mat = torch.zeros((bsz, self.d_v, self.d_k), device=device, dtype=torch.float32)
        surprise_acc = torch.zeros((), device=device, dtype=torch.float32)
        valid_steps = torch.zeros((), device=device, dtype=torch.float32)

        for t in range(k_pairs):
            k_t = keys[:, t, :]  # [B, d_k]
            v_t = vals[:, t, :]  # [B, d_v]
            v_hat = torch.einsum("bvk,bk->bv", s_mat, k_t)
            err = v_t - v_hat

            a_t = alphas[:, t, :].unsqueeze(-1)  # [B, 1, 1]
            b_t = betas[:, t, :].unsqueeze(-1)   # [B, 1, 1]
            s_cand = a_t * s_mat + b_t * torch.einsum("bv,bk->bvk", err, k_t)

            err_mse = err.pow(2).mean(dim=-1)  # [B]
            if demo_mask is not None:
                m_t = demo_mask[:, t].to(dtype=torch.float32)
                s_mat = torch.where(m_t.view(bsz, 1, 1) > 0.5, s_cand, s_mat)
                surprise_acc = surprise_acc + (err_mse * m_t).sum()
                valid_steps = valid_steps + m_t.sum()
            else:
                s_mat = s_cand
                surprise_acc = surprise_acc + err_mse.sum()
                valid_steps = valid_steps + float(bsz)

        mean_surprise = surprise_acc / valid_steps.clamp_min(1.0)

        queries = F.normalize(self.read_queries.float(), dim=-1)  # [P, d_k]
        read = torch.einsum("bvk,pk->bpv", s_mat, queries)        # [B, P, d_v]

        if demo_mask is not None:
            m_w = demo_mask.to(dtype=pair_feats.dtype).unsqueeze(-1)
            pair_mean = (pair_feats * m_w).sum(dim=1) / m_w.sum(dim=1).clamp_min(1.0)
        else:
            pair_mean = pair_feats.mean(dim=1)

        direct_tokens = self.pair_rule_proj(pair_mean).view(bsz, self.n_puzzle_tokens, self.d_model)
        delta_tokens = self.read_proj(read.to(pair_feats.dtype))
        rule_tokens = self.read_norm(
            direct_tokens + self.delta_gate.to(pair_feats.dtype) * delta_tokens
        ) * self.rule_scale.to(pair_feats.dtype)

        v_mean = self.v_proj(pair_mean).float()
        task_sig = F.normalize((v_mean.unsqueeze(1) + self.delta_gate.float() * read).flatten(1), dim=-1)
        return rule_tokens, task_sig, mean_surprise


class HippocampalTaskBank(nn.Module):
    """
    Persistent episodic task bank mapping normalized task signatures to learned
    rule embeddings for analogical warm-starting across tasks.
    """

    def __init__(
        self,
        sig_dim: int,
        n_puzzle_tokens: int,
        d_model: int,
        capacity: int = 2048,
    ):
        super().__init__()
        self.capacity = capacity
        self.register_buffer("signatures", torch.zeros(capacity, sig_dim, dtype=torch.float32))
        self.register_buffer(
            "rule_embeds",
            torch.zeros(capacity, n_puzzle_tokens, d_model, dtype=torch.float32),
        )
        self.register_buffer("valid_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("write_ptr", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def store(self, signatures: torch.Tensor, rule_embeds: torch.Tensor) -> None:
        if signatures.numel() == 0:
            return
        sigs = F.normalize(signatures.detach().float(), dim=-1).to(self.signatures.device)
        embeds = rule_embeds.detach().float().to(self.rule_embeds.device)
        n = sigs.shape[0]
        ptr = int(self.write_ptr.item())

        for i in range(n):
            idx = (ptr + i) % self.capacity
            self.signatures[idx] = sigs[i]
            self.rule_embeds[idx] = embeds[i]

        self.write_ptr.fill_((ptr + n) % self.capacity)
        new_valid = min(self.capacity, int(self.valid_count.item()) + n)
        self.valid_count.fill_(new_valid)

    @torch.no_grad()
    def retrieve(
        self,
        query_sig: torch.Tensor,
        top_k: int = 4,
        min_sim: float = 0.5,
    ) -> torch.Tensor:
        """
        Retrieve weighted analogical `rule_embeds` [B, P, d_model] for each `query_sig`.
        Returns zeros where the bank is empty or no similarity exceeds `min_sim`.
        """
        bsz = query_sig.shape[0]
        p_tok, d_model = self.rule_embeds.shape[1], self.rule_embeds.shape[2]
        n_valid = int(self.valid_count.item())
        if n_valid == 0:
            return torch.zeros((bsz, p_tok, d_model), device=query_sig.device, dtype=query_sig.dtype)

        q = F.normalize(query_sig.detach().float(), dim=-1)
        bank_sigs = self.signatures[:n_valid]
        sims = q @ bank_sigs.t()  # [B, N]

        k_eff = min(top_k, n_valid)
        top_vals, top_idx = sims.topk(k_eff, dim=-1)  # [B, k_eff]
        valid_mask = top_vals >= min_sim

        masked_logits = top_vals.masked_fill(~valid_mask, -1e4) * 10.0
        weights = F.softmax(masked_logits, dim=-1)
        weights = torch.where(valid_mask, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)

        gathered = self.rule_embeds[top_idx]  # [B, k_eff, P, D]
        out = torch.einsum("bk,bkpd->bpd", weights, gathered)
        return out.to(dtype=query_sig.dtype)


class SpatialDemoExtractor(nn.Module):
    """
    NEXUS v2.5: Extract compact active-bbox spatial tokens `[B, K*G*G, D]` from
    demonstration `(input, output)` pairs for Direct Spatial Demo Cross-Attention.
    Translation-invariant: resamples strictly within each pair's active bounding box.
    """

    def __init__(
        self,
        d_model: int,
        grid_size: int = 6,
        max_demos: int = 8,
        pad_token: int = PAD_TOKEN,
    ):
        super().__init__()
        self.d_model = d_model
        self.grid_size = grid_size
        self.max_demos = max_demos
        self.pad_token = pad_token

        self.proj = nn.Linear(d_model * 3 + 2, d_model, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, 1, grid_size * grid_size, d_model) * 0.02)
        self.demo_emb = nn.Parameter(torch.randn(1, max_demos, 1, d_model) * 0.02)
        self.norm = RMSNorm(d_model)

    def _pool_active_bbox(self, feat: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        bk, _, h, w = feat.shape
        g = self.grid_size
        device = feat.device

        r_idx = torch.arange(h, device=device, dtype=torch.float32)
        c_idx = torch.arange(w, device=device, dtype=torch.float32)
        has_r = active.any(dim=2)  # [BK, H]
        has_c = active.any(dim=1)  # [BK, W]
        any_act = has_r.any(dim=1)

        max_r = torch.where(any_act, (has_r.float() * r_idx.view(1, h)).amax(dim=1), torch.ones(bk, device=device))
        min_r = torch.where(
            any_act,
            torch.where(has_r, r_idx.view(1, h), torch.full((bk, h), float(h), device=device)).amin(dim=1),
            torch.zeros(bk, device=device),
        )
        max_c = torch.where(any_act, (has_c.float() * c_idx.view(1, w)).amax(dim=1), torch.ones(bk, device=device))
        min_c = torch.where(
            any_act,
            torch.where(has_c, c_idx.view(1, w), torch.full((bk, w), float(w), device=device)).amin(dim=1),
            torch.zeros(bk, device=device),
        )

        span_r = (max_r - min_r).clamp_min(1.0)
        span_c = (max_c - min_c).clamp_min(1.0)
        lin = (torch.arange(g, device=device, dtype=torch.float32) + 0.5) / float(g)

        ys = ((min_r.view(bk, 1) + lin.view(1, g) * span_r.view(bk, 1)) / max(h - 1, 1)) * 2.0 - 1.0
        xs = ((min_c.view(bk, 1) + lin.view(1, g) * span_c.view(bk, 1)) / max(w - 1, 1)) * 2.0 - 1.0
        grid = torch.stack(
            [xs.view(bk, 1, g).expand(bk, g, g), ys.view(bk, g, 1).expand(bk, g, g)],
            dim=-1,
        )
        return F.grid_sample(feat.float(), grid, mode="bilinear", align_corners=True).to(feat.dtype)

    def forward(
        self,
        demo_inputs: torch.Tensor,
        demo_outputs: torch.Tensor,
        token_emb: nn.Embedding,
        demo_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, k, h, w = demo_inputs.shape
        in_flat = demo_inputs.reshape(bsz * k, h, w)
        out_flat = demo_outputs.reshape(bsz * k, h, w)
        active = (in_flat != self.pad_token) | (out_flat != self.pad_token)

        in_e = token_emb(in_flat).permute(0, 3, 1, 2)
        out_e = token_emb(out_flat).permute(0, 3, 1, 2)
        diff_e = out_e - in_e
        occ_in = (in_flat != self.pad_token).to(in_e.dtype).unsqueeze(1)
        occ_out = (out_flat != self.pad_token).to(in_e.dtype).unsqueeze(1)

        cat = torch.cat([in_e, out_e, diff_e, occ_in, occ_out], dim=1)
        pooled = self._pool_active_bbox(cat, active)
        toks = pooled.flatten(2).transpose(1, 2)
        toks = self.proj(toks).view(bsz, k, self.grid_size * self.grid_size, self.d_model)

        k_idx = torch.arange(k, device=demo_inputs.device) % self.max_demos
        d_emb = self.demo_emb[:, k_idx].to(toks.dtype)
        toks = self.norm(toks + self.pos_emb.to(toks.dtype) + d_emb)
        toks = toks.reshape(bsz, k * self.grid_size * self.grid_size, self.d_model)

        key_mask = None
        if demo_mask is not None:
            km = demo_mask.bool().unsqueeze(-1).expand(bsz, k, self.grid_size * self.grid_size).reshape(bsz, -1)
            all_false = ~km.any(dim=-1, keepdim=True)
            km = km | all_false
            key_mask = km.view(bsz, 1, 1, -1)
        return toks, key_mask
