"""
mHC-Recursive Core (DeepSeek mHC + 2D FlashAttention + SwiGLU).

Implements Manifold-Constrained Hyper-Connections using Sinkhorn-Knopp
doubly stochastic projection so multi-stream recursive reasoning stays
norm-preserving and stable over many iterations.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pear.engram_2d import RotaryEmbedding2D


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms).to(x.dtype) * self.weight


def sinkhorn_knopp(
    logits: torch.Tensor,
    n_iters: int = 10,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Project an unconstrained square matrix onto the Birkhoff polytope
    (doubly stochastic matrices: non-negative, row sums = 1, col sums = 1).
    Computed in float32 for numerical stability under bfloat16 training.
    """
    z = logits.float()
    z = z - z.amax(dim=(-2, -1), keepdim=True)
    p = torch.exp(z)
    for _ in range(n_iters):
        p = p / (p.sum(dim=-1, keepdim=True) + eps)
        p = p / (p.sum(dim=-2, keepdim=True) + eps)
    return p.to(logits.dtype)


class MHCResidualBlock(nn.Module):
    """
    Wraps a sublayer `fn(norm(x))` inside a Manifold-Constrained Hyper-Connection
    across `n_streams` parallel residual tracks.

    Falls back to a standard pre-RMSNorm residual when `use_mhc=False`.
    """

    def __init__(
        self,
        d_model: int,
        fn: nn.Module,
        n_streams: int = 4,
        use_mhc: bool = True,
        sinkhorn_iters: int = 10,
    ):
        super().__init__()
        self.fn = fn
        self.n_streams = n_streams if use_mhc else 1
        self.use_mhc = use_mhc
        self.sinkhorn_iters = sinkhorn_iters
        self.norm = RMSNorm(d_model)

        if self.use_mhc:
            # Initialize near identity for smooth gradient flow at step 0
            init_res = torch.full((self.n_streams, self.n_streams), -2.0)
            init_res.fill_diagonal_(3.0)
            self.h_res_logits = nn.Parameter(init_res)
            self.alpha_pre = nn.Parameter(torch.zeros(self.n_streams))
            self.alpha_post = nn.Parameter(torch.full((self.n_streams,), -1.0))

    def forward(self, x_streams: torch.Tensor, **fn_kwargs) -> torch.Tensor:
        """
        Args:
            x_streams: [B, L, M, D] (M=1 when use_mhc=False)
        Returns:
            updated x_streams: [B, L, M, D]
        """
        if not self.use_mhc:
            u = x_streams[:, :, 0, :]
            out = u + self.fn(self.norm(u), **fn_kwargs)
            return out.unsqueeze(2)

        h_res = sinkhorn_knopp(self.h_res_logits, n_iters=self.sinkhorn_iters)  # [M, M]
        h_pre = F.softmax(self.alpha_pre, dim=0)  # [M]
        h_post = 2.0 * torch.sigmoid(self.alpha_post)  # [M]

        # Read weighted stream mixture -> sublayer -> write back across streams
        u = torch.einsum("m,blmd->bld", h_pre, x_streams)
        fn_out = self.fn(self.norm(u), **fn_kwargs)
        mixed_res = torch.einsum("ij,bljd->blid", h_res, x_streams)
        return mixed_res + fn_out.unsqueeze(2) * h_post.view(1, 1, self.n_streams, 1)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class Attention2D(nn.Module):
    """
    Bidirectional multi-head attention with QK-Norm and 2D-RoPE,
    backed by PyTorch native `scaled_dot_product_attention` (FlashAttention).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rope_2d: RotaryEmbedding2D,
        use_qk_norm: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_2d = rope_2d
        self.use_qk_norm = use_qk_norm
        self.dropout = dropout

        self.qkv_proj = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.q_norm.weight.data.fill_(2.2)
            self.k_norm.weight.data.fill_(2.2)

    def forward(
        self,
        x: torch.Tensor,
        n_prefix: int = 0,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, L, H, D_h]
        q = q.transpose(1, 2)  # [B, H, L, D_h]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = self.rope_2d.apply(q, k, n_prefix=n_prefix, grid_hw=grid_hw)

        drop_p = self.dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(attn_out)


class DemoCrossAttention(nn.Module):
    """
    NEXUS v2.5: Direct Spatial Cross-Attention from query grid tokens to compact
    active-bbox spatial tokens extracted from demonstration pairs.
    """

    def __init__(self, d_model: int, n_heads: int = 8, use_qk_norm: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_qk_norm = use_qk_norm

        self.kv_norm_in = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, d_model * 2, bias=False)
        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.q_norm.weight.data.fill_(2.0)
            self.k_norm.weight.data.fill_(2.0)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        x: torch.Tensor,
        demo_kv: torch.Tensor,
        demo_key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, lq, d = x.shape
        lk = demo_kv.shape[1]
        q = self.q_proj(x).view(bsz, lq, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.kv_norm_in(demo_kv)).view(bsz, lk, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=demo_key_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, lq, d)
        return self.gate.to(x.dtype) * self.out_proj(out)


class SpectralFNO2D(nn.Module):
    """Optional Weather-AI (FourCastNet / FNO) 2D Fourier Spectral Mixing sublayer."""

    def __init__(self, d_model: int, modes: int = 6, groups: int = 4):
        super().__init__()
        self.d_spec = max(32, d_model // 2)
        self.modes = modes
        self.groups = groups
        self.g_dim = self.d_spec // groups
        self.in_proj = nn.Linear(d_model, self.d_spec, bias=False)
        self.out_proj = nn.Linear(self.d_spec, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        scale = 0.02
        self.w_pos_re = nn.Parameter(torch.randn(groups, modes, modes, self.g_dim, self.g_dim) * scale)
        self.w_pos_im = nn.Parameter(torch.randn(groups, modes, modes, self.g_dim, self.g_dim) * scale)
        self.w_neg_re = nn.Parameter(torch.randn(groups, modes, modes, self.g_dim, self.g_dim) * scale)
        self.w_neg_im = nn.Parameter(torch.randn(groups, modes, modes, self.g_dim, self.g_dim) * scale)
        self.gate = nn.Parameter(torch.tensor(0.2))

    def _cmul(self, x_ft: torch.Tensor, w_re: torch.Tensor, w_im: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xr, xi = x_ft.real.float(), x_ft.imag.float()
            wr, wi = w_re.float(), w_im.float()
            or_ = torch.einsum("bghwi,ghwio->bghwo", xr, wr) - torch.einsum("bghwi,ghwio->bghwo", xi, wi)
            oi_ = torch.einsum("bghwi,ghwio->bghwo", xr, wi) + torch.einsum("bghwi,ghwio->bghwo", xi, wr)
            return torch.complex(or_, oi_)

    def forward(
        self,
        x: torch.Tensor,
        n_prefix: int = 0,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        n_grid = seq_len - n_prefix
        if grid_hw is None:
            side = int(n_grid ** 0.5)
            h, w = side, side
        else:
            h, w = grid_hw
        grid_u = self.in_proj(x[:, n_prefix:, :])
        with torch.amp.autocast("cuda", enabled=False):
            x2d = grid_u.view(bsz, h, w, self.groups, self.g_dim).permute(0, 3, 1, 2, 4).float()
            x_ft = torch.fft.rfft2(x2d, dim=(2, 3), norm="ortho")
            mh = min(self.modes, h // 2)
            mw = min(self.modes, x_ft.shape[3])
            out_ft = torch.zeros_like(x_ft)
            if mh > 0 and mw > 0:
                out_ft[:, :, :mh, :mw, :] = self._cmul(
                    x_ft[:, :, :mh, :mw, :], self.w_pos_re[:, :mh, :mw], self.w_pos_im[:, :mh, :mw]
                )
                out_ft[:, :, -mh:, :mw, :] = self._cmul(
                    x_ft[:, :, -mh:, :mw, :], self.w_neg_re[:, :mh, :mw], self.w_neg_im[:, :mh, :mw]
                )
            y2d = torch.fft.irfft2(out_ft, s=(h, w), dim=(2, 3), norm="ortho")
        y_flat = y2d.permute(0, 2, 3, 1, 4).reshape(bsz, h * w, self.d_spec).to(x.dtype)
        delta_grid = self.gate.to(x.dtype) * self.out_proj(y_flat)
        if n_prefix > 0:
            return torch.cat([torch.zeros((bsz, n_prefix, d), device=x.device, dtype=x.dtype), delta_grid], dim=1)
        return delta_grid


class AlphaFoldAxialNCA(nn.Module):
    """Optional AlphaFold Axial Row/Col Gating + Morphogenesis Depthwise 3x3 NCA sublayer."""

    def __init__(self, d_model: int):
        super().__init__()
        self.row_gate = nn.Linear(d_model, d_model, bias=False)
        self.col_gate = nn.Linear(d_model, d_model, bias=False)
        self.row_val = nn.Linear(d_model, d_model, bias=False)
        self.col_val = nn.Linear(d_model, d_model, bias=False)
        self.nca_dw = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False)
        self.nca_pw = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.gate = nn.Parameter(torch.tensor(0.2))

    def forward(
        self,
        x: torch.Tensor,
        n_prefix: int = 0,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        n_grid = seq_len - n_prefix
        if grid_hw is None:
            side = int(n_grid ** 0.5)
            h, w = side, side
        else:
            h, w = grid_hw
        xg = x[:, n_prefix:, :].view(bsz, h, w, d)
        r_ctx = self.row_val(xg).mean(dim=2, keepdim=True)
        c_ctx = self.col_val(xg).mean(dim=1, keepdim=True)
        axial = F.silu(self.row_gate(xg)) * r_ctx + F.silu(self.col_gate(xg)) * c_ctx
        nca = self.nca_dw(xg.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        nca = self.nca_pw(F.silu(nca))
        delta_grid = self.gate.to(x.dtype) * self.out_proj((axial + nca).reshape(bsz, h * w, d))
        if n_prefix > 0:
            return torch.cat([torch.zeros((bsz, n_prefix, d), device=x.device, dtype=x.dtype), delta_grid], dim=1)
        return delta_grid


class RecursiveBlock2D(nn.Module):
    """Single shared Transformer block with mHC Attention2D + optional v2.5 cross-domain sublayers + mHC SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        rope_2d: RotaryEmbedding2D,
        mhc_streams: int = 4,
        use_mhc: bool = True,
        use_qk_norm: bool = True,
        dropout: float = 0.0,
        use_demo_xattn: bool = False,
        use_spectral_fno: bool = False,
        use_axial_nca: bool = False,
    ):
        super().__init__()
        self.attn_block = MHCResidualBlock(
            d_model=d_model,
            fn=Attention2D(
                d_model=d_model,
                n_heads=n_heads,
                rope_2d=rope_2d,
                use_qk_norm=use_qk_norm,
                dropout=dropout,
            ),
            n_streams=mhc_streams,
            use_mhc=use_mhc,
        )
        self.demo_xattn_block = (
            MHCResidualBlock(
                d_model=d_model,
                fn=DemoCrossAttention(d_model=d_model, n_heads=n_heads, use_qk_norm=use_qk_norm),
                n_streams=mhc_streams,
                use_mhc=use_mhc,
            )
            if use_demo_xattn
            else None
        )
        self.fno_block = (
            MHCResidualBlock(
                d_model=d_model,
                fn=SpectralFNO2D(d_model=d_model),
                n_streams=mhc_streams,
                use_mhc=use_mhc,
            )
            if use_spectral_fno
            else None
        )
        self.axial_nca_block = (
            MHCResidualBlock(
                d_model=d_model,
                fn=AlphaFoldAxialNCA(d_model=d_model),
                n_streams=mhc_streams,
                use_mhc=use_mhc,
            )
            if use_axial_nca
            else None
        )
        self.ffn_block = MHCResidualBlock(
            d_model=d_model,
            fn=SwiGLU(d_model=d_model, d_ff=d_ff, dropout=dropout),
            n_streams=mhc_streams,
            use_mhc=use_mhc,
        )

    def forward(
        self,
        x_streams: torch.Tensor,
        n_prefix: int = 0,
        grid_hw: Optional[Tuple[int, int]] = None,
        demo_kv: Optional[torch.Tensor] = None,
        demo_key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_streams = self.attn_block(x_streams, n_prefix=n_prefix, grid_hw=grid_hw)
        if self.demo_xattn_block is not None and demo_kv is not None:
            x_streams = self.demo_xattn_block(x_streams, demo_kv=demo_kv, demo_key_mask=demo_key_mask)
        if self.fno_block is not None:
            x_streams = self.fno_block(x_streams, n_prefix=n_prefix, grid_hw=grid_hw)
        if self.axial_nca_block is not None:
            x_streams = self.axial_nca_block(x_streams, n_prefix=n_prefix, grid_hw=grid_hw)
        x_streams = self.ffn_block(x_streams)
        return x_streams
