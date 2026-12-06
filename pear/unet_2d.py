"""
Moteur 2 — NEXUS-UNet 2D: Multi-Scale ConvNeXt-FiLM + Bottleneck Attention + Demo Cross-Attention.

Pure neural complementary 2D vision architecture (~14M params) sharing the exact
same Deep Supervision, Bidirectional Cycle, Delta-Titans Memory, Topology-Engram,
and Closed-Loop AIRV / Pixel-PoE API as NEXUSv2 (Transformer).

Why complementary to NEXUSv2 Transformer:
  - Scale 0 (H x W): crisp 5x5 / 3x3 depthwise-separable ConvNeXt-FiLM blocks
    (strong inductive bias for contours, objects, cellular neighbors, bounding boxes).
  - Scale 1 (H/2 x W/2): mid-level object & panel geometry with skip connections.
  - Scale 2 (H/4 x W/4): compact 2D self-attention + direct spatial DemoCrossAttention
    (global scene matching at ~1/100th the attention cost of 30x30 tokens).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pear.delta_memory import DeltaTitansMemory, HippocampalTaskBank, SpatialDemoExtractor
from pear.engram_2d import TopologyEngram2D
from pear.mhc_core import DemoCrossAttention, RMSNorm
from pear.model import NEXUSv2, NEXUSv2Config


class ConvNeXtFiLM2D(nn.Module):
    """2D ConvNeXt residual block with LayerNorm2d and zero-init FiLM rule conditioning."""

    def __init__(self, channels: int, cond_dim: int, kernel_size: int = 3, expansion: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad, groups=channels)
        self.norm = RMSNorm(channels)
        self.film = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        hidden = channels * expansion
        self.pw1 = nn.Linear(channels, hidden, bias=False)
        self.pw2 = nn.Linear(hidden, channels, bias=False)
        self.gamma = nn.Parameter(torch.full((channels,), 0.2))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W], cond: [B, cond_dim]
        h = self.dwconv(x)
        h = h.permute(0, 2, 3, 1)  # [B, H, W, C]
        h = self.norm(h)
        scale, shift = self.film(cond).chunk(2, dim=-1)  # [B, C] each
        h = h * (1.0 + scale[:, None, None, :]) + shift[:, None, None, :]
        h = self.pw2(F.silu(self.pw1(h)))
        h = h * self.gamma
        return x + h.permute(0, 3, 1, 2)


class BottleneckAttnBlock(nn.Module):
    """Pre-RMSNorm Self-Attention (QK-Norm) + Optional DemoCrossAttention + SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        use_demo_xattn: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.qk_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 2.0))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.demo_xattn = (
            DemoCrossAttention(d_model=d_model, n_heads=n_heads, use_qk_norm=True)
            if use_demo_xattn
            else None
        )

        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        demo_kv: Optional[torch.Tensor] = None,
        demo_key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: [B, L, D]
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2) * self.qk_scale
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out_proj(attn.transpose(1, 2).contiguous().view(bsz, seq_len, dim))

        if self.demo_xattn is not None and demo_kv is not None:
            x = x + self.demo_xattn(x, demo_kv, demo_key_mask=demo_key_mask)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class NEXUSUNet2D(NEXUSv2):
    """
    Moteur 2: Multi-Scale 2D U-Net + Bottleneck Attention + Demo Cross-Attention.

    Inherits `NEXUSv2` so `encode_demos`, `encode_demo_spatial`, `init_carry`,
    `forward`, and `forward_closed_loop` are 100% compatible with `train_local.py`
    pretraining, TTT, AIRV, and Multi-Model Pixel-PoE ensembling.
    """

    def __init__(self, config: NEXUSv2Config):
        # Skip NEXUSv2.__init__ so we don't allocate unused Transformer trunk layers
        nn.Module.__init__(self)
        self.config = config
        d = config.d_model
        self.n_streams = 1

        # Shared front-end embeddings & Topology-Engram
        self.token_embedding = nn.Embedding(config.vocab_size, d)
        d_edge = max(32, d // 4)
        self.edge_coord_emb = nn.Embedding(config.max_grid_size + 1, d_edge)
        self.edge_coord_proj = nn.Linear(d_edge * 4, d, bias=False)
        self.edge_coord_gate = nn.Parameter(torch.tensor(0.5))
        self.engram_2d = (
            TopologyEngram2D(d_model=d, pad_token=config.pad_token)
            if config.use_topology_engram
            else None
        )

        # Task conditioning & direction embeddings (skip 8.4M unused task table when Delta-Titans is active)
        n_task_rows = 1 if config.use_delta_memory else config.num_tasks
        self.puzzle_embedding = nn.Embedding(n_task_rows, config.n_puzzle_tokens * d)
        self.dir_embedding = nn.Embedding(2, d)

        # Initial answer (y) and latent carry (z) states
        self.y_init = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.z_init = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)

        self.xy_inject = nn.Linear(d * 2, d, bias=False)
        self.yz_inject = nn.Linear(d * 2, d, bias=False)
        self.rule_broadcast = nn.Linear(d, d, bias=False)
        self.rule_broadcast_gate = nn.Parameter(torch.tensor(0.25))

        # Multi-scale channel widths scaled from d_model (~14.8M params at d_model=256)
        c0 = max(64, d // 2)
        c1 = max(96, (d * 3) // 4)
        c2 = max(128, (d // config.n_heads) * config.n_heads)

        self.in_proj = nn.Conv2d(d, c0, kernel_size=1, bias=False)
        self.out_proj_unet = nn.Conv2d(c0, d, kernel_size=1, bias=False)

        # Encoder
        self.enc0 = nn.ModuleList([
            ConvNeXtFiLM2D(c0, cond_dim=d, kernel_size=5, expansion=3),
            ConvNeXtFiLM2D(c0, cond_dim=d, kernel_size=3, expansion=3),
        ])
        self.down0 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)
        self.enc1 = nn.ModuleList([
            ConvNeXtFiLM2D(c1, cond_dim=d, kernel_size=3, expansion=3),
            ConvNeXtFiLM2D(c1, cond_dim=d, kernel_size=3, expansion=3),
        ])
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)

        # Bottleneck (H/4 x W/4): 2D pos emb + Self-Attention + DemoCrossAttention
        self.bot_pos_r = nn.Embedding(16, c2 // 2)
        self.bot_pos_c = nn.Embedding(16, c2 - (c2 // 2))
        self.demo_kv_proj = nn.Linear(d, c2, bias=False) if config.use_demo_xattn else None
        self.bottleneck = nn.ModuleList([
            BottleneckAttnBlock(
                d_model=c2,
                n_heads=config.n_heads,
                d_ff=c2 * 3,
                use_demo_xattn=config.use_demo_xattn,
            )
            for _ in range(max(2, config.n_layers))
        ])

        # Decoder with skip fusions
        self.up1_conv = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.fuse1 = nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=False)
        self.dec1 = nn.ModuleList([
            ConvNeXtFiLM2D(c1, cond_dim=d, kernel_size=3, expansion=3),
            ConvNeXtFiLM2D(c1, cond_dim=d, kernel_size=3, expansion=3),
        ])
        self.up0_conv = nn.Conv2d(c1, c0, kernel_size=3, padding=1)
        self.fuse0 = nn.Conv2d(c0 * 2, c0, kernel_size=1, bias=False)
        self.dec0 = nn.ModuleList([
            ConvNeXtFiLM2D(c0, cond_dim=d, kernel_size=3, expansion=3),
            ConvNeXtFiLM2D(c0, cond_dim=d, kernel_size=3, expansion=3),
        ])

        self.register_parameter("stream_collapse", None)

        # Shared Delta-Titans Memory, SpatialDemoExtractor, Task Bank, Output & ACT Heads
        self.demo_spatial_extractor = (
            SpatialDemoExtractor(
                d_model=d,
                grid_size=config.demo_xattn_grid_size,
                pad_token=config.pad_token,
            )
            if config.use_demo_xattn
            else None
        )
        if config.use_delta_memory:
            self.delta_memory = DeltaTitansMemory(
                d_model=d,
                n_puzzle_tokens=config.n_puzzle_tokens,
                d_k=config.delta_mem_dim,
                d_v=config.delta_mem_dim,
                vocab_size=config.vocab_size,
                pad_token=config.pad_token,
            )
            self.task_bank = HippocampalTaskBank(
                sig_dim=self.delta_memory.signature_dim,
                n_puzzle_tokens=config.n_puzzle_tokens,
                d_model=d,
            )
        else:
            self.delta_memory = None
            self.task_bank = None

        if config.use_bidirectional:
            self.cycle_err_proj = nn.Linear(d, d, bias=False)
            self.cycle_err_gate = nn.Parameter(torch.tensor(0.05))
        else:
            self.cycle_err_proj = None
            self.register_parameter("cycle_err_gate", None)

        self.final_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)
        self.halt_head = (
            nn.Sequential(
                nn.Linear(d, d // 2),
                nn.SiLU(),
                nn.Linear(d // 2, 1),
            )
            if config.use_act_halting
            else None
        )
        self._init_weights()

    def _run_trunk(
        self,
        streams: torch.Tensor,
        n_prefix: int,
        grid_hw: Optional[Tuple[int, int]] = None,
        demo_kv: Optional[torch.Tensor] = None,
        demo_key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Process `[B, n_prefix + H*W, 1, D]` through the 3-scale 2D U-Net + Bottleneck Attention.
        Uses the prefix tokens (puzzle/rule + direction) as FiLM conditioning across all
        spatial scales and `demo_kv` in the bottleneck cross-attention.
        """
        bsz, total_len, _, dim = streams.shape
        if grid_hw is None:
            side = int((total_len - n_prefix) ** 0.5)
            h, w = side, side
        else:
            h, w = grid_hw

        x_flat = streams.squeeze(2)  # [B, n_prefix + H*W, D]
        prefix = x_flat[:, :n_prefix, :]  # [B, n_prefix, D]
        grid_tok = x_flat[:, n_prefix:, :]  # [B, H*W, D]
        cond = prefix.mean(dim=1)  # [B, D]

        # [B, D, H, W] -> [B, C0, H, W]
        f = self.in_proj(grid_tok.view(bsz, h, w, dim).permute(0, 3, 1, 2).contiguous())

        # Scale 0 Encoder
        for blk in self.enc0:
            f = blk(f, cond)
        s0 = f

        # Scale 1 Encoder
        f = self.down0(s0)
        for blk in self.enc1:
            f = blk(f, cond)
        s1 = f

        # Scale 2 Bottleneck
        b_feat = self.down1(s1)
        _, c2, bh, bw = b_feat.shape
        r_idx = torch.arange(bh, device=b_feat.device).clamp_max(15)
        c_idx = torch.arange(bw, device=b_feat.device).clamp_max(15)
        pos_2d = torch.cat(
            [
                self.bot_pos_r(r_idx)[:, None, :].expand(bh, bw, -1),
                self.bot_pos_c(c_idx)[None, :, :].expand(bh, bw, -1),
            ],
            dim=-1,
        )  # [bh, bw, c2]
        b_seq = b_feat.permute(0, 2, 3, 1).contiguous().view(bsz, bh * bw, c2) + pos_2d.view(1, bh * bw, c2)
        kv_proj = self.demo_kv_proj(demo_kv) if (self.demo_kv_proj is not None and demo_kv is not None) else None
        for blk in self.bottleneck:
            b_seq = blk(b_seq, demo_kv=kv_proj, demo_key_mask=demo_key_mask)
        b_out = b_seq.view(bsz, bh, bw, c2).permute(0, 3, 1, 2).contiguous()

        # Scale 1 Decoder
        u1 = self.up1_conv(F.interpolate(b_out, size=(s1.shape[2], s1.shape[3]), mode="nearest"))
        f = self.fuse1(torch.cat([u1, s1], dim=1))
        for blk in self.dec1:
            f = blk(f, cond)

        # Scale 0 Decoder
        u0 = self.up0_conv(F.interpolate(f, size=(s0.shape[2], s0.shape[3]), mode="nearest"))
        f = self.fuse0(torch.cat([u0, s0], dim=1))
        for blk in self.dec0:
            f = blk(f, cond)

        out_grid = self.out_proj_unet(f).permute(0, 2, 3, 1).contiguous().view(bsz, h * w, dim)
        out_full = torch.cat([prefix, grid_tok + out_grid], dim=1)
        return out_full.unsqueeze(2)
