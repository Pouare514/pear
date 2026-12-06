"""
NEXUS v2 Model: Recursive 2D-RoPE + mHC + 2D Topology-Engram + ACT + Deep Supervision.

Designed to be compact (~6-10M params), ablation-friendly (every pillar toggleable),
and fast in bfloat16 on an RTX 4080 Laptop GPU (12 GB VRAM).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pear.delta_memory import DeltaTitansMemory, HippocampalTaskBank, SpatialDemoExtractor
from pear.engram_2d import RotaryEmbedding2D, TopologyEngram2D
from pear.grid_codec import MAX_GRID_SIZE, PAD_TOKEN, VOCAB_SIZE
from pear.mhc_core import RMSNorm, RecursiveBlock2D


@dataclass
class NEXUSv2Config:
    d_model: int = 256
    n_layers: int = 3
    n_heads: int = 8
    d_ff: int = 768
    dropout: float = 0.0

    vocab_size: int = VOCAB_SIZE
    max_grid_size: int = MAX_GRID_SIZE
    pad_token: int = PAD_TOKEN

    n_puzzle_tokens: int = 8
    num_tasks: int = 4096

    n_latent_steps: int = 2
    n_latent_grad_steps: int = 2
    n_sup_steps: int = 4

    # Explicit ablation flags (5 Pillars)
    use_mhc: bool = True
    mhc_streams: int = 4
    use_topology_engram: bool = True
    use_delta_memory: bool = True
    delta_mem_dim: int = 128
    use_qk_norm: bool = True
    use_act_halting: bool = True
    use_bidirectional: bool = True

    # NEXUS v2.5 cross-domain upgrades (default False for 100% v2.0 checkpoint compatibility)
    arch: str = "transformer"  # "transformer" (NEXUSv2) or "unet2d" (Moteur 2 NEXUSUNet2D)
    use_demo_xattn: bool = False
    demo_xattn_grid_size: int = 6
    use_spectral_fno: bool = False
    use_axial_nca: bool = False


class NEXUSv2(nn.Module):
    """
    NEXUS v2 Recursive 2D Reasoning Architecture.
    """

    def __init__(self, config: NEXUSv2Config):
        super().__init__()
        self.config = config
        d = config.d_model
        self.n_streams = config.mhc_streams if config.use_mhc else 1

        # Input token embedding + optional 2D Topology-Engram + Shared 4-Edge discrete coords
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

        # Task conditioning (puzzle embeddings) & direction token ([FWD]=0, [INV]=1)
        self.puzzle_embedding = nn.Embedding(config.num_tasks, config.n_puzzle_tokens * d)
        self.dir_embedding = nn.Embedding(2, d)

        # Initial answer (y) and latent reasoning (z) states
        self.y_init = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.z_init = nn.Parameter(torch.randn(1, 1, self.n_streams, d) * 0.02)

        # State injection projections + global rule broadcast conditioning
        self.xy_inject = nn.Linear(d * 2, d, bias=False)
        self.yz_inject = nn.Linear(d * 2, d, bias=False)
        self.rule_broadcast = nn.Linear(d, d, bias=False)
        self.rule_broadcast_gate = nn.Parameter(torch.tensor(0.25))

        # Shared 2D-RoPE & Recursive Transformer trunk
        head_dim = d // config.n_heads
        self.rope_2d = RotaryEmbedding2D(
            head_dim=head_dim,
            max_grid_size=config.max_grid_size,
        )
        self.trunk = nn.ModuleList([
            RecursiveBlock2D(
                d_model=d,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                rope_2d=self.rope_2d,
                mhc_streams=self.n_streams,
                use_mhc=config.use_mhc,
                use_qk_norm=config.use_qk_norm,
                dropout=config.dropout,
                use_demo_xattn=config.use_demo_xattn,
                use_spectral_fno=config.use_spectral_fno,
                use_axial_nca=config.use_axial_nca,
            )
            for _ in range(config.n_layers)
        ])

        self.demo_spatial_extractor = (
            SpatialDemoExtractor(
                d_model=d,
                grid_size=config.demo_xattn_grid_size,
                pad_token=config.pad_token,
            )
            if config.use_demo_xattn
            else None
        )

        if self.n_streams > 1:
            self.stream_collapse = nn.Parameter(torch.zeros(self.n_streams))
        else:
            self.register_parameter("stream_collapse", None)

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

        # Pilier 3: Delta-Titans Task Memory + Hippocampal Task Bank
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

        # Pilier 5: Closed-Loop Bidirectional Cycle-Refinement feedback projection
        if config.use_bidirectional:
            self.cycle_err_proj = nn.Linear(d, d, bias=False)
            self.cycle_err_gate = nn.Parameter(torch.tensor(0.05))
        else:
            self.cycle_err_proj = None
            self.register_parameter("cycle_err_gate", None)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_embedding.weight, std=0.25)
        nn.init.normal_(self.puzzle_embedding.weight, std=0.02)
        nn.init.normal_(self.dir_embedding.weight, std=0.02)
        nn.init.normal_(self.lm_head.weight, std=0.02)
        for m in (self.xy_inject, self.yz_inject, self.rule_broadcast):
            nn.init.normal_(m.weight, std=0.02)
        if self.cycle_err_proj is not None:
            nn.init.normal_(self.cycle_err_proj.weight, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _compute_input_coord_emb(self, input_grid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """
        Compute leak-free Shared 4-Edge discrete coordinate embeddings strictly from
        `input_grid`: E(r), E(c), E(max_r - r), E(max_c - c), enabling exact D4
        rotations, reflections, and transpositions across variable rectangular grids.
        """
        bsz, h, w = input_grid.shape
        device = input_grid.device
        max_idx = self.config.max_grid_size
        act = input_grid != self.config.pad_token  # [B, H, W]

        r_vec = torch.arange(h, device=device, dtype=torch.long)
        c_vec = torch.arange(w, device=device, dtype=torch.long)
        r = r_vec.view(1, h, 1).expand(bsz, h, w)
        c = c_vec.view(1, 1, w).expand(bsz, h, w)

        has_r = act.any(dim=2)  # [B, H]
        has_c = act.any(dim=1)  # [B, W]
        max_r = (has_r.long() * r_vec.view(1, h)).amax(dim=1).view(bsz, 1, 1)
        max_c = (has_c.long() * c_vec.view(1, w)).amax(dim=1).view(bsz, 1, 1)
        any_act = act.any(dim=1).any(dim=1).view(bsz, 1, 1)

        min_r = torch.where(
            has_r,
            r_vec.view(1, h).expand(bsz, h),
            torch.full((bsz, h), h, device=device, dtype=torch.long),
        ).amin(dim=1).view(bsz, 1, 1)
        min_r = torch.where(any_act, min_r, torch.zeros_like(min_r))
        min_c = torch.where(
            has_c,
            c_vec.view(1, w).expand(bsz, w),
            torch.full((bsz, w), w, device=device, dtype=torch.long),
        ).amin(dim=1).view(bsz, 1, 1)
        min_c = torch.where(any_act, min_c, torch.zeros_like(min_c))

        fwd_r = torch.where(r >= min_r, (r - min_r).clamp(0, max_idx), torch.full_like(r, max_idx))
        fwd_c = torch.where(c >= min_c, (c - min_c).clamp(0, max_idx), torch.full_like(c, max_idx))
        rev_r = torch.where(any_act & (r >= min_r) & (r <= max_r), max_r - r, torch.full_like(r, max_idx)).clamp(0, max_idx)
        rev_c = torch.where(any_act & (c >= min_c) & (c <= max_c), max_c - c, torch.full_like(c, max_idx)).clamp(0, max_idx)

        feats = torch.cat(
            [
                self.edge_coord_emb(fwd_r),
                self.edge_coord_emb(fwd_c),
                self.edge_coord_emb(rev_r),
                self.edge_coord_emb(rev_c),
            ],
            dim=-1,
        ).flatten(1, 2).to(dtype=dtype)
        return self.edge_coord_gate.to(dtype=dtype) * self.edge_coord_proj(feats)

    def _collapse_streams(self, x_streams: torch.Tensor) -> torch.Tensor:
        if self.n_streams == 1:
            return x_streams[:, :, 0, :]
        w = F.softmax(self.stream_collapse, dim=0)
        return torch.einsum("m,blmd->bld", w, x_streams)

    def _run_trunk(
        self,
        streams: torch.Tensor,
        n_prefix: int,
        grid_hw: Optional[Tuple[int, int]] = None,
        demo_kv: Optional[torch.Tensor] = None,
        demo_key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for block in self.trunk:
            streams = block(
                streams,
                n_prefix=n_prefix,
                grid_hw=grid_hw,
                demo_kv=demo_kv,
                demo_key_mask=demo_key_mask,
            )
        return streams

    def _build_prefix(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        task_ids: Optional[torch.Tensor] = None,
        puzzle_embeds: Optional[torch.Tensor] = None,
        direction: int = 0,
    ) -> torch.Tensor:
        p_tokens = self.config.n_puzzle_tokens
        d = self.config.d_model

        if puzzle_embeds is not None:
            if puzzle_embeds.dim() == 2:
                p_emb = puzzle_embeds.unsqueeze(0).expand(batch_size, p_tokens, d)
            else:
                p_emb = puzzle_embeds
        elif task_ids is not None:
            p_emb = self.puzzle_embedding(task_ids).view(batch_size, p_tokens, d)
        else:
            p_emb = torch.zeros((batch_size, p_tokens, d), device=device, dtype=dtype)

        dir_idx = torch.full((batch_size, 1), direction, device=device, dtype=torch.long)
        dir_emb = self.dir_embedding(dir_idx)
        return torch.cat([p_emb.to(dtype), dir_emb.to(dtype)], dim=1)

    def init_carry(
        self,
        batch_size: int,
        h: int,
        w: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initialize detached carry states `(y, z_grid)` for recursive supervision."""
        target_dtype = dtype or self.token_embedding.weight.dtype
        n_grid = h * w
        y = self.y_init.to(device=device, dtype=target_dtype).expand(batch_size, n_grid, self.config.d_model)
        z_grid = self.z_init.to(device=device, dtype=target_dtype).expand(
            batch_size, n_grid, self.n_streams, self.config.d_model
        )
        return y, z_grid

    def encode_demos(
        self,
        demo_inputs: Optional[torch.Tensor],
        demo_outputs: Optional[torch.Tensor],
        demo_mask: Optional[torch.Tensor] = None,
        use_task_bank: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Infer task rule embeddings `[B, P, D]` from demonstration pairs using
        Delta-Titans Task Memory (plus optional Hippocampal Task Bank warm-start).
        """
        if self.delta_memory is None or demo_inputs is None or demo_outputs is None:
            return None, None, None
        rule_tokens, task_sig, mean_surprise = self.delta_memory(
            demo_inputs,
            demo_outputs,
            demo_mask=demo_mask,
            token_emb=self.token_embedding,
        )
        if use_task_bank and self.task_bank is not None:
            warm = self.task_bank.retrieve(task_sig).to(dtype=rule_tokens.dtype)
            rule_tokens = rule_tokens + 0.25 * warm
        return rule_tokens, task_sig, mean_surprise

    def encode_demo_spatial(
        self,
        demo_inputs: Optional[torch.Tensor],
        demo_outputs: Optional[torch.Tensor],
        demo_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        NEXUS v2.5: Extract spatial demo tokens `[B, K*G*G, D]` and key mask for
        Direct Spatial Demo Cross-Attention inside trunk blocks.
        """
        if self.demo_spatial_extractor is None or demo_inputs is None or demo_outputs is None:
            return None, None
        return self.demo_spatial_extractor(
            demo_inputs,
            demo_outputs,
            token_emb=self.token_embedding,
            demo_mask=demo_mask,
        )

    def forward_step(
        self,
        input_grid: torch.Tensor,
        y: torch.Tensor,
        z_grid: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None,
        puzzle_embeds: Optional[torch.Tensor] = None,
        target_grid: Optional[torch.Tensor] = None,
        loss_weights: Optional[torch.Tensor] = None,
        direction: int = 0,
        cycle_feedback: Optional[torch.Tensor] = None,
        demo_kv: Optional[torch.Tensor] = None,
        demo_key_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, object], torch.Tensor, torch.Tensor]:
        """
        Execute a single outer Deep Supervision step (`n_latent_steps` latent updates +
        1 answer refinement) and return `(step_outputs, y_next.detach(), z_grid_next.detach())`.

        Calling `.backward()` immediately after each `forward_step` frees activations
        per supervision step (TRM-style) and cuts peak VRAM dramatically.
        """
        bsz, h, w = input_grid.shape
        n_grid = h * w
        d = self.config.d_model
        m = self.n_streams

        x_tok = self.token_embedding(input_grid.flatten(1, 2))
        if self.engram_2d is not None:
            x_tok = x_tok + self.engram_2d(input_grid)
        x_tok = x_tok + self._compute_input_coord_emb(input_grid, x_tok.dtype)

        prefix = self._build_prefix(
            batch_size=bsz,
            device=input_grid.device,
            dtype=x_tok.dtype,
            task_ids=task_ids,
            puzzle_embeds=puzzle_embeds,
            direction=direction,
        )
        n_prefix = prefix.shape[1]
        prefix_streams = prefix.unsqueeze(2).expand(bsz, n_prefix, m, d)

        y_curr = y.to(dtype=x_tok.dtype)
        z_curr = z_grid.to(dtype=x_tok.dtype)

        if cycle_feedback is not None and self.cycle_err_proj is not None:
            fb = self.cycle_err_gate.to(dtype=z_curr.dtype) * self.cycle_err_proj(
                cycle_feedback.to(dtype=z_curr.dtype)
            )
            z_curr = z_curr + fb.unsqueeze(2)

        rule_ctx = self.rule_broadcast_gate.to(dtype=x_tok.dtype) * self.rule_broadcast(
            prefix[:, :-1, :].mean(dim=1, keepdim=True)
        )  # [B, 1, D]

        total_latent = max(1, self.config.n_latent_steps)
        grad_steps = max(1, min(total_latent, self.config.n_latent_grad_steps))
        no_grad_steps = total_latent - grad_steps

        if no_grad_steps > 0:
            with torch.no_grad():
                for _ in range(no_grad_steps):
                    xy = x_tok + self.xy_inject(torch.cat([x_tok, y_curr], dim=-1)) + rule_ctx
                    z_streams = torch.cat([prefix_streams, z_curr + xy.unsqueeze(2)], dim=1)
                    z_streams = self._run_trunk(
                        z_streams, n_prefix=n_prefix, grid_hw=(h, w), demo_kv=demo_kv, demo_key_mask=demo_key_mask
                    )
                    z_curr = z_streams[:, n_prefix:, :, :]

        for _ in range(grad_steps):
            xy = x_tok + self.xy_inject(torch.cat([x_tok, y_curr], dim=-1)) + rule_ctx
            z_streams = torch.cat([prefix_streams, z_curr + xy.unsqueeze(2)], dim=1)
            z_streams = self._run_trunk(
                z_streams, n_prefix=n_prefix, grid_hw=(h, w), demo_kv=demo_kv, demo_key_mask=demo_key_mask
            )
            z_curr = z_streams[:, n_prefix:, :, :]

        z_grid_collapsed = self._collapse_streams(z_curr)
        yz = z_grid_collapsed + self.yz_inject(torch.cat([y_curr, z_grid_collapsed], dim=-1))
        y_streams = torch.cat([prefix_streams, yz.unsqueeze(2).expand(bsz, n_grid, m, d)], dim=1)
        y_streams = self._run_trunk(
            y_streams, n_prefix=n_prefix, grid_hw=(h, w), demo_kv=demo_kv, demo_key_mask=demo_key_mask
        )
        y_next = y_curr + self._collapse_streams(y_streams[:, n_prefix:, :, :])

        y_normed = self.final_norm(y_next)
        logits_s = self.lm_head(y_normed).view(bsz, h, w, self.config.vocab_size)

        halt_logit_s: Optional[torch.Tensor] = None
        halt_prob_s: Optional[torch.Tensor] = None
        if self.halt_head is not None:
            halt_logit_s = self.halt_head(y_normed.mean(dim=1)).squeeze(-1)
            halt_prob_s = torch.sigmoid(halt_logit_s)

        ce_loss_s: Optional[torch.Tensor] = None
        halt_loss_s: Optional[torch.Tensor] = None
        total_loss_s: Optional[torch.Tensor] = None

        if target_grid is not None:
            ce_raw = F.cross_entropy(
                logits_s.float().reshape(-1, self.config.vocab_size),
                target_grid.reshape(-1),
                reduction="none",
            ).view(bsz, h, w)
            if loss_weights is not None:
                lw = loss_weights.float()
                ce_loss_s = (ce_raw * lw).sum() / lw.sum().clamp_min(1.0)
            else:
                ce_loss_s = ce_raw.mean()

            if halt_logit_s is not None:
                exact_s = (logits_s.detach().argmax(dim=-1) == target_grid).all(dim=(1, 2)).float()
                halt_loss_s = F.binary_cross_entropy_with_logits(halt_logit_s.float(), exact_s)
                total_loss_s = ce_loss_s + 0.1 * halt_loss_s
            else:
                total_loss_s = ce_loss_s

        step_out = {
            "logits": logits_s,
            "loss": total_loss_s,
            "ce_loss": ce_loss_s,
            "halt_loss": halt_loss_s,
            "halt_prob": halt_prob_s,
        }
        return step_out, y_next.detach(), z_curr.detach()

    def forward(
        self,
        input_grid: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None,
        puzzle_embeds: Optional[torch.Tensor] = None,
        target_grid: Optional[torch.Tensor] = None,
        loss_weights: Optional[torch.Tensor] = None,
        direction: int = 0,
        n_sup_steps: Optional[int] = None,
        act_threshold: Optional[float] = None,
    ) -> Dict[str, object]:
        """
        Args:
            input_grid: [B, H, W] integer grid tokens (0..10).
            task_ids: Optional [B] task indices for `puzzle_embedding`.
            puzzle_embeds: Optional [B, P, D] or [P, D] custom puzzle embeddings (for TTT/HMS).
            target_grid: Optional [B, H, W] ground-truth grid for training/TTT loss.
            loss_weights: Optional [B, H, W] per-cell weights for border supervision.
            direction: 0 for [FWD] (X -> Y), 1 for [INV] (Y -> X).
            n_sup_steps: Override number of outer deep-supervision steps.
            act_threshold: Early-stop threshold during inference when `target_grid is None`.
        """
        bsz, h, w = input_grid.shape
        steps_to_run = n_sup_steps if n_sup_steps is not None else self.config.n_sup_steps
        y, z_grid = self.init_carry(bsz, h, w, input_grid.device)

        all_logits: List[torch.Tensor] = []
        halt_probs: List[torch.Tensor] = []
        ce_losses: List[torch.Tensor] = []
        halt_losses: List[torch.Tensor] = []
        step_weights: List[float] = []

        for s in range(steps_to_run):
            step_out, y, z_grid = self.forward_step(
                input_grid=input_grid,
                y=y,
                z_grid=z_grid,
                task_ids=task_ids,
                puzzle_embeds=puzzle_embeds,
                target_grid=target_grid,
                loss_weights=loss_weights,
                direction=direction,
            )
            all_logits.append(step_out["logits"])
            if step_out["halt_prob"] is not None:
                halt_probs.append(step_out["halt_prob"])

            if target_grid is not None:
                ce_losses.append(step_out["ce_loss"])
                step_weights.append(float(s + 1))
                if step_out["halt_loss"] is not None:
                    halt_losses.append(step_out["halt_loss"])
            elif (
                act_threshold is not None
                and step_out["halt_prob"] is not None
                and s >= 1
                and float(step_out["halt_prob"].min().item()) > act_threshold
            ):
                break

        total_loss: Optional[torch.Tensor] = None
        ce_loss_out: Optional[torch.Tensor] = None
        halt_loss_out: Optional[torch.Tensor] = None

        if ce_losses:
            w_sum = sum(step_weights)
            ce_loss_out = sum(w * l for w, l in zip(step_weights, ce_losses)) / w_sum
            if halt_losses:
                halt_loss_out = sum(w * l for w, l in zip(step_weights, halt_losses)) / w_sum
                total_loss = ce_loss_out + 0.1 * halt_loss_out
            else:
                total_loss = ce_loss_out

        return {
            "logits": all_logits[-1],
            "all_logits": all_logits,
            "loss": total_loss,
            "ce_loss": ce_loss_out,
            "halt_loss": halt_loss_out,
            "halt_probs": halt_probs,
            "steps_used": len(all_logits),
        }

    def forward_closed_loop(
        self,
        input_grid: torch.Tensor,
        puzzle_embeds: Optional[torch.Tensor] = None,
        demo_inputs: Optional[torch.Tensor] = None,
        demo_outputs: Optional[torch.Tensor] = None,
        demo_mask: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        n_fwd_steps_1: int = 2,
        n_inv_steps: int = 2,
        n_fwd_steps_2: int = 2,
        act_threshold: Optional[float] = None,
    ) -> Dict[str, object]:
        """
        Pilier 5 inference: Closed-Loop Bidirectional Cycle-Refinement.
        1. Pass 1 [FWD]: X -> Y_hat_1
        2. Pass   [INV]: Y_hat_1 -> X_hat_1, compute real input residual Delta_X = X - X_hat_1
           and cycle log-likelihood log P(X | Y_hat_1, rule)
        3. Pass 2 [FWD]: refine carry using Delta_X feedback -> Y_hat_2
        """
        bsz, h, w = input_grid.shape
        device = input_grid.device

        base_rule, task_sig, _ = self.encode_demos(
            demo_inputs,
            demo_outputs,
            demo_mask=demo_mask,
            use_task_bank=True,
        )
        demo_kv, demo_key_mask = self.encode_demo_spatial(
            demo_inputs,
            demo_outputs,
            demo_mask=demo_mask,
        )
        if base_rule is not None and puzzle_embeds is not None:
            p_add = puzzle_embeds.unsqueeze(0).expand(bsz, -1, -1) if puzzle_embeds.dim() == 2 else puzzle_embeds
            eff_puzzle = base_rule + p_add.to(dtype=base_rule.dtype)
        else:
            eff_puzzle = base_rule if base_rule is not None else puzzle_embeds

        y, z_grid = self.init_carry(bsz, h, w, device)
        logits_1: Optional[torch.Tensor] = None
        last_halt_prob = torch.zeros(bsz, device=device, dtype=torch.float32)
        steps_used = 0
        early_halted = False

        for _ in range(max(1, n_fwd_steps_1)):
            step_out, y, z_grid = self.forward_step(
                input_grid=input_grid,
                y=y,
                z_grid=z_grid,
                task_ids=task_ids,
                puzzle_embeds=eff_puzzle,
                direction=0,
                demo_kv=demo_kv,
                demo_key_mask=demo_key_mask,
            )
            logits_1 = step_out["logits"]
            steps_used += 1
            if step_out["halt_prob"] is not None:
                last_halt_prob = step_out["halt_prob"].float()
                if (
                    act_threshold is not None
                    and steps_used >= 2
                    and float(last_halt_prob.min().item()) > act_threshold
                ):
                    early_halted = True
                    break

        if not self.config.use_bidirectional or self.cycle_err_proj is None:
            logits_2 = logits_1
            if not early_halted:
                for _ in range(max(0, n_fwd_steps_2)):
                    step_out, y, z_grid = self.forward_step(
                        input_grid=input_grid,
                        y=y,
                        z_grid=z_grid,
                        task_ids=task_ids,
                        puzzle_embeds=eff_puzzle,
                        direction=0,
                        demo_kv=demo_kv,
                        demo_key_mask=demo_key_mask,
                    )
                    logits_2 = step_out["logits"]
                    steps_used += 1
                    if step_out["halt_prob"] is not None:
                        last_halt_prob = step_out["halt_prob"].float()
                        if (
                            act_threshold is not None
                            and steps_used >= 2
                            and float(last_halt_prob.min().item()) > act_threshold
                        ):
                            break
            return {
                "logits": logits_2,
                "logits_pass1": logits_1,
                "logits_inv": None,
                "cycle_ll": torch.zeros(bsz, device=device, dtype=torch.float32),
                "halt_prob": last_halt_prob,
                "steps_used": steps_used,
                "task_sig": task_sig,
            }

        # Inverse verification pass [INV]: Y_hat_1 -> X_hat
        y_pred_1 = logits_1.argmax(dim=-1)
        y_inv, z_inv = self.init_carry(bsz, h, w, device)
        logits_inv: Optional[torch.Tensor] = None
        for _ in range(max(1, n_inv_steps)):
            inv_out, y_inv, z_inv = self.forward_step(
                input_grid=y_pred_1,
                y=y_inv,
                z_grid=z_inv,
                task_ids=task_ids,
                puzzle_embeds=eff_puzzle,
                direction=1,
                demo_kv=demo_kv,
                demo_key_mask=demo_key_mask,
            )
            logits_inv = inv_out["logits"]

        # Input-space residual Delta_X = emb(X_true) - E[emb(X_hat)]
        x_true = self.token_embedding(input_grid.flatten(1, 2))
        x_probs = F.softmax(logits_inv.flatten(1, 2).float(), dim=-1).to(x_true.dtype)
        x_rec = x_probs @ self.token_embedding.weight.to(x_true.dtype)
        delta_x = x_true - x_rec

        log_p_inv = F.log_softmax(logits_inv.float(), dim=-1)
        cell_ll = log_p_inv.gather(-1, input_grid.unsqueeze(-1)).squeeze(-1)
        active = (input_grid < self.config.pad_token).float()
        active_sum = active.sum(dim=(1, 2))
        cycle_ll = torch.where(
            active_sum > 0,
            (cell_ll * active).sum(dim=(1, 2)) / active_sum.clamp_min(1.0),
            cell_ll.mean(dim=(1, 2)),
        )

        # Pass 2 [FWD]: refine using real input residual Delta_X
        logits_2 = logits_1
        if not early_halted:
            for k_idx in range(max(1, n_fwd_steps_2)):
                step_out, y, z_grid = self.forward_step(
                    input_grid=input_grid,
                    y=y,
                    z_grid=z_grid,
                    task_ids=task_ids,
                    puzzle_embeds=eff_puzzle,
                    direction=0,
                    cycle_feedback=delta_x if k_idx == 0 else None,
                    demo_kv=demo_kv,
                    demo_key_mask=demo_key_mask,
                )
                logits_2 = step_out["logits"]
                steps_used += 1
                if step_out["halt_prob"] is not None:
                    last_halt_prob = step_out["halt_prob"].float()
                    if (
                        act_threshold is not None
                        and steps_used >= 2
                        and float(last_halt_prob.min().item()) > act_threshold
                    ):
                        break

        return {
            "logits": logits_2,
            "logits_pass1": logits_1,
            "logits_inv": logits_inv,
            "cycle_ll": cycle_ll,
            "halt_prob": last_halt_prob,
            "steps_used": steps_used,
            "task_sig": task_sig,
        }
