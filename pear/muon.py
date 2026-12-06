"""
MuonAdamW Optimizer (Moonshot Kimi K2 Muon + AdamW hybrid) & ModelEMA.

Applies Newton-Schulz orthogonalized momentum updates to 2D hidden linear matrices
and standard AdamW to embeddings, norms, biases, heads, and mHC routing logits.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, Iterable, Iterator, List, Tuple

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Compute approximate orthogonalization G -> U V^T via 5 Newton-Schulz iterations
    in bfloat16 (Moonshot / Keller Jordan coefficients).
    """
    if G.ndim != 2:
        raise ValueError(f"Expected 2D tensor for Newton-Schulz, got shape {G.shape}")

    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()

    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.t()
    return X


class MuonAdamW(torch.optim.Optimizer):
    """
    Hybrid optimizer:
    - Parameter groups with `use_muon=True` use Nesterov momentum + Newton-Schulz
      orthogonalization + spectral scaling + decoupled weight decay.
    - Parameter groups with `use_muon=False` use standard AdamW.
    """

    def __init__(
        self,
        params: Iterable[Dict],
        muon_lr: float = 0.015,
        adam_lr: float = 5e-4,
        momentum: float = 0.95,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=adam_lr,
            muon_lr=muon_lr,
            adam_lr=adam_lr,
            momentum=momentum,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            use_muon=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = group.get("use_muon", False)
            wd = group["weight_decay"]

            if use_muon:
                lr = group.get("lr", group["muon_lr"])
                beta = group["momentum"]
                ns_steps = group["ns_steps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim != 2:
                        continue

                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(beta).add_(g)
                    # Nesterov lookahead
                    update = g.add(buf, alpha=beta)

                    orth = zeropower_via_newtonschulz5(update, steps=ns_steps).to(p.dtype)
                    scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
            else:
                lr = group.get("lr", group["adam_lr"])
                beta1, beta2 = group["betas"]
                eps = group["eps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]

                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)

                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def build_muon_optimizer(
    model: nn.Module,
    muon_lr: float = 0.015,
    adam_lr: float = 5e-4,
    weight_decay: float = 0.01,
) -> MuonAdamW:
    """Partition model parameters cleanly into Muon (2D hidden matrices) and AdamW groups."""
    muon_params: List[torch.nn.Parameter] = []
    adam_params: List[torch.nn.Parameter] = []

    excluded_tokens = ("embed", "lm_head", "halt_head", "h_res_logits", "norm")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if (
            param.ndim == 2
            and param.size(0) > 1
            and param.size(1) > 1
            and not any(tok in lname for tok in excluded_tokens)
        ):
            muon_params.append(param)
        else:
            adam_params.append(param)

    groups = []
    if muon_params:
        groups.append({"params": muon_params, "lr": muon_lr, "use_muon": True, "weight_decay": weight_decay})
    if adam_params:
        groups.append({"params": adam_params, "lr": adam_lr, "use_muon": False, "weight_decay": weight_decay})

    return MuonAdamW(groups, muon_lr=muon_lr, adam_lr=adam_lr, weight_decay=weight_decay)


def build_ttt_optimizer(
    model: nn.Module,
    extra_params: List[torch.nn.Parameter],
    optimizer_type: str = "muon",
    muon_lr: float = 5e-3,
    adam_lr: float = 1e-3,
    extra_lr: float = 5e-3,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """
    Build per-task Test-Time Training optimizer (`muon` or `adamw`) with
    dedicated learning rate for task-specific parameters (`puzzle_param`).
    """
    if optimizer_type == "adamw":
        groups = [
            {"params": list(model.parameters()), "lr": adam_lr, "weight_decay": weight_decay},
        ]
        if extra_params:
            groups.append({"params": extra_params, "lr": extra_lr, "weight_decay": 0.0})
        return torch.optim.AdamW(groups)

    muon_params: List[torch.nn.Parameter] = []
    adam_params: List[torch.nn.Parameter] = []
    excluded_tokens = ("embed", "lm_head", "halt_head", "h_res_logits", "norm")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if (
            param.ndim == 2
            and param.size(0) > 1
            and param.size(1) > 1
            and not any(tok in lname for tok in excluded_tokens)
        ):
            muon_params.append(param)
        else:
            adam_params.append(param)

    groups = []
    if muon_params:
        groups.append({"params": muon_params, "lr": muon_lr, "use_muon": True, "weight_decay": weight_decay})
    if adam_params:
        groups.append({"params": adam_params, "lr": adam_lr, "use_muon": False, "weight_decay": weight_decay})
    if extra_params:
        groups.append({"params": extra_params, "lr": extra_lr, "use_muon": False, "weight_decay": 0.0})

    return MuonAdamW(groups, muon_lr=muon_lr, adam_lr=adam_lr, weight_decay=weight_decay)


class ModelEMA:
    """
    Exponential Moving Average of model parameters for generalization and stability.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(d).add_(param.detach(), alpha=1.0 - d)

    def state_dict(self) -> Dict[str, object]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Dict[str, object], device: torch.device | str | None = None) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        loaded_shadow = state["shadow"]
        for k, v in loaded_shadow.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(device=self.shadow[k].device if device is None else device))

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        backup: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])
