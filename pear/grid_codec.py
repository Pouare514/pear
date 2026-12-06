"""
Unified 2D Grid Codec & Dihedral/Color Augmentations for NEXUS v2.

Guarantees identical grid encoding/decoding across pretraining, TTT, and eval,
with explicit border supervision and zero data leakage during decoding.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

MAX_GRID_SIZE: int = 30
NUM_COLORS: int = 10  # 0..9
PAD_TOKEN: int = 10
VOCAB_SIZE: int = 11  # 0..9 + PAD_TOKEN


def encode_grid(
    grid: Sequence[Sequence[int]],
    max_size: int = MAX_GRID_SIZE,
    offset_r: int = 0,
    offset_c: int = 0,
) -> torch.Tensor:
    """
    Encode a 2D ARC grid into a fixed [max_size, max_size] tensor placed at
    `(offset_r, offset_c)` (defaults to `(0, 0)`). Unused cells are filled with PAD_TOKEN (10).
    """
    r0 = max(0, min(int(offset_r), max_size - 1))
    c0 = max(0, min(int(offset_c), max_size - 1))
    h = min(len(grid), max_size - r0)
    w = min(len(grid[0]) if len(grid) > 0 else 0, max_size - c0)
    tensor = torch.full((max_size, max_size), PAD_TOKEN, dtype=torch.long)
    if h > 0 and w > 0:
        sub = torch.tensor([row[:w] for row in grid[:h]], dtype=torch.long)
        tensor[r0 : r0 + h, c0 : c0 + w] = sub.clamp(0, NUM_COLORS - 1)
    return tensor


def make_loss_weights(
    h: int,
    w: int,
    max_size: int = MAX_GRID_SIZE,
    border_weight: float = 0.5,
    far_pad_weight: float = 0.005,
    input_grid: Optional[torch.Tensor] = None,
    target_grid: Optional[torch.Tensor] = None,
    changed_weight: float = 1.0,
    offset_r: int = 0,
    offset_c: int = 0,
) -> torch.Tensor:
    """
    Create per-cell loss weights for [max_size, max_size] target grids placed at
    `(offset_r, offset_c)`.

    - Active cells `[r0:r0+h, c0:c0+w]` get weight 1.0 (or `changed_weight` where target != input).
    - Immediate border cells around the active rectangle get `border_weight` so the model
      learns exact output dimensions and position.
    - Remaining padding cells get `far_pad_weight`.
    """
    weights = torch.full((max_size, max_size), far_pad_weight, dtype=torch.float32)
    r0 = max(0, min(int(offset_r), max_size - 1))
    c0 = max(0, min(int(offset_c), max_size - 1))
    h_clamped = min(max(h, 0), max_size - r0)
    w_clamped = min(max(w, 0), max_size - c0)
    r1 = r0 + h_clamped
    c1 = c0 + w_clamped

    weights[r0:r1, c0:c1] = 1.0
    if changed_weight > 1.0 and input_grid is not None and target_grid is not None and h_clamped > 0 and w_clamped > 0:
        changed = (target_grid[r0:r1, c0:c1] != input_grid[r0:r1, c0:c1]).to(weights.device)
        weights[r0:r1, c0:c1] = torch.where(
            changed,
            torch.full((h_clamped, w_clamped), float(changed_weight), dtype=torch.float32),
            weights[r0:r1, c0:c1],
        )

    c_lo = max(0, c0 - 1)
    c_hi = min(c1 + 1, max_size)
    r_lo = max(0, r0 - 1)
    r_hi = min(r1 + 1, max_size)
    if r0 > 0:
        weights[r0 - 1, c_lo:c_hi] = border_weight
    if r1 < max_size:
        weights[r1, c_lo:c_hi] = border_weight
    if c0 > 0:
        weights[r_lo:r_hi, c0 - 1] = border_weight
    if c1 < max_size:
        weights[r_lo:r_hi, c1] = border_weight

    return weights


def decode_grid_with_box(
    pred: torch.Tensor,
    logits: Optional[torch.Tensor] = None,
    allow_offset: bool = False,
) -> Tuple[List[List[int]], Tuple[int, int, int, int]]:
    """
    Decode a [H_max, W_max] predicted token tensor into `(grid, (r0, c0, r1, c1))`
    WITHOUT reading ground-truth dimensions (zero data leakage).

    When `allow_offset=False` (default), finds the rectangle `[0:h, 0:w]` maximizing:
        2 * count(is_color in [:h, :w]) - h * w
    When `allow_offset=True` (VARC random canvas translation), finds the optimal
    translated rectangle `[r0:r1, c0:c1]` maximizing `2 * color_inside - area`.
    """
    pred_cpu = pred.detach().cpu()
    max_h, max_w = pred_cpu.shape
    is_color = (pred_cpu < NUM_COLORS).to(torch.int32)

    # 2D prefix sum [max_h + 1, max_w + 1]
    prefix = torch.zeros((max_h + 1, max_w + 1), dtype=torch.int32)
    prefix[1:, 1:] = is_color.cumsum(dim=0).cumsum(dim=1)

    if not allow_offset:
        hs = torch.arange(1, max_h + 1, dtype=torch.int32).unsqueeze(1)
        ws = torch.arange(1, max_w + 1, dtype=torch.int32).unsqueeze(0)
        scores = 2 * prefix[1:, 1:] - (hs * ws)
        flat_idx = int(scores.argmax().item())
        r0, c0 = 0, 0
        r1 = flat_idx // max_w + 1
        c1 = flat_idx % max_w + 1
    else:
        # Exact optimal rectangle search anchored to active row/col candidates (zero leakage)
        has_r = torch.nonzero(is_color.any(dim=1), as_tuple=False).flatten()
        has_c = torch.nonzero(is_color.any(dim=0), as_tuple=False).flatten()
        if has_r.numel() == 0 or has_c.numel() == 0:
            r0, c0, r1, c1 = 0, 0, 1, 1
        else:
            r_min = int(has_r[0].item())
            r_max = int(has_r[-1].item()) + 1
            c_min = int(has_c[0].item())
            c_max = int(has_c[-1].item()) + 1
            best_score = -10**9
            r0, c0, r1, c1 = r_min, c_min, r_max, c_max
            # Evaluate candidate top-left anchors around the active bbox using vectorized prefix sums
            r_starts = range(max(0, r_min), min(r_max, r_min + 4))
            c_starts = range(max(0, c_min), min(c_max, c_min + 4))
            for sr in r_starts:
                r_ends = torch.arange(sr + 1, r_max + 1, dtype=torch.int32).unsqueeze(1)
                for sc in c_starts:
                    c_ends = torch.arange(sc + 1, c_max + 1, dtype=torch.int32).unsqueeze(0)
                    cnt = (
                        prefix[sr + 1 : r_max + 1, sc + 1 : c_max + 1]
                        - prefix[sr : sr + 1, sc + 1 : c_max + 1]
                        - prefix[sr + 1 : r_max + 1, sc : sc + 1]
                        + prefix[sr, sc]
                    )
                    area = (r_ends - sr) * (c_ends - sc)
                    sc_mat = 2 * cnt - area
                    val = int(sc_mat.max().item())
                    if val > best_score:
                        best_score = val
                        fidx = int(sc_mat.argmax().item())
                        n_c = c_max - sc
                        r0, c0 = sr, sc
                        r1 = sr + 1 + fidx // n_c
                        c1 = sc + 1 + fidx % n_c

    cropped = pred_cpu[r0:r1, c0:c1].clone()

    # Replace any stray PAD_TOKEN inside the predicted rectangle with best color
    pad_mask = cropped >= NUM_COLORS
    if pad_mask.any():
        if logits is not None:
            color_logits = logits.detach().cpu()[r0:r1, c0:c1, :NUM_COLORS]
            best_colors = color_logits.argmax(dim=-1)
            cropped = torch.where(pad_mask, best_colors, cropped)
        else:
            cropped = torch.where(pad_mask, torch.zeros_like(cropped), cropped)

    return cropped.clamp(0, NUM_COLORS - 1).tolist(), (r0, c0, r1, c1)


def decode_grid(
    pred: torch.Tensor,
    logits: Optional[torch.Tensor] = None,
    allow_offset: bool = False,
) -> List[List[int]]:
    """
    Decode a [H_max, W_max] predicted token tensor into a 2D Python grid
    WITHOUT reading ground-truth dimensions (zero data leakage).
    """
    grid, _ = decode_grid_with_box(pred, logits=logits, allow_offset=allow_offset)
    return grid


def _apply_d4(grid: List[List[int]], d4_id: int) -> List[List[int]]:
    """Apply one of the 8 dihedral group D4 symmetries to a 2D list grid."""
    if d4_id == 0:  # identity
        return [row[:] for row in grid]
    if d4_id == 1:  # rot90 CW
        return [list(row) for row in zip(*grid[::-1])]
    if d4_id == 2:  # rot180
        return [row[::-1] for row in grid[::-1]]
    if d4_id == 3:  # rot270 CW
        return [list(row) for row in zip(*grid)][::-1]
    if d4_id == 4:  # flip horizontal
        return [row[::-1] for row in grid]
    if d4_id == 5:  # flip vertical
        return [row[:] for row in grid[::-1]]
    if d4_id == 6:  # transpose (main diagonal)
        return [list(row) for row in zip(*grid)]
    if d4_id == 7:  # anti-transpose (anti-diagonal)
        return [list(row) for row in zip(*grid[::-1])][::-1]
    raise ValueError(f"Invalid d4_id={d4_id}, expected 0..7")


_D4_INVERSES: Tuple[int, ...] = (0, 3, 2, 1, 4, 5, 6, 7)


def _apply_d4_tensor(t: torch.Tensor, d4_id: int) -> torch.Tensor:
    """Apply one of the 8 D4 symmetries to a [H, W, C] tensor."""
    if d4_id == 0:
        return t
    if d4_id == 1:
        return torch.rot90(t, k=-1, dims=(0, 1))
    if d4_id == 2:
        return torch.rot90(t, k=2, dims=(0, 1))
    if d4_id == 3:
        return torch.rot90(t, k=1, dims=(0, 1))
    if d4_id == 4:
        return torch.flip(t, dims=(1,))
    if d4_id == 5:
        return torch.flip(t, dims=(0,))
    if d4_id == 6:
        return t.transpose(0, 1)
    if d4_id == 7:
        return t.flip(0).transpose(0, 1).flip(0)
    raise ValueError(f"Invalid d4_id={d4_id}, expected 0..7")


@dataclass(frozen=True)
class GridTransform:
    """Reversible D4 spatial symmetry + color permutation."""

    d4_id: int = 0
    color_perm: Optional[Tuple[int, ...]] = None  # length 10 lookup table

    @classmethod
    def from_dict(cls, d4_id: int = 0, perm_dict: Optional[Dict[int, int]] = None) -> "GridTransform":
        if perm_dict is None:
            return cls(d4_id=d4_id, color_perm=None)
        table = tuple(perm_dict.get(c, c) for c in range(NUM_COLORS))
        return cls(d4_id=d4_id, color_perm=table)

    def apply(self, grid: Sequence[Sequence[int]]) -> List[List[int]]:
        out = _apply_d4([[int(c) for c in row] for row in grid], self.d4_id)
        if self.color_perm is not None:
            perm = self.color_perm
            out = [[perm[int(c)] for c in row] for row in out]
        return out

    def inverse(self, grid: Sequence[Sequence[int]]) -> List[List[int]]:
        out = [[int(c) for c in row] for row in grid]
        if self.color_perm is not None:
            inv = [0] * NUM_COLORS
            for src, dst in enumerate(self.color_perm):
                inv[dst] = src
            out = [[inv[int(c)] for c in row] for row in out]
        return _apply_d4(out, _D4_INVERSES[self.d4_id])

    def inverse_tensor(self, tensor_hwc: torch.Tensor) -> torch.Tensor:
        """Invert color permutation and D4 symmetry on a [H, W, C] logits/log-prob tensor."""
        out = tensor_hwc
        if self.color_perm is not None:
            idx = torch.tensor(self.color_perm, dtype=torch.long, device=out.device)
            out = out[..., idx]
        return _apply_d4_tensor(out, _D4_INVERSES[self.d4_id]).contiguous()

    def apply_task(self, task: Dict) -> Dict:
        """Apply transform consistently to all train and test grids of an ARC task."""
        new_train = [
            {"input": self.apply(ex["input"]), "output": self.apply(ex["output"])}
            for ex in task["train"]
        ]
        new_test = []
        for ex in task.get("test", []):
            item = {"input": self.apply(ex["input"])}
            if "output" in ex and ex["output"] is not None:
                item["output"] = self.apply(ex["output"])
            new_test.append(item)
        return {"train": new_train, "test": new_test}


def random_color_permutation(
    rng: Optional[random.Random] = None,
    permute_bg: bool = False,
) -> Tuple[int, ...]:
    """Generate a random color permutation (keeps 0 fixed unless permute_bg=True)."""
    r = rng if rng is not None else random
    if permute_bg:
        colors = list(range(NUM_COLORS))
        r.shuffle(colors)
        return tuple(colors)
    fg = list(range(1, NUM_COLORS))
    r.shuffle(fg)
    return (0, *fg)


def sample_random_transform(
    rng: Optional[random.Random] = None,
    use_color_perm: bool = True,
    color_perm_prob: float = 0.7,
    permute_bg: bool = False,
) -> GridTransform:
    """Sample a random reversible D4 + color permutation transform."""
    r = rng if rng is not None else random
    d4_id = r.randint(0, 7)
    perm = None
    if use_color_perm and r.random() < color_perm_prob:
        perm = random_color_permutation(r, permute_bg=permute_bg)
    return GridTransform(d4_id=d4_id, color_perm=perm)


def all_d4_transforms() -> List[GridTransform]:
    """Return the 8 pure spatial D4 transforms (no color permutation)."""
    return [GridTransform(d4_id=i, color_perm=None) for i in range(8)]
