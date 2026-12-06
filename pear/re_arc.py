"""
ARC Dataset Loader & Procedural Synthetic ARC Generator (RE-ARC style).

Provides:
- `load_arc_tasks`: unified loader for ARC-AGI-1, ARC-AGI-2, ConceptARC, or RE-ARC JSON folders.
- `ProceduralARCGenerator`: 20 parameterized task families for unlimited synthetic pretraining.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from pear.grid_codec import MAX_GRID_SIZE, NUM_COLORS, _apply_d4


def load_arc_tasks(data_dir: str | Path, split: str = "training") -> Dict[str, Dict]:
    """Load ARC JSON tasks from standard or direct directory layouts."""
    root = Path(data_dir)
    candidates = [
        root / "data" / split,
        root / split,
        root,
    ]
    split_dir: Optional[Path] = None
    for cand in candidates:
        if cand.exists() and any(cand.glob("*.json")):
            split_dir = cand
            break

    if split_dir is None:
        raise FileNotFoundError(
            f"Could not find ARC JSON tasks for split='{split}' under '{root}'. Tried: {candidates}"
        )

    tasks: Dict[str, Dict] = {}
    for json_path in sorted(split_dir.glob("*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            tasks[json_path.stem] = json.load(f)
    return tasks


def _empty_grid(h: int, w: int, fill: int = 0) -> List[List[int]]:
    return [[fill for _ in range(w)] for _ in range(h)]


def _rand_colors(rng: random.Random, k: int, exclude: Tuple[int, ...] = (0,)) -> List[int]:
    pool = [c for c in range(NUM_COLORS) if c not in exclude]
    return rng.sample(pool, k)


def _place_random_rects(
    rng: random.Random,
    h: int,
    w: int,
    n_objs: int,
    colors: List[int],
    min_sz: int = 1,
    max_sz: int = 3,
) -> List[List[int]]:
    g = _empty_grid(h, w, 0)
    for _ in range(n_objs):
        oh = rng.randint(min_sz, min(max_sz, h))
        ow = rng.randint(min_sz, min(max_sz, w))
        r0 = rng.randint(0, h - oh)
        c0 = rng.randint(0, w - ow)
        col = rng.choice(colors)
        for r in range(r0, r0 + oh):
            for c in range(c0, c0 + ow):
                g[r][c] = col
    return g


def _random_sparse_grid(rng: random.Random, h: int, w: int, colors: List[int], p: float = 0.3) -> List[List[int]]:
    g = _empty_grid(h, w, 0)
    for r in range(h):
        for c in range(w):
            if rng.random() < p:
                g[r][c] = rng.choice(colors)
    # Guarantee at least one non-zero cell
    if all(v == 0 for row in g for v in row):
        g[rng.randrange(h)][rng.randrange(w)] = rng.choice(colors)
    return g


class ProceduralARCGenerator:
    """
    Fast procedural ARC task generator with 24 parameterized rule families
    (20 atomic + 4 multi-step compositional).
    Generates valid tasks with 3-4 train pairs and 1 test pair.
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.families: List[Tuple[str, Callable[[], Dict]]] = [
            ("d4_symmetry", self._fam_d4_symmetry),
            ("upscale_tile", self._fam_upscale),
            ("grid_tiling", self._fam_tiling),
            ("crop_nonzero", self._fam_crop_nonzero),
            ("color_swap", self._fam_color_swap),
            ("recolor_by_most_frequent", self._fam_recolor_dominant),
            ("fill_hollow_rect", self._fam_fill_hollow_rect),
            ("gravity_direction", self._fam_gravity),
            ("translate_objects", self._fam_translate),
            ("mirror_complete_h", self._fam_mirror_complete_h),
            ("mirror_complete_v", self._fam_mirror_complete_v),
            ("outline_objects", self._fam_outline_objects),
            ("connect_same_color_dots", self._fam_connect_dots),
            ("divider_boolean_overlay", self._fam_divider_overlay),
            ("odd_subgrid_select", self._fam_odd_subgrid),
            ("ray_extend_cardinal", self._fam_ray_extend),
            ("color_histogram_bars", self._fam_color_histogram),
            ("checkerboard_mask", self._fam_checkerboard_mask),
            ("diagonal_stripe_fill", self._fam_diagonal_stripe),
            ("keep_largest_component", self._fam_keep_largest_rect),
            ("comp_gravity_then_d4", self._fam_comp_gravity_then_d4),
            ("comp_crop_then_upscale", self._fam_comp_crop_then_upscale),
            ("comp_fill_hollow_then_recolor", self._fam_comp_fill_hollow_then_recolor),
            ("comp_outline_then_mirror", self._fam_comp_outline_then_mirror),
        ]

    @property
    def num_families(self) -> int:
        return len(self.families)

    def sample_task(self, family_idx: Optional[int] = None) -> Tuple[Dict, str]:
        if family_idx is None:
            family_idx = self.rng.randrange(len(self.families))
        name, fn = self.families[family_idx % len(self.families)]
        task = fn()
        return task, name

    def _make_pairs(self, n_train: int, pair_fn: Callable[[], Tuple[List[List[int]], List[List[int]]]]) -> Dict:
        train = []
        for _ in range(n_train):
            inp, out = pair_fn()
            train.append({"input": inp, "output": out})
        t_in, t_out = pair_fn()
        return {"train": train, "test": [{"input": t_in, "output": t_out}]}

    # 1. D4 symmetry
    def _fam_d4_symmetry(self) -> Dict:
        d4 = self.rng.randint(1, 7)
        colors = _rand_colors(self.rng, self.rng.randint(2, 4))

        def pair():
            h = self.rng.randint(4, 10)
            w = self.rng.randint(4, 10)
            inp = _random_sparse_grid(self.rng, h, w, colors, 0.35)
            return inp, _apply_d4(inp, d4)

        return self._make_pairs(self.rng.randint(3, 4), pair)

    # 2. Upscale 2x or 3x
    def _fam_upscale(self) -> Dict:
        scale = self.rng.choice([2, 3])
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(2, 5)
            w = self.rng.randint(2, 5)
            inp = _random_sparse_grid(self.rng, h, w, colors, 0.5)
            out = []
            for row in inp:
                expanded = [c for c in row for _ in range(scale)]
                for _ in range(scale):
                    out.append(expanded[:])
            return inp, out

        return self._make_pairs(3, pair)

    # 3. 2x2 or 3x3 tiling (with alternating flip)
    def _fam_tiling(self) -> Dict:
        rep = self.rng.choice([2, 3])
        alt_flip = self.rng.random() < 0.5
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(2, 5)
            w = self.rng.randint(2, 5)
            inp = _random_sparse_grid(self.rng, h, w, colors, 0.5)
            out = []
            for br in range(rep):
                for r in range(h):
                    row = []
                    for bc in range(rep):
                        src = inp[h - 1 - r if (alt_flip and br % 2 == 1) else r]
                        row.extend(src[::-1] if (alt_flip and bc % 2 == 1) else src)
                    out.append(row)
            return inp, out

        return self._make_pairs(3, pair)

    # 4. Crop bounding box of non-zero content
    def _fam_crop_nonzero(self) -> Dict:
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(7, 14)
            w = self.rng.randint(7, 14)
            oh = self.rng.randint(2, 5)
            ow = self.rng.randint(2, 5)
            r0 = self.rng.randint(1, h - oh - 1)
            c0 = self.rng.randint(1, w - ow - 1)
            sub = _random_sparse_grid(self.rng, oh, ow, colors, 0.65)
            # Ensure bounding box is tight
            sub[0][0] = colors[0]
            sub[-1][-1] = colors[-1]
            inp = _empty_grid(h, w, 0)
            for r in range(oh):
                for c in range(ow):
                    inp[r0 + r][c0 + c] = sub[r][c]
            return inp, sub

        return self._make_pairs(3, pair)

    # 5. Deterministic color swap / remapping
    def _fam_color_swap(self) -> Dict:
        c1, c2, c3 = _rand_colors(self.rng, 3)
        mapping = {0: 0, c1: c2, c2: c3, c3: c1}

        def pair():
            h = self.rng.randint(4, 9)
            w = self.rng.randint(4, 9)
            inp = _random_sparse_grid(self.rng, h, w, [c1, c2, c3], 0.45)
            out = [[mapping.get(v, v) for v in row] for row in inp]
            return inp, out

        return self._make_pairs(3, pair)

    # 6. Recolor non-zero pixels to the most frequent non-zero color in input
    def _fam_recolor_dominant(self) -> Dict:
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(5, 9)
            w = self.rng.randint(5, 9)
            dom = self.rng.choice(colors)
            others = [c for c in colors if c != dom]
            inp = _empty_grid(h, w, 0)
            # Place more of dom than others
            cells = [(r, c) for r in range(h) for c in range(w)]
            self.rng.shuffle(cells)
            n_dom = self.rng.randint(5, 8)
            n_oth = self.rng.randint(2, 4)
            for r, c in cells[:n_dom]:
                inp[r][c] = dom
            for r, c in cells[n_dom:n_dom + n_oth]:
                inp[r][c] = self.rng.choice(others)
            out = [[dom if v != 0 else 0 for v in row] for row in inp]
            return inp, out

        return self._make_pairs(3, pair)

    # 7. Fill interior of hollow rectangles
    def _fam_fill_hollow_rect(self) -> Dict:
        frame_c, fill_c = _rand_colors(self.rng, 2)

        def pair():
            h = self.rng.randint(7, 12)
            w = self.rng.randint(7, 12)
            inp = _empty_grid(h, w, 0)
            out = _empty_grid(h, w, 0)
            rh = self.rng.randint(3, min(6, h))
            rw = self.rng.randint(3, min(6, w))
            r0 = self.rng.randint(0, h - rh)
            c0 = self.rng.randint(0, w - rw)
            for r in range(r0, r0 + rh):
                for c in range(c0, c0 + rw):
                    if r in (r0, r0 + rh - 1) or c in (c0, c0 + rw - 1):
                        inp[r][c] = frame_c
                        out[r][c] = frame_c
                    else:
                        out[r][c] = fill_c
            return inp, out

        return self._make_pairs(3, pair)

    # 8. Gravity in a fixed cardinal direction (0:down, 1:up, 2:left, 3:right)
    def _fam_gravity(self) -> Dict:
        direction = self.rng.randint(0, 3)
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(5, 9)
            w = self.rng.randint(5, 9)
            inp = _random_sparse_grid(self.rng, h, w, colors, 0.35)
            out = _empty_grid(h, w, 0)
            if direction == 0:  # down
                for c in range(w):
                    vals = [inp[r][c] for r in range(h) if inp[r][c] != 0]
                    for idx, v in enumerate(reversed(vals)):
                        out[h - 1 - idx][c] = v
            elif direction == 1:  # up
                for c in range(w):
                    vals = [inp[r][c] for r in range(h) if inp[r][c] != 0]
                    for idx, v in enumerate(vals):
                        out[idx][c] = v
            elif direction == 2:  # left
                for r in range(h):
                    vals = [inp[r][c] for c in range(w) if inp[r][c] != 0]
                    for idx, v in enumerate(vals):
                        out[r][idx] = v
            else:  # right
                for r in range(h):
                    vals = [inp[r][c] for c in range(w) if inp[r][c] != 0]
                    for idx, v in enumerate(reversed(vals)):
                        out[r][w - 1 - idx] = v
            return inp, out

        return self._make_pairs(3, pair)

    # 9. Translate all pixels by fixed (dr, dc)
    def _fam_translate(self) -> Dict:
        dr = self.rng.choice([-2, -1, 1, 2])
        dc = self.rng.choice([-2, -1, 1, 2])
        colors = _rand_colors(self.rng, 2)

        def pair():
            h = self.rng.randint(7, 11)
            w = self.rng.randint(7, 11)
            inp = _empty_grid(h, w, 0)
            out = _empty_grid(h, w, 0)
            for _ in range(self.rng.randint(3, 6)):
                r = self.rng.randint(2, h - 3)
                c = self.rng.randint(2, w - 3)
                col = self.rng.choice(colors)
                inp[r][c] = col
                out[r + dr][c + dc] = col
            return inp, out

        return self._make_pairs(3, pair)

    # 10. Horizontal mirror completion (left -> right)
    def _fam_mirror_complete_h(self) -> Dict:
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(4, 8)
            half_w = self.rng.randint(3, 5)
            w = half_w * 2
            inp = _empty_grid(h, w, 0)
            out = _empty_grid(h, w, 0)
            for r in range(h):
                for c in range(half_w):
                    v = self.rng.choice(colors) if self.rng.random() < 0.45 else 0
                    inp[r][c] = v
                    out[r][c] = v
                    out[r][w - 1 - c] = v
            return inp, out

        return self._make_pairs(3, pair)

    # 11. Vertical mirror completion (top -> bottom)
    def _fam_mirror_complete_v(self) -> Dict:
        colors = _rand_colors(self.rng, 3)

        def pair():
            half_h = self.rng.randint(3, 5)
            h = half_h * 2
            w = self.rng.randint(4, 8)
            inp = _empty_grid(h, w, 0)
            out = _empty_grid(h, w, 0)
            for r in range(half_h):
                for c in range(w):
                    v = self.rng.choice(colors) if self.rng.random() < 0.45 else 0
                    inp[r][c] = v
                    out[r][c] = v
                    out[h - 1 - r][c] = v
            return inp, out

        return self._make_pairs(3, pair)

    # 12. 1-pixel border outline around foreground pixels
    def _fam_outline_objects(self) -> Dict:
        obj_c, border_c = _rand_colors(self.rng, 2)

        def pair():
            h = self.rng.randint(6, 10)
            w = self.rng.randint(6, 10)
            inp = _empty_grid(h, w, 0)
            for _ in range(self.rng.randint(1, 2)):
                oh = self.rng.randint(2, 3)
                ow = self.rng.randint(2, 3)
                r0 = self.rng.randint(1, h - oh - 1)
                c0 = self.rng.randint(1, w - ow - 1)
                for r in range(r0, r0 + oh):
                    for c in range(c0, c0 + ow):
                        inp[r][c] = obj_c
            out = [row[:] for row in inp]
            for r in range(h):
                for c in range(w):
                    if inp[r][c] == 0:
                        has_nbr = any(
                            0 <= r + dr < h and 0 <= c + dc < w and inp[r + dr][c + dc] == obj_c
                            for dr in (-1, 0, 1)
                            for dc in (-1, 0, 1)
                            if (dr, dc) != (0, 0)
                        )
                        if has_nbr:
                            out[r][c] = border_c
            return inp, out

        return self._make_pairs(3, pair)

    # 13. Connect pairs of same-color dots aligned on same row/col
    def _fam_connect_dots(self) -> Dict:
        colors = _rand_colors(self.rng, 2)

        def pair():
            h = self.rng.randint(6, 10)
            w = self.rng.randint(6, 10)
            inp = _empty_grid(h, w, 0)
            out = _empty_grid(h, w, 0)
            rows_used = self.rng.sample(range(h), 2)
            for r, col in zip(rows_used, colors):
                c1, c2 = sorted(self.rng.sample(range(w), 2))
                inp[r][c1] = col
                inp[r][c2] = col
                for c in range(c1, c2 + 1):
                    out[r][c] = col
            return inp, out

        return self._make_pairs(3, pair)

    # 14. Divider line separating two subgrids -> OR/XOR overlay
    def _fam_divider_overlay(self) -> Dict:
        sep_c, fg_c, out_c = _rand_colors(self.rng, 3)
        mode = self.rng.choice(["or", "xor", "and"])

        def pair():
            h = self.rng.randint(3, 6)
            sw = self.rng.randint(3, 6)
            w = sw * 2 + 1
            inp = _empty_grid(h, w, 0)
            out = _empty_grid(h, sw, 0)
            for r in range(h):
                inp[r][sw] = sep_c
                for c in range(sw):
                    a = 1 if self.rng.random() < 0.4 else 0
                    b = 1 if self.rng.random() < 0.4 else 0
                    inp[r][c] = fg_c if a else 0
                    inp[r][sw + 1 + c] = fg_c if b else 0
                    keep = (a | b) if mode == "or" else ((a ^ b) if mode == "xor" else (a & b))
                    out[r][c] = out_c if keep else 0
            return inp, out

        return self._make_pairs(4, pair)

    # 15. Select the odd-one-out quadrant (3 identical, 1 different)
    def _fam_odd_subgrid(self) -> Dict:
        sep_c, c1, c2 = _rand_colors(self.rng, 3)

        def pair():
            s = self.rng.randint(3, 4)
            base = _random_sparse_grid(self.rng, s, s, [c1, c2], 0.5)
            odd = [row[:] for row in base]
            rr, cc = self.rng.randrange(s), self.rng.randrange(s)
            odd[rr][cc] = c2 if odd[rr][cc] != c2 else c1
            odd_idx = self.rng.randrange(4)
            H = s * 2 + 1
            inp = _empty_grid(H, H, sep_c)
            coords = [(0, 0), (0, s + 1), (s + 1, 0), (s + 1, s + 1)]
            for idx, (r0, c0) in enumerate(coords):
                patch = odd if idx == odd_idx else base
                for r in range(s):
                    for c in range(s):
                        inp[r0 + r][c0 + c] = patch[r][c]
            return inp, odd

        return self._make_pairs(3, pair)

    # 16. Extend rays rightward from isolated pixels
    def _fam_ray_extend(self) -> Dict:
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(5, 9)
            w = self.rng.randint(6, 10)
            inp = _empty_grid(h, w, 0)
            out = _empty_grid(h, w, 0)
            rows = self.rng.sample(range(h), self.rng.randint(2, min(4, h)))
            for r in rows:
                c0 = self.rng.randint(0, w - 2)
                col = self.rng.choice(colors)
                inp[r][c0] = col
                for c in range(c0, w):
                    out[r][c] = col
            return inp, out

        return self._make_pairs(3, pair)

    # 17. Color frequency summary bars (1 row per color present in sorted order)
    def _fam_color_histogram(self) -> Dict:
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(4, 6)
            w = self.rng.randint(4, 6)
            inp = _empty_grid(h, w, 0)
            counts: Dict[int, int] = {}
            for c_idx, col in enumerate(colors):
                n = self.rng.randint(1, 4)
                counts[col] = n
            cells = [(r, c) for r in range(h) for c in range(w)]
            self.rng.shuffle(cells)
            idx = 0
            for col, n in counts.items():
                for _ in range(n):
                    r, c = cells[idx]
                    inp[r][c] = col
                    idx += 1
            max_cnt = max(counts.values())
            out = _empty_grid(len(colors), max_cnt, 0)
            for row_i, col in enumerate(sorted(counts.keys())):
                for j in range(counts[col]):
                    out[row_i][j] = col
            return inp, out

        return self._make_pairs(3, pair)

    # 18. Replace non-zero pixels with checkerboard of 2 colors
    def _fam_checkerboard_mask(self) -> Dict:
        in_c, c_even, c_odd = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(5, 9)
            w = self.rng.randint(5, 9)
            inp = _place_random_rects(self.rng, h, w, 2, [in_c], 2, 4)
            out = _empty_grid(h, w, 0)
            for r in range(h):
                for c in range(w):
                    if inp[r][c] != 0:
                        out[r][c] = c_even if (r + c) % 2 == 0 else c_odd
            return inp, out

        return self._make_pairs(3, pair)

    # 19. Diagonal stripes matching top-left seed pattern
    def _fam_diagonal_stripe(self) -> Dict:
        colors = _rand_colors(self.rng, 3)

        def pair():
            n = self.rng.randint(5, 9)
            period = self.rng.randint(2, 3)
            pat = [self.rng.choice(colors) for _ in range(period)]
            inp = _empty_grid(n, n, 0)
            for i in range(period):
                inp[0][i] = pat[i]
            out = [[pat[(r + c) % period] for c in range(n)] for r in range(n)]
            return inp, out

        return self._make_pairs(3, pair)

    # 20. Keep only the largest disjoint rectangle
    def _fam_keep_largest_rect(self) -> Dict:
        c_big, c_small = _rand_colors(self.rng, 2)

        def pair():
            h = self.rng.randint(9, 13)
            w = self.rng.randint(9, 13)
            inp = _empty_grid(h, w, 0)
            out = _empty_grid(h, w, 0)
            # Big rect in top-left region
            bh, bw = self.rng.randint(3, 4), self.rng.randint(3, 4)
            r0 = self.rng.randint(0, 1)
            c0 = self.rng.randint(0, 1)
            for r in range(r0, r0 + bh):
                for c in range(c0, c0 + bw):
                    inp[r][c] = c_big
                    out[r][c] = c_big
            # Disjoint small 1x2 rect in bottom-right region
            sr = self.rng.randint(r0 + bh + 1, h - 1)
            sc = self.rng.randint(c0 + bw + 1, w - 2)
            inp[sr][sc] = c_small
            inp[sr][sc + 1] = c_small
            return inp, out

        return self._make_pairs(3, pair)

    # 21. Compositional: Gravity then D4 symmetry
    def _fam_comp_gravity_then_d4(self) -> Dict:
        direction = self.rng.randint(0, 3)
        d4 = self.rng.randint(1, 7)
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(5, 9)
            w = self.rng.randint(5, 9)
            inp = _random_sparse_grid(self.rng, h, w, colors, 0.35)
            mid = _empty_grid(h, w, 0)
            if direction == 0:
                for c in range(w):
                    vals = [inp[r][c] for r in range(h) if inp[r][c] != 0]
                    for idx, v in enumerate(reversed(vals)):
                        mid[h - 1 - idx][c] = v
            elif direction == 1:
                for c in range(w):
                    vals = [inp[r][c] for r in range(h) if inp[r][c] != 0]
                    for idx, v in enumerate(vals):
                        mid[idx][c] = v
            elif direction == 2:
                for r in range(h):
                    vals = [inp[r][c] for c in range(w) if inp[r][c] != 0]
                    for idx, v in enumerate(vals):
                        mid[r][idx] = v
            else:
                for r in range(h):
                    vals = [inp[r][c] for c in range(w) if inp[r][c] != 0]
                    for idx, v in enumerate(reversed(vals)):
                        mid[r][w - 1 - idx] = v
            return inp, _apply_d4(mid, d4)

        return self._make_pairs(4, pair)

    # 22. Compositional: Crop non-zero bounding box then 2x upscale
    def _fam_comp_crop_then_upscale(self) -> Dict:
        colors = _rand_colors(self.rng, 3)

        def pair():
            h = self.rng.randint(7, 12)
            w = self.rng.randint(7, 12)
            oh = self.rng.randint(2, 4)
            ow = self.rng.randint(2, 4)
            r0 = self.rng.randint(1, h - oh - 1)
            c0 = self.rng.randint(1, w - ow - 1)
            sub = _random_sparse_grid(self.rng, oh, ow, colors, 0.6)
            sub[0][0] = colors[0]
            sub[-1][-1] = colors[-1]
            inp = _empty_grid(h, w, 0)
            for r in range(oh):
                for c in range(ow):
                    inp[r0 + r][c0 + c] = sub[r][c]
            out = []
            for row in sub:
                exp_row = [c for c in row for _ in range(2)]
                out.append(exp_row[:])
                out.append(exp_row[:])
            return inp, out

        return self._make_pairs(3, pair)

    # 23. Compositional: Fill hollow rectangle interior then swap frame & fill colors
    def _fam_comp_fill_hollow_then_recolor(self) -> Dict:
        frame_c, fill_c = _rand_colors(self.rng, 2)

        def pair():
            h = self.rng.randint(7, 11)
            w = self.rng.randint(7, 11)
            inp = _empty_grid(h, w, 0)
            out = _empty_grid(h, w, 0)
            rh = self.rng.randint(3, min(6, h))
            rw = self.rng.randint(3, min(6, w))
            r0 = self.rng.randint(0, h - rh)
            c0 = self.rng.randint(0, w - rw)
            for r in range(r0, r0 + rh):
                for c in range(c0, c0 + rw):
                    if r in (r0, r0 + rh - 1) or c in (c0, c0 + rw - 1):
                        inp[r][c] = frame_c
                        out[r][c] = fill_c
                    else:
                        out[r][c] = frame_c
            return inp, out

        return self._make_pairs(3, pair)

    # 24. Compositional: Outline objects on left half then horizontal mirror completion
    def _fam_comp_outline_then_mirror(self) -> Dict:
        obj_c, border_c = _rand_colors(self.rng, 2)

        def pair():
            h = self.rng.randint(5, 8)
            half_w = self.rng.randint(5, 7)
            w = half_w * 2
            inp = _empty_grid(h, w, 0)
            oh = self.rng.randint(1, 2)
            ow = self.rng.randint(1, 2)
            r0 = self.rng.randint(1, h - oh - 1)
            c0 = self.rng.randint(1, half_w - ow - 1)
            for r in range(r0, r0 + oh):
                for c in range(c0, c0 + ow):
                    inp[r][c] = obj_c

            out = _empty_grid(h, w, 0)
            for r in range(h):
                for c in range(half_w):
                    if inp[r][c] == obj_c:
                        val = obj_c
                    else:
                        has_nbr = any(
                            0 <= r + dr < h and 0 <= c + dc < half_w and inp[r + dr][c + dc] == obj_c
                            for dr in (-1, 0, 1)
                            for dc in (-1, 0, 1)
                            if (dr, dc) != (0, 0)
                        )
                        val = border_c if has_nbr else 0
                    out[r][c] = val
                    out[r][w - 1 - c] = val
            return inp, out

        return self._make_pairs(3, pair)


def _pair_sig(pair: Dict) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...]]:
    return (
        tuple(tuple(int(v) for v in row) for row in pair["input"]),
        tuple(tuple(int(v) for v in row) for row in pair["output"]),
    )


def _clean_grid(grid: object, max_size: int = MAX_GRID_SIZE) -> Optional[List[List[int]]]:
    """Validate and coerce a raw JSON 2D grid into clean rectangular `int` values in `0..9`."""
    if not isinstance(grid, list) or not grid or len(grid) > max_size:
        return None
    if not isinstance(grid[0], list) or not grid[0] or len(grid[0]) > max_size:
        return None
    w = len(grid[0])
    out: List[List[int]] = []
    for row in grid:
        if not isinstance(row, list) or len(row) != w:
            return None
        clean_row: List[int] = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            iv = int(v)
            if iv != v or iv < 0 or iv > 9:
                return None
            clean_row.append(iv)
        out.append(clean_row)
    return out


def _valid_pair(pair: Dict, max_size: int = MAX_GRID_SIZE) -> bool:
    inp = _clean_grid(pair.get("input"), max_size=max_size)
    out = _clean_grid(pair.get("output"), max_size=max_size)
    if inp is None or out is None:
        return False
    pair["input"] = inp
    pair["output"] = out
    return True


def load_extra_arc_datasets(
    data_dir: str | Path,
    eval_exclude_tasks: Optional[Dict[str, Dict]] = None,
    max_re_arc_pairs: int = 200,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load ConceptARC and RE-ARC auxiliary training datasets under `<data_dir>/extra/`
    with strict zero-leakage filtering against evaluation tasks.

    Returns:
        `(concept_tasks, re_arc_tasks)` where `concept_tasks` are standard `{"train", "test"}`
        dicts and `re_arc_tasks` are `{"id", "pairs"}` pools for dynamic episode sampling.
    """
    root = Path(data_dir)
    extra_root = root / "extra"
    if not extra_root.exists():
        return [], []

    if eval_exclude_tasks is None:
        try:
            eval_exclude_tasks = load_arc_tasks(root, split="evaluation")
        except FileNotFoundError:
            eval_exclude_tasks = {}

    eval_ids = set(eval_exclude_tasks.keys())
    eval_pair_sigs = set()
    for task in eval_exclude_tasks.values():
        for pair in task.get("train", []) + task.get("test", []):
            if "input" in pair and "output" in pair:
                eval_pair_sigs.add(_pair_sig(pair))

    concept_tasks: List[Dict] = []
    concept_corpus = extra_root / "concept_arc" / "corpus"
    if concept_corpus.exists():
        for json_path in sorted(concept_corpus.rglob("*.json")):
            if json_path.stem in eval_ids:
                continue
            with open(json_path, "r", encoding="utf-8") as f:
                task = json.load(f)
            train_p = [p for p in task.get("train", []) if _valid_pair(p)]
            test_p = [p for p in task.get("test", []) if _valid_pair(p)]
            all_p = train_p + test_p
            if len(all_p) < 2:
                continue
            if any(_pair_sig(p) in eval_pair_sigs for p in all_p):
                continue
            concept_tasks.append({"train": train_p, "test": test_p})

    re_arc_tasks: List[Dict] = []
    re_arc_candidates = [
        extra_root / "re_arc" / "raw" / "re_arc" / "tasks",
        extra_root / "re_arc" / "tasks",
    ]
    re_arc_dir = next((d for d in re_arc_candidates if d.exists()), None)
    if re_arc_dir is not None:
        for json_path in sorted(re_arc_dir.glob("*.json")):
            if json_path.stem in eval_ids:
                continue
            with open(json_path, "r", encoding="utf-8") as f:
                raw_pairs = json.load(f)
            if not isinstance(raw_pairs, list):
                continue
            valid_pairs: List[Dict] = []
            for p in raw_pairs:
                if _valid_pair(p) and _pair_sig(p) not in eval_pair_sigs:
                    valid_pairs.append(p)
                    if len(valid_pairs) >= max_re_arc_pairs:
                        break
            if len(valid_pairs) >= 4:
                re_arc_tasks.append({"id": json_path.stem, "pairs": valid_pairs})

    return concept_tasks, re_arc_tasks


def load_barc_datasets(
    data_dir: str | Path,
    eval_exclude_tasks: Optional[Dict[str, Dict]] = None,
    max_tasks: int = 30000,
) -> List[Dict]:
    """
    Load BARC / ARC-Heavy synthetic tasks from `<data_dir>/extra/barc/*.jsonl`
    (or `*.json`) with strict zero-leakage filtering against evaluation tasks.
    Supports both `{"train": [...], "test": [...]}` and `{"examples": [[in, out], ...]}` schemas.
    """
    root = Path(data_dir)
    barc_dir = root / "extra" / "barc"
    if not barc_dir.exists():
        return []

    if eval_exclude_tasks is None:
        try:
            eval_exclude_tasks = load_arc_tasks(root, split="evaluation")
        except FileNotFoundError:
            eval_exclude_tasks = {}

    eval_ids = set(eval_exclude_tasks.keys())
    eval_pair_sigs = set()
    for task in eval_exclude_tasks.values():
        for pair in task.get("train", []) + task.get("test", []):
            if "input" in pair and "output" in pair:
                eval_pair_sigs.add(_pair_sig(pair))

    def _parse_task(obj: Dict) -> Optional[Dict]:
        if not isinstance(obj, dict):
            return None
        fname = str(obj.get("file_name", ""))
        if fname and Path(fname).stem in eval_ids:
            return None
        if "train" in obj:
            train_p = [p for p in obj.get("train", []) if _valid_pair(p)]
            test_p = [p for p in obj.get("test", []) if _valid_pair(p)]
            all_p = train_p + test_p
        elif "examples" in obj and isinstance(obj["examples"], list):
            raw_ex = obj["examples"]
            parsed = []
            for item in raw_ex:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    p = {"input": item[0], "output": item[1]}
                    if _valid_pair(p):
                        parsed.append(p)
                elif isinstance(item, dict) and _valid_pair(item):
                    parsed.append(item)
            if len(parsed) < 3:
                return None
            train_p = parsed[:-1]
            test_p = [parsed[-1]]
            all_p = parsed
        else:
            return None
        if len(all_p) < 3:
            return None
        if any(_pair_sig(p) in eval_pair_sigs for p in all_p):
            return None
        return {"train": train_p[:5], "test": test_p[:2]}

    barc_tasks: List[Dict] = []
    for path in sorted(barc_dir.rglob("*.jsonl")):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                parsed = _parse_task(obj)
                if parsed is not None:
                    barc_tasks.append(parsed)
                    if len(barc_tasks) >= max_tasks:
                        return barc_tasks

    for path in sorted(barc_dir.rglob("*.json")):
        if path.stem in eval_ids:
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            continue
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            parsed = _parse_task(item)
            if parsed is not None:
                barc_tasks.append(parsed)
                if len(barc_tasks) >= max_tasks:
                    return barc_tasks

    return barc_tasks
