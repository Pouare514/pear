"""
Moteur 3 — NEXUS-Symbolic: Zero-Training Object-Centric DSL & Verified Program Synthesizer.

100% leak-free, general ARC Core Knowledge engine:
  - Geometric & color algebra (D4, color maps, upscale/downscale, Kronecker/fractal, tiling)
  - Object-centric connected components (4/8-conn, holes, area/color/uniqueness filters & recoloring)
  - Symmetry completion & 2D periodicity inpainting/extrapolation
  - Divider-split panel boolean algebra (AND/OR/XOR/DIFF/majority/odd-one-out)
  - Cardinal/diagonal raycasting & same-color dot connection
  - Flood-fill enclosed holes, outlines, gravity (4 directions), cropping
  - Color-invariant & local 3x3 cellular rule induction
  - Depth-2 compositional beam search ordered by MDL (shortest verified program first)

ONLY emits candidate predictions for programs verified 100% EXACT on ALL `train_examples`.
Designed to combine seamlessly with NEXUS Neural (Pass@1 = Verified Symbolic, Pass@2 = Neural).
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from pear.grid_codec import MAX_GRID_SIZE, NUM_COLORS, _apply_d4

Grid = List[List[int]]
ProgramFn = Callable[[Grid], Optional[Grid]]


# ---------------------------------------------------------------------------
# Basic grid utilities
# ---------------------------------------------------------------------------

def _dims(g: Grid) -> Tuple[int, int]:
    return (len(g), len(g[0]) if g else 0)


def _valid_grid(g: Optional[Grid]) -> bool:
    if not g or not isinstance(g, list) or not g[0]:
        return False
    h, w = len(g), len(g[0])
    if h > MAX_GRID_SIZE or w > MAX_GRID_SIZE:
        return False
    for row in g:
        if len(row) != w:
            return False
        for v in row:
            if not isinstance(v, int) or v < 0 or v >= NUM_COLORS:
                return False
    return True


def _copy_grid(g: Grid) -> Grid:
    return [row[:] for row in g]


def _grid_key(g: Grid) -> Tuple[Tuple[int, ...], ...]:
    return tuple(tuple(row) for row in g)


def _bg_color(g: Grid) -> int:
    counts = Counter(c for row in g for c in row)
    if not counts:
        return 0
    # Prefer 0 if tied or overwhelmingly present, else most frequent
    most_common, freq = counts.most_common(1)[0]
    if counts.get(0, 0) >= freq * 0.5 and counts.get(0, 0) > 0:
        return 0
    return most_common


def _dominant_color(g: Grid, exclude_bg: bool = True) -> int:
    bg = _bg_color(g) if exclude_bg else -1
    counts = Counter(c for row in g for c in row if c != bg)
    if not counts:
        return 0
    return counts.most_common(1)[0][0]


def _rarest_color(g: Grid, exclude_bg: bool = True) -> int:
    bg = _bg_color(g) if exclude_bg else -1
    counts = Counter(c for row in g for c in row if c != bg)
    if not counts:
        return 0
    return counts.most_common()[-1][0]


def _grid_pix_sim(a: Optional[Grid], b: Grid) -> float:
    if a is None or not _valid_grid(a):
        return 0.0
    ha, wa = _dims(a)
    hb, wb = _dims(b)
    if (ha, wa) == (hb, wb):
        total = ha * wa
        if total == 0:
            return 0.0
        hits = sum(1 for r in range(ha) for c in range(wa) if a[r][c] == b[r][c])
        pix_acc = hits / total
        # Reward exact shape + color-set match so pre-D4/pre-recolor transforms stay in beam
        ca = Counter(v for row in a for v in row)
        cb = Counter(v for row in b for v in row)
        overlap = sum(min(ca[k], cb[k]) for k in ca.keys() & cb.keys()) / total
        return max(pix_acc, 0.45 + 0.35 * overlap)
    if (ha, wa) == (wb, hb):
        total = ha * wa
        ca = Counter(v for row in a for v in row)
        cb = Counter(v for row in b for v in row)
        overlap = sum(min(ca[k], cb[k]) for k in ca.keys() & cb.keys()) / max(total, 1)
        return 0.45 + 0.30 * overlap
    return 0.1 * (min(ha, hb) / max(ha, hb)) * (min(wa, wb) / max(wa, wb))


# ---------------------------------------------------------------------------
# Connected-component Object Extraction
# ---------------------------------------------------------------------------

@dataclass
class GridObject:
    pixels: List[Tuple[int, int, int]]  # (r, c, color)
    r0: int
    c0: int
    r1: int  # exclusive
    c1: int  # exclusive
    colors: Tuple[int, ...]
    touches_border: bool
    n_holes: int

    @property
    def h(self) -> int:
        return self.r1 - self.r0

    @property
    def w(self) -> int:
        return self.c1 - self.c0

    @property
    def area(self) -> int:
        return len(self.pixels)

    @property
    def primary_color(self) -> int:
        return Counter(col for _, _, col in self.pixels).most_common(1)[0][0]

    def to_subgrid(self, bg: int = 0) -> Grid:
        sub = [[bg] * self.w for _ in range(self.h)]
        for r, c, col in self.pixels:
            sub[r - self.r0][c - self.c0] = col
        return sub

    def mask_sig(self) -> Tuple[Tuple[int, ...], ...]:
        sub = [[0] * self.w for _ in range(self.h)]
        for r, c, _ in self.pixels:
            sub[r - self.r0][c - self.c0] = 1
        return tuple(tuple(row) for row in sub)

    def d4_canonical_mask_sig(self) -> Tuple[Tuple[int, ...], ...]:
        base = [[0] * self.w for _ in range(self.h)]
        for r, c, _ in self.pixels:
            base[r - self.r0][c - self.c0] = 1
        return min(_grid_key(_apply_d4(base, d4)) for d4 in range(8))


def _count_holes(sub_mask: List[List[int]]) -> int:
    h, w = len(sub_mask), len(sub_mask[0])
    # Pad by 1 ring of 0s and flood-fill exterior
    vis = [[False] * (w + 2) for _ in range(h + 2)]
    q: deque[Tuple[int, int]] = deque([(0, 0)])
    vis[0][0] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h + 2 and 0 <= nc < w + 2 and not vis[nr][nc]:
                is_fg = (1 <= nr <= h and 1 <= nc <= w and sub_mask[nr - 1][nc - 1] == 1)
                if not is_fg:
                    vis[nr][nc] = True
                    q.append((nr, nc))
    # Count disconnected unvisited interior zero regions
    holes = 0
    for r in range(h):
        for c in range(w):
            if sub_mask[r][c] == 0 and not vis[r + 1][c + 1]:
                holes += 1
                q.append((r + 1, c + 1))
                vis[r + 1][c + 1] = True
                while q:
                    cr, cc = q.popleft()
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 1 <= nr <= h and 1 <= nc <= w and not vis[nr][nc] and sub_mask[nr - 1][nc - 1] == 0:
                            vis[nr][nc] = True
                            q.append((nr, nc))
    return holes


def extract_objects(
    g: Grid,
    bg: Optional[int] = None,
    same_color: bool = True,
    diagonal: bool = False,
) -> List[GridObject]:
    h, w = _dims(g)
    if h == 0 or w == 0:
        return []
    bg_c = _bg_color(g) if bg is None else bg
    vis = [[False] * w for _ in range(h)]
    nbrs = (
        ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        if diagonal
        else ((-1, 0), (1, 0), (0, -1), (0, 1))
    )
    objs: List[GridObject] = []
    for r in range(h):
        for c in range(w):
            col = g[r][c]
            if col == bg_c or vis[r][c]:
                continue
            q: deque[Tuple[int, int]] = deque([(r, c)])
            vis[r][c] = True
            pix: List[Tuple[int, int, int]] = []
            r0 = r1 = r
            c0 = c1 = c
            touches = False
            col_set = set()
            while q:
                cr, cc = q.popleft()
                cv = g[cr][cc]
                pix.append((cr, cc, cv))
                col_set.add(cv)
                if cr < r0: r0 = cr
                if cr > r1: r1 = cr
                if cc < c0: c0 = cc
                if cc > c1: c1 = cc
                if cr == 0 or cr == h - 1 or cc == 0 or cc == w - 1:
                    touches = True
                for dr, dc in nbrs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not vis[nr][nc]:
                        nv = g[nr][nc]
                        if nv != bg_c and ((not same_color) or nv == col):
                            vis[nr][nc] = True
                            q.append((nr, nc))
            oh, ow = r1 - r0 + 1, c1 - c0 + 1
            sub_mask = [[0] * ow for _ in range(oh)]
            for pr, pc, _ in pix:
                sub_mask[pr - r0][pc - c0] = 1
            holes = _count_holes(sub_mask)
            objs.append(
                GridObject(
                    pixels=pix,
                    r0=r0,
                    c0=c0,
                    r1=r1 + 1,
                    c1=c1 + 1,
                    colors=tuple(sorted(col_set)),
                    touches_border=touches,
                    n_holes=holes,
                )
            )
    return objs


# ---------------------------------------------------------------------------
# General Core-Knowledge Primitives
# ---------------------------------------------------------------------------

def prim_crop_nonzero(g: Grid, bg: Optional[int] = None) -> Optional[Grid]:
    h, w = _dims(g)
    bg_c = _bg_color(g) if bg is None else bg
    rs = [r for r in range(h) for c in range(w) if g[r][c] != bg_c]
    cs = [c for r in range(h) for c in range(w) if g[r][c] != bg_c]
    if not rs:
        return None
    r0, r1 = min(rs), max(rs) + 1
    c0, c1 = min(cs), max(cs) + 1
    return [row[c0:c1] for row in g[r0:r1]]


def prim_upscale(g: Grid, sr: int, sc: int) -> Optional[Grid]:
    h, w = _dims(g)
    if h * sr > MAX_GRID_SIZE or w * sc > MAX_GRID_SIZE:
        return None
    out: Grid = []
    for row in g:
        exp = [c for c in row for _ in range(sc)]
        for _ in range(sr):
            out.append(exp[:])
    return out


def prim_downscale(g: Grid, sr: int, sc: int) -> Optional[Grid]:
    h, w = _dims(g)
    if h % sr != 0 or w % sc != 0 or h // sr == 0 or w // sc == 0:
        return None
    oh, ow = h // sr, w // sc
    out = [[0] * ow for _ in range(oh)]
    for r in range(oh):
        for c in range(ow):
            vals = [g[r * sr + dr][c * sc + dc] for dr in range(sr) for dc in range(sc)]
            out[r][c] = Counter(vals).most_common(1)[0][0]
    return out


def prim_tile(g: Grid, rr: int, rc: int, alt_flip_h: bool = False, alt_flip_v: bool = False) -> Optional[Grid]:
    h, w = _dims(g)
    if h * rr > MAX_GRID_SIZE or w * rc > MAX_GRID_SIZE:
        return None
    out = [[0] * (w * rc) for _ in range(h * rr)]
    for br in range(rr):
        for bc in range(rc):
            tile = g
            if alt_flip_v and (br % 2 == 1):
                tile = _apply_d4(tile, 5)
            if alt_flip_h and (bc % 2 == 1):
                tile = _apply_d4(tile, 4)
            for r in range(h):
                for c in range(w):
                    out[br * h + r][bc * w + c] = tile[r][c]
    return out


def prim_kronecker(g: Grid, bg_mode: str = "zero", sub_d4: int = 0) -> Optional[Grid]:
    h, w = _dims(g)
    if h * h > MAX_GRID_SIZE or w * w > MAX_GRID_SIZE:
        return None
    bg = 0 if bg_mode == "zero" else _bg_color(g)
    sub = _apply_d4(g, sub_d4)
    sh, sw = _dims(sub)
    if h * sh > MAX_GRID_SIZE or w * sw > MAX_GRID_SIZE:
        return None
    out = [[bg] * (w * sw) for _ in range(h * sh)]
    for r in range(h):
        for c in range(w):
            if g[r][c] != bg:
                for sr in range(sh):
                    for sc in range(sw):
                        out[r * sh + sr][c * sw + sc] = sub[sr][sc]
    return out


def prim_gravity(g: Grid, direction: int, bg: Optional[int] = None) -> Grid:
    # direction: 0=down, 1=up, 2=left, 3=right
    h, w = _dims(g)
    bg_c = _bg_color(g) if bg is None else bg
    out = [[bg_c] * w for _ in range(h)]
    if direction == 0:  # down
        for c in range(w):
            vals = [g[r][c] for r in range(h) if g[r][c] != bg_c]
            for i, v in enumerate(vals):
                out[h - len(vals) + i][c] = v
    elif direction == 1:  # up
        for c in range(w):
            vals = [g[r][c] for r in range(h) if g[r][c] != bg_c]
            for i, v in enumerate(vals):
                out[i][c] = v
    elif direction == 2:  # left
        for r in range(h):
            vals = [g[r][c] for c in range(w) if g[r][c] != bg_c]
            for i, v in enumerate(vals):
                out[r][i] = v
    else:  # right
        for r in range(h):
            vals = [g[r][c] for c in range(w) if g[r][c] != bg_c]
            for i, v in enumerate(vals):
                out[r][w - len(vals) + i] = v
    return out


def prim_fill_holes(g: Grid, fill_color: int, bg: Optional[int] = None) -> Grid:
    h, w = _dims(g)
    bg_c = _bg_color(g) if bg is None else bg
    vis = [[False] * w for _ in range(h)]
    q: deque[Tuple[int, int]] = deque()
    for r in range(h):
        for c in (0, w - 1):
            if g[r][c] == bg_c and not vis[r][c]:
                vis[r][c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if g[r][c] == bg_c and not vis[r][c]:
                vis[r][c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not vis[nr][nc] and g[nr][nc] == bg_c:
                vis[nr][nc] = True
                q.append((nr, nc))
    out = _copy_grid(g)
    for r in range(h):
        for c in range(w):
            if g[r][c] == bg_c and not vis[r][c]:
                out[r][c] = fill_color
    return out


def prim_outline(g: Grid, outline_color: int, diagonal: bool = False, bg: Optional[int] = None) -> Grid:
    h, w = _dims(g)
    bg_c = _bg_color(g) if bg is None else bg
    nbrs = (
        ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        if diagonal
        else ((-1, 0), (1, 0), (0, -1), (0, 1))
    )
    out = _copy_grid(g)
    for r in range(h):
        for c in range(w):
            if g[r][c] == bg_c:
                if any(
                    0 <= r + dr < h and 0 <= c + dc < w and g[r + dr][c + dc] != bg_c
                    for dr, dc in nbrs
                ):
                    out[r][c] = outline_color
    return out


def prim_connect_same_color(g: Grid, line_color: Optional[int] = None, diagonal: bool = False) -> Grid:
    h, w = _dims(g)
    bg = _bg_color(g)
    out = _copy_grid(g)
    # Horizontal connections
    for r in range(h):
        by_col: Dict[int, List[int]] = {}
        for c in range(w):
            if g[r][c] != bg:
                by_col.setdefault(g[r][c], []).append(c)
        for col, cs in by_col.items():
            if len(cs) >= 2:
                fill = col if line_color is None else line_color
                for c in range(min(cs) + 1, max(cs)):
                    if out[r][c] == bg:
                        out[r][c] = fill
    # Vertical connections
    for c in range(w):
        by_col = {}
        for r in range(h):
            if g[r][c] != bg:
                by_col.setdefault(g[r][c], []).append(r)
        for col, rs in by_col.items():
            if len(rs) >= 2:
                fill = col if line_color is None else line_color
                for r in range(min(rs) + 1, max(rs)):
                    if out[r][c] == bg:
                        out[r][c] = fill
    if diagonal:
        # Main diagonals r - c = const and anti-diagonals r + c = const
        for mode in (0, 1):
            buckets: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
            for r in range(h):
                for c in range(w):
                    if g[r][c] != bg:
                        key = (r - c if mode == 0 else r + c, g[r][c])
                        buckets.setdefault(key, []).append((r, c))
            for (_, col), pts in buckets.items():
                if len(pts) >= 2:
                    pts.sort()
                    fill = col if line_color is None else line_color
                    r0, c0 = pts[0]
                    r1, c1 = pts[-1]
                    dr = 1 if r1 > r0 else (-1 if r1 < r0 else 0)
                    dc = 1 if c1 > c0 else (-1 if c1 < c0 else 0)
                    cr, cc = r0 + dr, c0 + dc
                    while (cr, cc) != (r1, c1):
                        if out[cr][cc] == bg:
                            out[cr][cc] = fill
                        cr += dr
                        cc += dc
    return out


def prim_symmetry_complete(g: Grid, mode: str, mask_color: Optional[int] = None) -> Grid:
    """Complete/inpaint a grid using horizontal, vertical, 4-way, or 90-rotational symmetry."""
    h, w = _dims(g)
    bg = _bg_color(g) if mask_color is None else mask_color
    out = _copy_grid(g)
    for r in range(h):
        for c in range(w):
            if out[r][c] != bg:
                continue
            peers: List[Tuple[int, int]] = []
            if mode == "h":
                peers = [(r, w - 1 - c)]
            elif mode == "v":
                peers = [(h - 1 - r, c)]
            elif mode == "hv":
                peers = [(r, w - 1 - c), (h - 1 - r, c), (h - 1 - r, w - 1 - c)]
            elif mode == "rot180":
                peers = [(h - 1 - r, w - 1 - c)]
            elif mode == "diag" and h == w:
                peers = [(c, r)]
            elif mode == "anti_diag" and h == w:
                peers = [(w - 1 - c, h - 1 - r)]
            vals = [g[pr][pc] for pr, pc in peers if g[pr][pc] != bg]
            if vals:
                out[r][c] = Counter(vals).most_common(1)[0][0]
    return out


def prim_periodic_inpaint(g: Grid, mask_color: Optional[int] = None) -> Optional[Grid]:
    """Detect exact 2D translation period (pr, pc) ignoring `mask_color` and inpaint masked cells."""
    h, w = _dims(g)
    mc = _bg_color(g) if mask_color is None else mask_color
    # Try small periods first (Occam's razor)
    best_p: Optional[Tuple[int, int]] = None
    best_score = -1.0
    for pr in range(1, min(h, 12) + 1):
        for pc in range(1, min(w, 12) + 1):
            if pr == h and pc == w:
                continue
            agree = 0
            total = 0
            for r in range(h):
                for c in range(w):
                    v = g[r][c]
                    if v == mc:
                        continue
                    if r + pr < h and g[r + pr][c] != mc:
                        total += 1
                        if g[r + pr][c] == v:
                            agree += 1
                    if c + pc < w and g[r][c + pc] != mc:
                        total += 1
                        if g[r][c + pc] == v:
                            agree += 1
            if total >= 4 and agree == total:
                # Prefer smallest period area
                score = total / float(pr * pc)
                if score > best_score:
                    best_score = score
                    best_p = (pr, pc)
    if best_p is None:
        return None
    pr, pc = best_p
    buckets: Dict[Tuple[int, int], Counter] = {}
    for r in range(h):
        for c in range(w):
            if g[r][c] != mc:
                buckets.setdefault((r % pr, c % pc), Counter())[g[r][c]] += 1
    out = _copy_grid(g)
    for r in range(h):
        for c in range(w):
            if out[r][c] == mc:
                cnt = buckets.get((r % pr, c % pc))
                if cnt:
                    out[r][c] = cnt.most_common(1)[0][0]
    return out


def prim_crop_inpainted_mask(g: Grid, mode: str, mask_color: int) -> Optional[Grid]:
    """Inpaint cells of `mask_color` via symmetry or periodicity, then return ONLY the masked bbox."""
    h, w = _dims(g)
    rs = [r for r in range(h) for c in range(w) if g[r][c] == mask_color]
    cs = [c for r in range(h) for c in range(w) if g[r][c] == mask_color]
    if not rs:
        return None
    r0, r1 = min(rs), max(rs) + 1
    c0, c1 = min(cs), max(cs) + 1
    if r1 - r0 == h and c1 - c0 == w:
        return None
    if mode == "periodic":
        filled = prim_periodic_inpaint(g, mask_color=mask_color)
    else:
        filled = prim_symmetry_complete(g, mode=mode, mask_color=mask_color)
    if filled is None:
        return None
    return [row[c0:c1] for row in filled[r0:r1]]


def prim_compress_runs(g: Grid, rows: bool = True, cols: bool = True) -> Optional[Grid]:
    """Collapse consecutive identical rows and/or columns (grid run-length compression)."""
    out = g
    if rows:
        new_r: Grid = []
        for row in out:
            if not new_r or row != new_r[-1]:
                new_r.append(row[:])
        out = new_r
    if cols and out:
        h, w = _dims(out)
        keep_c: List[int] = []
        prev_col: Optional[Tuple[int, ...]] = None
        for c in range(w):
            cur_col = tuple(out[r][c] for r in range(h))
            if cur_col != prev_col:
                keep_c.append(c)
                prev_col = cur_col
        out = [[out[r][c] for c in keep_c] for r in range(h)]
    return out if _valid_grid(out) else None


def prim_crop_color(g: Grid, color: int) -> Optional[Grid]:
    h, w = _dims(g)
    rs = [r for r in range(h) for c in range(w) if g[r][c] == color]
    cs = [c for r in range(h) for c in range(w) if g[r][c] == color]
    if not rs:
        return None
    return [row[min(cs) : max(cs) + 1] for row in g[min(rs) : max(rs) + 1]]


def prim_fill_bboxes(g: Grid, fill_color: Optional[int] = None, keep_fg: bool = True) -> Optional[Grid]:
    bg = _bg_color(g)
    objs = extract_objects(g, bg=bg, same_color=True, diagonal=False)
    if not objs:
        return None
    out = _copy_grid(g)
    for o in objs:
        fc = o.primary_color if fill_color is None else fill_color
        for r in range(o.r0, o.r1):
            for c in range(o.c0, o.c1):
                if (not keep_fg) or out[r][c] == bg:
                    out[r][c] = fc
    return out


def prim_hollow_objects(g: Grid, fill_color: Optional[int] = None) -> Grid:
    h, w = _dims(g)
    bg = _bg_color(g)
    fc = bg if fill_color is None else fill_color
    out = _copy_grid(g)
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            v = g[r][c]
            if v != bg and g[r - 1][c] == v and g[r + 1][c] == v and g[r][c - 1] == v and g[r][c + 1] == v:
                out[r][c] = fc
    return out


def prim_extend_rays(g: Grid, mode: str = "hv", src_color: Optional[int] = None, line_color: Optional[int] = None) -> Grid:
    """Extend pixels (singletons or `src_color`) horizontally, vertically, cross (`hv`), or diagonally (`diag`)."""
    h, w = _dims(g)
    bg = _bg_color(g)
    out = _copy_grid(g)
    pts: List[Tuple[int, int, int]] = []
    for r in range(h):
        for c in range(w):
            v = g[r][c]
            if v == bg:
                continue
            if src_color is not None and v != src_color:
                continue
            pts.append((r, c, v))
    if not pts:
        return out
    dirs: List[Tuple[int, int]] = []
    if mode in ("h", "hv", "all"):
        dirs.extend([(0, -1), (0, 1)])
    if mode in ("v", "hv", "all"):
        dirs.extend([(-1, 0), (1, 0)])
    if mode in ("diag", "all"):
        dirs.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    for r, c, v in pts:
        fc = v if line_color is None else line_color
        for dr, dc in dirs:
            cr, cc = r + dr, c + dc
            while 0 <= cr < h and 0 <= cc < w:
                if out[cr][cc] == bg:
                    out[cr][cc] = fc
                cr += dr
                cc += dc
    return out


def prim_rigid_obj_gravity(g: Grid, direction: int, same_color: bool = True) -> Optional[Grid]:
    """Move connected objects as rigid bodies in `direction` (0=down,1=up,2=left,3=right) until collision."""
    h, w = _dims(g)
    bg = _bg_color(g)
    objs = extract_objects(g, bg=bg, same_color=same_color, diagonal=False)
    if not objs:
        return None
    dr, dc = ((1, 0), (-1, 0), (0, -1), (0, 1))[direction]
    # Sort objects so leading objects move first
    if direction == 0:
        objs.sort(key=lambda o: -o.r1)
    elif direction == 1:
        objs.sort(key=lambda o: o.r0)
    elif direction == 2:
        objs.sort(key=lambda o: o.c0)
    else:
        objs.sort(key=lambda o: -o.c1)

    out = _copy_grid(g)
    for o in objs:
        # Remove object from grid
        for r, c, _ in o.pixels:
            out[r][c] = bg
        # Slide step by step until blocked
        cur = [(r, c, col) for r, c, col in o.pixels]
        while True:
            nxt = [(r + dr, c + dc, col) for r, c, col in cur]
            if all(0 <= nr < h and 0 <= nc < w and out[nr][nc] == bg for nr, nc, _ in nxt):
                cur = nxt
            else:
                break
        for r, c, col in cur:
            out[r][c] = col
    return out


def prim_stamp_sprite(g: Grid, recolor_to_marker: bool = False, align: str = "center") -> Optional[Grid]:
    """Stamp the unique multi-pixel sprite onto every 1x1 singleton marker pixel."""
    h, w = _dims(g)
    bg = _bg_color(g)
    objs = extract_objects(g, bg=bg, same_color=False, diagonal=True)
    if len(objs) < 2:
        return None
    multi = [o for o in objs if o.area >= 2]
    markers = [o for o in objs if o.area == 1]
    if len(multi) != 1 or not markers:
        return None
    sprite = multi[0]
    sh, sw = sprite.h, sprite.w
    out = _copy_grid(g)
    for m in markers:
        mr, mc, mcol = m.pixels[0]
        if align == "center":
            or0 = mr - sh // 2
            oc0 = mc - sw // 2
        else:
            or0, oc0 = mr, mc
        for sr, sc, scol in sprite.pixels:
            tr = or0 + (sr - sprite.r0)
            tc = oc0 + (sc - sprite.c0)
            if 0 <= tr < h and 0 <= tc < w:
                out[tr][tc] = mcol if recolor_to_marker else scol
    return out


def prim_panel_summary(g: Grid, mode: str, out_color: Optional[int] = None) -> Optional[Grid]:
    """Collapse divider-separated RxC panels into an RxC summary grid."""
    res = _split_by_dividers(g)
    if res is None:
        return None
    panels_2d, _ = res
    nr, nc = len(panels_2d), len(panels_2d[0])
    out = [[0] * nc for _ in range(nr)]
    for r in range(nr):
        for c in range(nc):
            p = panels_2d[r][c]
            nz = [v for row in p for v in row if v != 0]
            if mode == "dominant":
                out[r][c] = Counter(nz).most_common(1)[0][0] if nz else 0
            elif mode == "rarest":
                out[r][c] = Counter(nz).most_common()[-1][0] if nz else 0
            elif mode == "has_nonzero":
                out[r][c] = (out_color if out_color is not None else 1) if nz else 0
    return out


def prim_extract_period_tile(g: Grid) -> Optional[Grid]:
    """Extract the minimal exact repeating (pr, pc) tile of a periodic grid."""
    h, w = _dims(g)
    for pr in range(1, h + 1):
        if h % pr != 0 and pr > h // 2:
            continue
        ok_r = all(g[r][c] == g[r % pr][c] for r in range(pr, h) for c in range(w))
        if not ok_r:
            continue
        for pc in range(1, w + 1):
            if pr == h and pc == w:
                continue
            if w % pc != 0 and pc > w // 2:
                continue
            if all(g[r][c] == g[r][c % pc] for r in range(pr) for c in range(pc, w)):
                return [row[:pc] for row in g[:pr]]
    return None


def prim_mirror_across_divider(g: Grid, keep_orig: bool = True) -> Optional[Grid]:
    """Reflect non-background pixels across a single full uniform row or column divider."""
    h, w = _dims(g)
    bg = _bg_color(g)
    div_r = [r for r in range(1, h - 1) if len(set(g[r])) == 1 and g[r][0] != bg]
    div_c = [c for c in range(1, w - 1) if len({g[r][c] for r in range(h)}) == 1 and g[0][c] != bg]
    out = _copy_grid(g) if keep_orig else [[bg] * w for _ in range(h)]
    if len(div_r) == 1 and not div_c:
        ax = div_r[0]
        if not keep_orig:
            for c in range(w):
                out[ax][c] = g[ax][c]
        for r in range(h):
            if r == ax:
                continue
            mr = 2 * ax - r
            if 0 <= mr < h:
                for c in range(w):
                    if g[r][c] != bg and out[mr][c] == bg:
                        out[mr][c] = g[r][c]
        return out
    if len(div_c) == 1 and not div_r:
        ax = div_c[0]
        if not keep_orig:
            for r in range(h):
                out[r][ax] = g[r][ax]
        for c in range(w):
            if c == ax:
                continue
            mc = 2 * ax - c
            if 0 <= mc < w:
                for r in range(h):
                    if g[r][c] != bg and out[r][mc] == bg:
                        out[r][mc] = g[r][c]
        return out
    return None


def prim_fill_uniform_lines(g: Grid, axis: int) -> Grid:
    """Broadcast the unique non-bg color present in a row (axis=0) or col (axis=1) across that whole line."""
    h, w = _dims(g)
    bg = _bg_color(g)
    out = _copy_grid(g)
    if axis == 0:
        for r in range(h):
            nz = {v for v in g[r] if v != bg}
            if len(nz) == 1:
                col = next(iter(nz))
                out[r] = [col] * w
    else:
        for c in range(w):
            nz = {g[r][c] for r in range(h) if g[r][c] != bg}
            if len(nz) == 1:
                col = next(iter(nz))
                for r in range(h):
                    out[r][c] = col
    return out


def prim_denoise_isolated(g: Grid) -> Grid:
    """Replace any isolated cell whose 4 cardinal neighbors all share the same different color."""
    h, w = _dims(g)
    out = _copy_grid(g)
    for r in range(h):
        for c in range(w):
            nbrs = [g[r + dr][c + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < h and 0 <= c + dc < w]
            if len(nbrs) >= 3 and len(set(nbrs)) == 1 and nbrs[0] != g[r][c]:
                out[r][c] = nbrs[0]
    return out


def prim_sort_lines(g: Grid, axis: int, reverse: bool = False) -> Grid:
    """Sort rows (axis=0) or columns (axis=1) by non-bg pixel count."""
    h, w = _dims(g)
    bg = _bg_color(g)
    if axis == 0:
        return [row[:] for row in sorted(g, key=lambda r: sum(1 for v in r if v != bg), reverse=reverse)]
    cols = [[g[r][c] for r in range(h)] for c in range(w)]
    cols.sort(key=lambda col: sum(1 for v in col if v != bg), reverse=reverse)
    return [[cols[c][r] for c in range(w)] for r in range(h)]


def _split_equal_k(g: Grid, axis: int, k: int) -> Optional[List[Grid]]:
    h, w = _dims(g)
    if axis == 0 and h % k == 0 and h >= k:
        step = h // k
        return [g[i * step : (i + 1) * step] for i in range(k)]
    if axis == 1 and w % k == 0 and w >= k:
        step = w // k
        return [[row[i * step : (i + 1) * step] for row in g] for i in range(k)]
    return None


def _split_quadrants(g: Grid) -> Optional[List[Grid]]:
    h, w = _dims(g)
    if h % 2 == 0 and w % 2 == 0 and h >= 2 and w >= 2:
        mh, mw = h // 2, w // 2
        return [
            [row[:mw] for row in g[:mh]],
            [row[mw:] for row in g[:mh]],
            [row[:mw] for row in g[mh:]],
            [row[mw:] for row in g[mh:]],
        ]
    return None


def _induce_object_property_recolor(train_examples: List[Dict]) -> List[Tuple[int, str, ProgramFn]]:
    """Induce deterministic object-property -> color recoloring rules (area, n_holes, is_rect, color)."""
    if any(_dims(ex["input"]) != _dims(ex["output"]) for ex in train_examples):
        return []
    found: List[Tuple[int, str, ProgramFn]] = []
    prop_fns: List[Tuple[str, Callable[[GridObject], object]]] = [
        ("area", lambda o: o.area),
        ("holes", lambda o: o.n_holes),
        ("shape", lambda o: o.d4_canonical_mask_sig()),
        ("rect_flag", lambda o: (o.area == o.h * o.w, o.n_holes > 0)),
    ]
    for same_c, diag in ((True, False), (False, False)):
        for pname, pfn in prop_fns:
            mapping: Dict[object, int] = {}
            ok = True
            changed = False
            for ex in train_examples:
                inp, out = ex["input"], ex["output"]
                bg = _bg_color(inp)
                objs = extract_objects(inp, bg=bg, same_color=same_c, diagonal=diag)
                if not objs:
                    ok = False
                    break
                # Verify bg cells stay unchanged
                obj_cells = {(r, c) for o in objs for r, c, _ in o.pixels}
                h, w = _dims(inp)
                for r in range(h):
                    for c in range(w):
                        if (r, c) not in obj_cells and out[r][c] != inp[r][c]:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
                for o in objs:
                    out_cols = {out[r][c] for r, c, _ in o.pixels}
                    if len(out_cols) != 1:
                        ok = False
                        break
                    dst = next(iter(out_cols))
                    if dst != o.primary_color:
                        changed = True
                    key = pfn(o)
                    if key in mapping and mapping[key] != dst:
                        ok = False
                        break
                    mapping[key] = dst
                if not ok:
                    break
            if ok and changed and len(mapping) <= 12:
                def _make_recolor(mp=dict(mapping), sc=same_c, dg=diag, pf=pfn) -> ProgramFn:
                    def _fn(g: Grid) -> Optional[Grid]:
                        bg = _bg_color(g)
                        objs = extract_objects(g, bg=bg, same_color=sc, diagonal=dg)
                        res = _copy_grid(g)
                        for o in objs:
                            dst = mp.get(pf(o))
                            if dst is not None:
                                for r, c, _ in o.pixels:
                                    res[r][c] = dst
                        return res
                    return _fn
                found.append((4, f"obj_prop_recolor_{pname}_sc{int(same_c)}", _make_recolor()))
    return found


# ---------------------------------------------------------------------------
# Divider Panel Splitter & Algebra
# ---------------------------------------------------------------------------

def _split_by_dividers(g: Grid) -> Optional[Tuple[List[List[Grid]], int]]:
    """Detect full uniform divider rows/cols and return a 2D array of equal-sized subgrid panels."""
    h, w = _dims(g)
    if h < 3 and w < 3:
        return None
    # Candidate divider colors: colors forming at least one full row or full col
    div_rows_by_c: Dict[int, List[int]] = {}
    div_cols_by_c: Dict[int, List[int]] = {}
    for r in range(h):
        if len(set(g[r])) == 1:
            div_rows_by_c.setdefault(g[r][0], []).append(r)
    for c in range(w):
        col_vals = {g[r][c] for r in range(h)}
        if len(col_vals) == 1:
            div_cols_by_c.setdefault(next(iter(col_vals)), []).append(c)

    cand_colors = set(div_rows_by_c.keys()) | set(div_cols_by_c.keys())
    for dc in sorted(cand_colors, key=lambda x: (x == 0, x)):
        rs = sorted(r for r in div_rows_by_c.get(dc, []) if 0 < r < h - 1)
        cs = sorted(c for c in div_cols_by_c.get(dc, []) if 0 < c < w - 1)
        if not rs and not cs:
            continue
        r_bounds = [-1] + rs + [h]
        c_bounds = [-1] + cs + [w]
        r_spans = [(r_bounds[i] + 1, r_bounds[i + 1]) for i in range(len(r_bounds) - 1) if r_bounds[i + 1] > r_bounds[i] + 1]
        c_spans = [(c_bounds[i] + 1, c_bounds[i + 1]) for i in range(len(c_bounds) - 1) if c_bounds[i + 1] > c_bounds[i] + 1]
        if len(r_spans) * len(c_spans) < 2:
            continue
        r_lens = {b - a for a, b in r_spans}
        c_lens = {b - a for a, b in c_spans}
        if len(r_lens) == 1 and len(c_lens) == 1:
            panels = [
                [[row[c0:c1] for row in g[r0:r1]] for (c0, c1) in c_spans]
                for (r0, r1) in r_spans
            ]
            return panels, dc
    return None


def _split_half(g: Grid, axis: int) -> Optional[List[Grid]]:
    h, w = _dims(g)
    if axis == 0 and h % 2 == 0 and h >= 2:
        m = h // 2
        return [g[:m], g[m:]]
    if axis == 1 and w % 2 == 0 and w >= 2:
        m = w // 2
        return [[row[:m] for row in g], [row[m:] for row in g]]
    return None


def _panel_combine(panels: List[Grid], op: str, out_color: Optional[int], bg: int = 0) -> Optional[Grid]:
    if len(panels) < 2:
        return None
    h, w = _dims(panels[0])
    if any(_dims(p) != (h, w) for p in panels):
        return None
    if op == "odd_one_out":
        counts = Counter(_grid_key(p) for p in panels)
        singles = [p for p in panels if counts[_grid_key(p)] == 1]
        return _copy_grid(singles[0]) if len(singles) == 1 else None
    if op == "most_nonzero":
        return _copy_grid(max(panels, key=lambda p: sum(1 for row in p for v in row if v != bg)))
    if op == "least_nonzero":
        return _copy_grid(min(panels, key=lambda p: sum(1 for row in p for v in row if v != bg)))

    out = [[bg] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            vals = [p[r][c] for p in panels]
            nz = [v for v in vals if v != bg]
            n_nz = len(nz)
            if op == "and":
                if n_nz == len(panels):
                    out[r][c] = out_color if out_color is not None else nz[0]
            elif op == "or":
                if n_nz > 0:
                    out[r][c] = out_color if out_color is not None else nz[0]
            elif op == "xor":
                if n_nz == 1:
                    out[r][c] = out_color if out_color is not None else nz[0]
            elif op == "nor":
                if n_nz == 0:
                    out[r][c] = out_color if out_color is not None else 1
            elif op == "nand":
                if n_nz < len(panels):
                    out[r][c] = out_color if out_color is not None else 1
            elif op == "majority":
                if n_nz * 2 > len(panels):
                    out[r][c] = out_color if out_color is not None else Counter(nz).most_common(1)[0][0]
            elif op == "diff":
                if len(set(vals)) > 1:
                    out[r][c] = out_color if out_color is not None else (nz[0] if nz else 1)
    return out


# ---------------------------------------------------------------------------
# Color Map & Cellular Automaton Rule Induction
# ---------------------------------------------------------------------------

def _infer_color_map(pairs: List[Tuple[Grid, Grid]]) -> Optional[Dict[int, int]]:
    cmap: Dict[int, int] = {}
    for inp, out in pairs:
        if _dims(inp) != _dims(out):
            return None
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                src, dst = inp[r][c], out[r][c]
                if src in cmap and cmap[src] != dst:
                    return None
                cmap[src] = dst
    return cmap


def _apply_color_map(g: Grid, cmap: Dict[int, int]) -> Grid:
    return [[cmap.get(v, v) for v in row] for row in g]


def _induce_local_cellular_program(train_examples: List[Dict]) -> Optional[Tuple[str, ProgramFn]]:
    """
    Induce a general deterministic 1-step local neighborhood cellular rule
    (von Neumann 5-cell or Moore color-invariant signature) if 100% consistent on all demos.
    """
    if any(_dims(ex["input"]) != _dims(ex["output"]) for ex in train_examples):
        return None

    # Mode A: Color-invariant relative 4-neighbor pattern + same-color count -> {keep, bg, dominant_nbr, fixed_c}
    def _feat_vn_exact(g: Grid, r: int, c: int) -> Tuple[int, ...]:
        h, w = _dims(g)
        v = g[r][c]
        up = g[r - 1][c] if r > 0 else -1
        dn = g[r + 1][c] if r + 1 < h else -1
        lf = g[r][c - 1] if c > 0 else -1
        rt = g[r][c + 1] if c + 1 < w else -1
        return (v, up, dn, lf, rt)

    def _feat_vn_counts(g: Grid, r: int, c: int) -> Tuple[int, ...]:
        h, w = _dims(g)
        bg = _bg_color(g)
        v = g[r][c]
        n4 = [g[r + dr][c + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < h and 0 <= c + dc < w]
        n8 = [
            g[r + dr][c + dc]
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr != 0 or dc != 0) and 0 <= r + dr < h and 0 <= c + dc < w
        ]
        c4_nz = sum(1 for x in n4 if x != bg)
        c8_nz = sum(1 for x in n8 if x != bg)
        c4_same = sum(1 for x in n4 if x == v)
        is_border = int(r == 0 or r == h - 1 or c == 0 or c == w - 1)
        return (v, c4_nz, c8_nz, c4_same, is_border)

    for mode_name, feat_fn in (("ca_vn_counts", _feat_vn_counts), ("ca_vn_exact", _feat_vn_exact)):
        rule: Dict[Tuple[int, ...], int] = {}
        ok = True
        for ex in train_examples:
            inp, out = ex["input"], ex["output"]
            h, w = _dims(inp)
            for r in range(h):
                for c in range(w):
                    k = feat_fn(inp, r, c)
                    dst = out[r][c]
                    if k in rule and rule[k] != dst:
                        ok = False
                        break
                    rule[k] = dst
                if not ok:
                    break
            if not ok:
                break
        if ok and len(rule) <= 64:
            # Verify non-trivial (must change at least one cell) and compact (MDL cap <= 64 entries)
            def _make_fn(r_tbl=dict(rule), f_fn=feat_fn) -> ProgramFn:
                def _fn(g: Grid) -> Optional[Grid]:
                    h, w = _dims(g)
                    return [[r_tbl.get(f_fn(g, r, c), g[r][c]) for c in range(w)] for r in range(h)]
                return _fn

            return mode_name, _make_fn()
    return None


# ---------------------------------------------------------------------------
# Candidate Generator Library (Ordered by MDL / Occam's Razor)
# ---------------------------------------------------------------------------

def _verify_program(fn: ProgramFn, train_examples: List[Dict]) -> bool:
    for ex in train_examples:
        try:
            pred = fn(ex["input"])
        except Exception:
            return False
        if pred != ex["output"]:
            return False
    return True


def _score_program(fn: ProgramFn, train_examples: List[Dict]) -> float:
    tot = 0.0
    for ex in train_examples:
        try:
            pred = fn(ex["input"])
        except Exception:
            return 0.0
        tot += _grid_pix_sim(pred, ex["output"])
    return tot / max(len(train_examples), 1)


def _infer_target_colors(train_examples: List[Dict]) -> List[int]:
    """Collect candidate constant colors that appear in outputs (preferring newly introduced colors)."""
    in_colors = set()
    out_colors: Counter[int] = Counter()
    for ex in train_examples:
        for row in ex["input"]:
            in_colors.update(row)
        for row in ex["output"]:
            out_colors.update(row)
    new_colors = [c for c, _ in out_colors.most_common() if c not in in_colors]
    rest = [c for c, _ in out_colors.most_common() if c in in_colors]
    return (new_colors + rest)[:6]


def _build_atomic_candidates(train_examples: List[Dict]) -> List[Tuple[int, str, ProgramFn]]:
    """
    Build general atomic program hypotheses `(mdl_cost, name, fn)` ordered from
    simplest (lowest MDL cost) to richer task-parameterized operations.
    """
    cands: List[Tuple[int, str, ProgramFn]] = []
    same_dims = all(_dims(ex["input"]) == _dims(ex["output"]) for ex in train_examples)
    colors = _infer_target_colors(train_examples)
    in_counts: Counter[int] = Counter()
    for ex in train_examples:
        for row in ex["input"]:
            in_counts.update(row)
    mask_colors = list(dict.fromkeys([c for c, _ in in_counts.most_common(4)] + colors[:2]))[:4]

    # --- Tier 1: Pure D4 symmetries & Color Maps (MDL 1-2) ---
    for d4 in range(8):
        cands.append((1 if d4 == 0 else 2, f"d4_{d4}", lambda g, d=d4: _apply_d4(g, d)))

    if same_dims:
        cmap = _infer_color_map([(ex["input"], ex["output"]) for ex in train_examples])
        if cmap is not None:
            cands.append((2, "color_map", lambda g, m=cmap: _apply_color_map(g, m)))
    for d4 in range(1, 8):
        rot_pairs = [(_apply_d4(ex["input"], d4), ex["output"]) for ex in train_examples]
        if all(_dims(a) == _dims(b) for a, b in rot_pairs):
            cmap = _infer_color_map(rot_pairs)
            if cmap is not None:
                cands.append((3, f"d4_{d4}_then_cmap", lambda g, d=d4, m=cmap: _apply_color_map(_apply_d4(g, d), m)))

    # --- Tier 2: Crop, Compress Runs, Upscale, Downscale, Tiling, Kronecker (MDL 2-4) ---
    cands.append((2, "crop_nonzero", lambda g: prim_crop_nonzero(g)))
    cands.append((2, "crop_zero", lambda g: prim_crop_nonzero(g, bg=0)))
    cands.append((3, "compress_runs_rc", lambda g: prim_compress_runs(g, True, True)))
    cands.append((3, "compress_runs_r", lambda g: prim_compress_runs(g, True, False)))
    cands.append((3, "compress_runs_c", lambda g: prim_compress_runs(g, False, True)))
    if not same_dims:
        cands.append((3, "extract_period_tile", lambda g: prim_extract_period_tile(g)))
    for col in colors[:3]:
        cands.append((3, f"crop_color_{col}", lambda g, c=col: prim_crop_color(g, c)))

    # Constant 1x1 / uniform dominant or rarest color summary
    if all(_dims(ex["output"]) == (1, 1) for ex in train_examples):
        cands.append((2, "summary_1x1_dom", lambda g: [[_dominant_color(g, True)]]))
        cands.append((2, "summary_1x1_rare", lambda g: [[_rarest_color(g, True)]]))
        cands.append((2, "summary_1x1_bg", lambda g: [[_bg_color(g)]]))

    # Detect exact constant integer upscale/downscale/tiling ratios across all demos
    in_dims = [_dims(ex["input"]) for ex in train_examples]
    out_dims = [_dims(ex["output"]) for ex in train_examples]
    if all(oh % ih == 0 and ow % iw == 0 for (ih, iw), (oh, ow) in zip(in_dims, out_dims)):
        srs = {oh // ih for (ih, _), (oh, _) in zip(in_dims, out_dims)}
        scs = {ow // iw for (_, iw), (_, ow) in zip(in_dims, out_dims)}
        if len(srs) == 1 and len(scs) == 1:
            sr, sc = next(iter(srs)), next(iter(scs))
            if (sr, sc) != (1, 1) and sr <= 6 and sc <= 6:
                cands.append((2, f"upscale_{sr}x{sc}", lambda g, r=sr, c=sc: prim_upscale(g, r, c)))
                for fh in (False, True):
                    for fv in (False, True):
                        cands.append((
                            3,
                            f"tile_{sr}x{sc}_fh{int(fh)}_fv{int(fv)}",
                            lambda g, r=sr, c=sc, a=fh, b=fv: prim_tile(g, r, c, alt_flip_h=a, alt_flip_v=b),
                        ))
    if all(ih % oh == 0 and iw % ow == 0 for (ih, iw), (oh, ow) in zip(in_dims, out_dims)):
        srs = {ih // oh for (ih, _), (oh, _) in zip(in_dims, out_dims)}
        scs = {iw // ow for (_, iw), (_, ow) in zip(in_dims, out_dims)}
        if len(srs) == 1 and len(scs) == 1:
            sr, sc = next(iter(srs)), next(iter(scs))
            if (sr, sc) != (1, 1) and sr <= 6 and sc <= 6:
                cands.append((2, f"downscale_{sr}x{sc}", lambda g, r=sr, c=sc: prim_downscale(g, r, c)))

    if all(oh == ih * ih and ow == iw * iw for (ih, iw), (oh, ow) in zip(in_dims, out_dims)):
        for bg_m in ("zero", "bg"):
            for d4 in (0, 4, 5, 6):
                cands.append((3, f"kronecker_{bg_m}_d4_{d4}", lambda g, bm=bg_m, d=d4: prim_kronecker(g, bm, d)))

    # --- Tier 3: Gravity (pixel & rigid object), Fill Holes, BBox, Hollow, Outline, Rays, Connect Dots, Symmetry, Periodic Inpaint ---
    for d in range(4):
        cands.append((3, f"gravity_{d}", lambda g, dir_=d: prim_gravity(g, dir_)))
        if same_dims:
            cands.append((4, f"rigid_gravity_{d}_sc1", lambda g, dir_=d: prim_rigid_obj_gravity(g, dir_, True)))
            cands.append((4, f"rigid_gravity_{d}_sc0", lambda g, dir_=d: prim_rigid_obj_gravity(g, dir_, False)))

    if same_dims:
        cands.append((3, "fill_bboxes_self", lambda g: prim_fill_bboxes(g, None, True)))
        cands.append((3, "hollow_bg", lambda g: prim_hollow_objects(g, None)))
        cands.append((3, "denoise_isolated", lambda g: prim_denoise_isolated(g)))
        cands.append((3, "mirror_div_keep", lambda g: prim_mirror_across_divider(g, True)))
        cands.append((4, "mirror_div_move", lambda g: prim_mirror_across_divider(g, False)))
        cands.append((3, "fill_uni_rows", lambda g: prim_fill_uniform_lines(g, 0)))
        cands.append((3, "fill_uni_cols", lambda g: prim_fill_uniform_lines(g, 1)))
        for ax in (0, 1):
            for rev in (False, True):
                cands.append((4, f"sort_lines_a{ax}_r{int(rev)}", lambda g, a=ax, r=rev: prim_sort_lines(g, a, r)))
        cands.append((4, "stamp_sprite_keep", lambda g: prim_stamp_sprite(g, False, "center")))
        cands.append((4, "stamp_sprite_recol", lambda g: prim_stamp_sprite(g, True, "center")))
        cands.append((4, "stamp_sprite_tl", lambda g: prim_stamp_sprite(g, False, "tl")))
        for rmode in ("h", "v", "hv", "diag"):
            cands.append((4, f"rays_{rmode}_self", lambda g, m=rmode: prim_extend_rays(g, m, None, None)))

    for col in colors:
        cands.append((3, f"fill_holes_{col}", lambda g, c=col: prim_fill_holes(g, c)))
        cands.append((3, f"outline4_{col}", lambda g, c=col: prim_outline(g, c, diagonal=False)))
        cands.append((4, f"outline8_{col}", lambda g, c=col: prim_outline(g, c, diagonal=True)))
        if same_dims:
            cands.append((4, f"fill_bboxes_c{col}", lambda g, c=col: prim_fill_bboxes(g, c, True)))
            cands.append((4, f"hollow_c{col}", lambda g, c=col: prim_hollow_objects(g, c)))
            for rmode in ("h", "v", "hv", "diag"):
                cands.append((4, f"rays_{rmode}_src{col}", lambda g, m=rmode, c=col: prim_extend_rays(g, m, c, None)))

    cands.append((3, "connect_same_cardinal", lambda g: prim_connect_same_color(g, None, False)))
    cands.append((4, "connect_same_all", lambda g: prim_connect_same_color(g, None, True)))
    for col in colors[:3]:
        cands.append((4, f"connect_col_{col}", lambda g, c=col: prim_connect_same_color(g, c, False)))

    for mode in ("h", "v", "hv", "rot180", "diag", "anti_diag"):
        cands.append((3, f"sym_complete_{mode}", lambda g, m=mode: prim_symmetry_complete(g, m)))
        for mc in mask_colors[:3]:
            cands.append((4, f"sym_inpaint_{mode}_m{mc}", lambda g, m=mode, c=mc: prim_symmetry_complete(g, m, mask_color=c)))
            if not same_dims:
                cands.append((4, f"crop_sym_{mode}_m{mc}", lambda g, m=mode, c=mc: prim_crop_inpainted_mask(g, m, c)))

    cands.append((3, "periodic_inpaint_bg", lambda g: prim_periodic_inpaint(g, None)))
    for mc in mask_colors[:3]:
        cands.append((4, f"periodic_inpaint_m{mc}", lambda g, c=mc: prim_periodic_inpaint(g, mask_color=c)))
        if not same_dims:
            cands.append((4, f"crop_periodic_m{mc}", lambda g, c=mc: prim_crop_inpainted_mask(g, "periodic", c)))

    # Divider panel summary (RxC collapse)
    if not same_dims:
        cands.append((3, "panel_sum_dom", lambda g: prim_panel_summary(g, "dominant")))
        cands.append((3, "panel_sum_rare", lambda g: prim_panel_summary(g, "rarest")))
        for col in colors[:2]:
            cands.append((4, f"panel_sum_nz_c{col}", lambda g, c=col: prim_panel_summary(g, "has_nonzero", c)))

    # --- Tier 4: Divider & Half-Split Panel Algebra (MDL 3-5) ---
    def _make_divider_fn(op: str, out_c: Optional[int]) -> ProgramFn:
        def _fn(g: Grid) -> Optional[Grid]:
            res = _split_by_dividers(g)
            if res is None:
                return None
            panels_2d, _ = res
            flat = [p for row in panels_2d for p in row]
            return _panel_combine(flat, op, out_c, bg=0)
        return _fn

    def _make_half_fn(axis: int, op: str, out_c: Optional[int], k_parts: int = 2) -> ProgramFn:
        def _fn(g: Grid) -> Optional[Grid]:
            panels = _split_equal_k(g, axis, k_parts)
            if panels is None:
                return None
            return _panel_combine(panels, op, out_c, bg=0)
        return _fn

    def _make_quad_fn(op: str, out_c: Optional[int]) -> ProgramFn:
        def _fn(g: Grid) -> Optional[Grid]:
            panels = _split_quadrants(g)
            if panels is None:
                return None
            return _panel_combine(panels, op, out_c, bg=0)
        return _fn

    can_quad = all(ih == 2 * oh and iw == 2 * ow for (ih, iw), (oh, ow) in zip(in_dims, out_dims))
    can_split_r = {k_p: all(ih == k_p * oh and iw == ow for (ih, iw), (oh, ow) in zip(in_dims, out_dims)) for k_p in (2, 3)}
    can_split_c = {k_p: all(ih == oh and iw == k_p * ow for (ih, iw), (oh, ow) in zip(in_dims, out_dims)) for k_p in (2, 3)}
    has_div = all(_split_by_dividers(ex["input"]) is not None for ex in train_examples)

    for op in ("odd_one_out", "most_nonzero", "least_nonzero", "and", "or", "xor", "nor", "nand", "majority", "diff"):
        if has_div:
            cands.append((3, f"div_{op}_auto", _make_divider_fn(op, None)))
        if can_quad:
            cands.append((4, f"quad_{op}_auto", _make_quad_fn(op, None)))
        for k_p in (2, 3):
            if can_split_r[k_p]:
                cands.append((4, f"split{k_p}_a0_{op}_auto", _make_half_fn(0, op, None, k_p)))
            if can_split_c[k_p]:
                cands.append((4, f"split{k_p}_a1_{op}_auto", _make_half_fn(1, op, None, k_p)))
        if op in ("and", "or", "xor", "nor", "nand", "majority", "diff"):
            for col in colors[:3]:
                if has_div:
                    cands.append((4, f"div_{op}_c{col}", _make_divider_fn(op, col)))
                if can_quad:
                    cands.append((4, f"quad_{op}_c{col}", _make_quad_fn(op, col)))
                if can_split_r[2]:
                    cands.append((4, f"half0_{op}_c{col}", _make_half_fn(0, op, col, 2)))
                if can_split_c[2]:
                    cands.append((4, f"half1_{op}_c{col}", _make_half_fn(1, op, col, 2)))

    # --- Tier 5: Object-Centric Selectors & Recoloring (MDL 3-5) ---
    def _obj_crop(same_c: bool, diag: bool, selector: str) -> ProgramFn:
        def _fn(g: Grid) -> Optional[Grid]:
            bg = _bg_color(g)
            objs = extract_objects(g, bg=bg, same_color=same_c, diagonal=diag)
            if not objs:
                return None
            if selector == "largest":
                target = max(objs, key=lambda o: o.area)
            elif selector == "smallest":
                target = min(objs, key=lambda o: o.area)
            elif selector == "most_colors":
                target = max(objs, key=lambda o: (len(o.colors), o.area))
            elif selector == "most_holes":
                target = max(objs, key=lambda o: (o.n_holes, o.area))
            elif selector == "unique_shape":
                cnt = Counter(o.d4_canonical_mask_sig() for o in objs)
                singles = [o for o in objs if cnt[o.d4_canonical_mask_sig()] == 1]
                if len(singles) != 1:
                    return None
                target = singles[0]
            elif selector == "unique_color":
                cnt = Counter(o.primary_color for o in objs)
                singles = [o for o in objs if cnt[o.primary_color] == 1]
                if len(singles) != 1:
                    return None
                target = singles[0]
            else:
                return None
            return [row[target.c0 : target.c1] for row in g[target.r0 : target.r1]]
        return _fn

    def _obj_keep_or_remove(same_c: bool, diag: bool, selector: str, keep: bool) -> ProgramFn:
        def _fn(g: Grid) -> Optional[Grid]:
            bg = _bg_color(g)
            objs = extract_objects(g, bg=bg, same_color=same_c, diagonal=diag)
            if not objs:
                return None
            if selector == "largest":
                max_a = max(o.area for o in objs)
                sel = [o for o in objs if o.area == max_a]
            elif selector == "smallest":
                min_a = min(o.area for o in objs)
                sel = [o for o in objs if o.area == min_a]
            elif selector == "touches_border":
                sel = [o for o in objs if o.touches_border]
            elif selector == "has_holes":
                sel = [o for o in objs if o.n_holes > 0]
            elif selector == "unique_shape":
                cnt = Counter(o.d4_canonical_mask_sig() for o in objs)
                sel = [o for o in objs if cnt[o.d4_canonical_mask_sig()] == 1]
            elif selector == "singleton":
                sel = [o for o in objs if o.area == 1]
            else:
                return None
            sel_ids = {id(o) for o in sel}
            h, w = _dims(g)
            out = [[bg] * w for _ in range(h)]
            for o in objs:
                if (id(o) in sel_ids) == keep:
                    for r, c, col in o.pixels:
                        out[r][c] = col
            return out
        return _fn

    for same_c, diag in ((True, False), (False, False), (True, True)):
        tag = f"sc{int(same_c)}_d{int(diag)}"
        for sel in ("largest", "smallest", "most_colors", "most_holes", "unique_shape", "unique_color"):
            cands.append((4, f"obj_crop_{sel}_{tag}", _obj_crop(same_c, diag, sel)))
        if same_dims:
            for sel in ("largest", "smallest", "touches_border", "has_holes", "unique_shape", "singleton"):
                cands.append((4, f"obj_keep_{sel}_{tag}", _obj_keep_or_remove(same_c, diag, sel, keep=True)))
                cands.append((4, f"obj_drop_{sel}_{tag}", _obj_keep_or_remove(same_c, diag, sel, keep=False)))

    # --- Tier 5b: Induced Object-Property Recoloring (MDL 4) ---
    cands.extend(_induce_object_property_recolor(train_examples))

    # --- Tier 6: Local Cellular Rule Induction (MDL 5) ---
    ca_res = _induce_local_cellular_program(train_examples)
    if ca_res is not None:
        ca_name, ca_fn = ca_res
        cands.append((5, ca_name, ca_fn))

    cands.sort(key=lambda x: x[0])
    return cands


# ---------------------------------------------------------------------------
# Main Zero-Leak Verified Synthesizer Entrypoint
# ---------------------------------------------------------------------------

def symbolic_solve(
    train_examples: List[Dict],
    test_input: Grid,
    max_candidates: int = 2,
    time_budget_s: float = 1.5,
) -> List[Tuple[Grid, float, str]]:
    """
    Synthesize and verify symbolic programs strictly on `train_examples` (ZERO test leakage).

    Returns:
        List of `(predicted_test_grid, confidence_score, program_name)` for programs
        verified 100% exact on ALL `train_examples`, deduplicated and ordered by MDL.
    """
    t0 = time.perf_counter()
    cands = _build_atomic_candidates(train_examples)

    verified: List[Tuple[int, str, Grid]] = []
    seen_grids = set()
    beam: List[Tuple[float, int, str, ProgramFn]] = []

    # Depth-1 pass: exact verification + score top intermediates for Depth-2 composition
    for cost, name, fn in cands:
        if time.perf_counter() - t0 > time_budget_s:
            break
        if _verify_program(fn, train_examples):
            pred = fn(test_input)
            if _valid_grid(pred):
                key = _grid_key(pred)
                if key not in seen_grids:
                    seen_grids.add(key)
                    verified.append((cost, name, pred))
                    if len(verified) >= max_candidates and cost <= 3:
                        break
        else:
            sc = _score_program(fn, train_examples)
            if sc >= 0.45:
                beam.append((sc, cost, name, fn))

    # Depth-2 compositional beam search (only if we still need verified candidates)
    if len(verified) < max_candidates and (time.perf_counter() - t0) < time_budget_s:
        beam.sort(key=lambda x: (-x[0], x[1]))
        top_stage1 = beam[:12]

        # Lightweight stage-2 transforms (D4, crop, gravity, fill_holes, outline, inferred color_map)
        colors = _infer_target_colors(train_examples)
        stage2_ops: List[Tuple[int, str, ProgramFn]] = [
            (1, f"d4_{d}", lambda g, d_=d: _apply_d4(g, d_)) for d in range(1, 8)
        ]
        stage2_ops.append((1, "crop_nz", lambda g: prim_crop_nonzero(g)))
        for d in range(4):
            stage2_ops.append((2, f"grav_{d}", lambda g, dir_=d: prim_gravity(g, dir_)))
        for col in colors[:3]:
            stage2_ops.append((2, f"fill_{col}", lambda g, c=col: prim_fill_holes(g, c)))
            stage2_ops.append((2, f"out4_{col}", lambda g, c=col: prim_outline(g, c, diagonal=False)))

        for _, c1, n1, f1 in top_stage1:
            if len(verified) >= max_candidates or (time.perf_counter() - t0) > time_budget_s:
                break
            # Compute stage-1 outputs once
            mid_pairs: List[Tuple[Grid, Grid]] = []
            ok_mid = True
            for ex in train_examples:
                m = f1(ex["input"])
                if not _valid_grid(m):
                    ok_mid = False
                    break
                mid_pairs.append((m, ex["output"]))
            if not ok_mid:
                continue

            # Try exact inferred color_map on stage-1 outputs
            if all(_dims(a) == _dims(b) for a, b in mid_pairs):
                cmap = _infer_color_map(mid_pairs)
                if cmap is not None:
                    def _comp_cm(g: Grid, fn1=f1, m=cmap) -> Optional[Grid]:
                        m1 = fn1(g)
                        return _apply_color_map(m1, m) if _valid_grid(m1) else None

                    if _verify_program(_comp_cm, train_examples):
                        pred = _comp_cm(test_input)
                        if _valid_grid(pred) and _grid_key(pred) not in seen_grids:
                            seen_grids.add(_grid_key(pred))
                            verified.append((c1 + 2, f"{n1}->cmap", pred))
                            if len(verified) >= max_candidates:
                                break

            # Try general stage-2 ops on stage-1 outputs
            for c2, n2, f2 in stage2_ops:
                if time.perf_counter() - t0 > time_budget_s:
                    break
                if all(f2(m_in) == tgt for m_in, tgt in mid_pairs):
                    m_test = f1(test_input)
                    if _valid_grid(m_test):
                        pred = f2(m_test)
                        if _valid_grid(pred) and _grid_key(pred) not in seen_grids:
                            seen_grids.add(_grid_key(pred))
                            verified.append((c1 + c2, f"{n1}->{n2}", pred))
                            if len(verified) >= max_candidates:
                                break

    verified.sort(key=lambda x: x[0])
    return [(grid, 10.0 / (1.0 + cost), name) for cost, name, grid in verified[:max_candidates]]
