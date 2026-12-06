"""
Local RTX 4080 Training, TTT Evaluation, and Smoke Test for NEXUS v2.

Usage:
    python examples/train_local.py --mode smoke
    python examples/train_local.py --mode pretrain --steps 2000 --batch-size 16
    python examples/train_local.py --mode eval --checkpoint checkpoints_v2/nexus_v2_latest.pt --max-tasks 50
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F

from pear import (
    MAX_GRID_SIZE,
    GridTransform,
    ModelEMA,
    NEXUSv2,
    NEXUSv2Config,
    ProceduralARCGenerator,
    airv_vote,
    all_d4_transforms,
    build_muon_optimizer,
    build_nexus_model,
    build_ttt_optimizer,
    decode_grid,
    decode_grid_with_box,
    encode_grid,
    evaluate_tasks,
    grids_equal,
    load_arc_tasks,
    load_barc_datasets,
    load_extra_arc_datasets,
    make_loss_weights,
    sample_random_transform,
    symbolic_solve,
)
from pear.evaluator import grid_to_key, key_to_grid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NEXUS v2 Local RTX 4080 Trainer & Evaluator")
    p.add_argument("--mode", choices=["smoke", "pretrain", "eval"], default="smoke")

    # Model architecture & ablation flags
    p.add_argument("--arch", choices=["transformer", "unet2d"], default="transformer")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=768)
    p.add_argument("--n-latent-steps", type=int, default=2)
    p.add_argument("--n-sup-steps", type=int, default=4)
    p.add_argument("--n-puzzle-tokens", type=int, default=8)
    p.add_argument("--n-demos", type=int, default=3)
    p.add_argument("--no-mhc", action="store_true")
    p.add_argument("--no-engram", action="store_true")
    p.add_argument("--no-delta-mem", action="store_true")
    p.add_argument("--no-act", action="store_true")
    p.add_argument("--no-bidir", action="store_true")
    p.add_argument("--v25", action="store_true", help="Enable NEXUS v2.5 verified preset (demo-xattn + canvas-translate)")
    p.add_argument("--use-demo-xattn", action="store_true")
    p.add_argument("--use-spectral-fno", action="store_true")
    p.add_argument("--use-axial-nca", action="store_true")
    p.add_argument("--canvas-translate", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bidir-weight", type=float, default=0.2)
    p.add_argument("--bidir-warmup-steps", type=int, default=-1)
    p.add_argument("--bidir-every", type=int, default=2)
    p.add_argument("--families", type=str, default=None)
    p.add_argument("--real-arc-prob", type=float, default=0.30)
    p.add_argument("--extra-data-prob", type=float, default=0.35)
    p.add_argument("--barc-prob", type=float, default=0.30)
    p.add_argument("--barc-max-tasks", type=int, default=30000)
    p.add_argument("--changed-weight", type=float, default=2.0)
    p.add_argument("--dynamic-canvas", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--curriculum", action="store_true")

    # Optimization
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr-muon", type=float, default=0.015)
    p.add_argument("--lr-adam", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--compile", action="store_true")

    # Data & Checkpoint
    p.add_argument("--data-dir", type=str, default="arc_data")
    p.add_argument("--split", type=str, default="evaluation")
    p.add_argument("--output-dir", type=str, default="checkpoints_v2")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument(
        "--checkpoints",
        type=str,
        default=None,
        help="Comma-separated list of checkpoints for multi-model Pixel-PoE ensembling in eval mode",
    )
    p.add_argument(
        "--model-weights",
        type=str,
        default=None,
        help="Optional comma-separated ensemble weights matching --checkpoints (e.g. '1.0,0.9,0.35')",
    )
    p.add_argument(
        "--resume-eval",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save per-task eval progress to eval_progress.json and resume automatically if interrupted",
    )
    p.add_argument("--resume", type=str, default=None)
    p.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Warm-start model & EMA weights (strict=False, fresh optimizer, step=1) from a prior checkpoint",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-n-tasks", type=int, default=32)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--save-milestone-every", type=int, default=0)
    p.add_argument("--save-best", action=argparse.BooleanOptionalAction, default=True)

    # TTT & Evaluation
    p.add_argument("--max-tasks", type=int, default=50)
    p.add_argument("--ttt-steps", type=int, default=40)
    p.add_argument("--ttt-optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--ttt-muon-lr", type=float, default=5e-3)
    p.add_argument("--ttt-lr", type=float, default=1e-3)
    p.add_argument("--ttt-bidir-weight", type=float, default=0.15)
    p.add_argument("--ttt-color-perm-prob", type=float, default=0.5)
    p.add_argument("--ttt-mdl-lambda", type=float, default=0.0)
    p.add_argument("--ttt-changed-weight", type=float, default=1.0)
    p.add_argument(
        "--ttt-canvas-translate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable VARC random canvas translation during TTT and AIRV (only for canvas-translate-trained models)",
    )
    p.add_argument(
        "--ttt-demo-evidence",
        type=float,
        default=1.0,
        help="Weight for Bayesian demo-consistency view scoring in AIRV (+1.3%% PixAcc in A/B ablation)",
    )
    p.add_argument(
        "--ttt-aug-verify",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Verify TTT snapshot & early-stop on canonical + D4/color augmented LOO demos (+0.6%% PixAcc in A/B)",
    )
    p.add_argument("--ttt-verify-every", type=int, default=5)
    p.add_argument("--act-threshold", type=float, default=0.9)
    p.add_argument("--n-augments", type=int, default=8)
    p.add_argument("--voting", choices=["poe", "majority"], default="poe")
    p.add_argument("--use-symbolic", action="store_true", help="Combine NEXUS Neural with Moteur 3 NEXUS-Symbolic verifier")
    p.add_argument("--symbolic-only", action="store_true", help="Evaluate Moteur 3 NEXUS-Symbolic standalone (CPU)")
    args = p.parse_args()
    if args.v25:
        args.use_demo_xattn = True
        args.canvas_translate = True
    return args


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    return torch.device("cpu")


def _pack_demos(
    demos: List[Dict],
    max_demos: int,
    max_size: int = MAX_GRID_SIZE,
    rng: Optional[random.Random] = None,
    canvas_translate: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack up to `max_demos` `(input, output)` pairs into `[K, max_size, max_size]` + `[K]` mask."""
    d_in: List[torch.Tensor] = []
    d_out: List[torch.Tensor] = []
    mask: List[float] = []
    for i in range(max_demos):
        if i < len(demos):
            in_g = demos[i]["input"]
            out_g = demos[i]["output"]
            r0, c0 = 0, 0
            if canvas_translate and rng is not None:
                max_h = max(len(in_g), len(out_g))
                max_w = max(len(in_g[0]), len(out_g[0]))
                if max_size > max_h:
                    r0 = rng.randint(0, max_size - max_h)
                if max_size > max_w:
                    c0 = rng.randint(0, max_size - max_w)
            d_in.append(encode_grid(in_g, max_size=max_size, offset_r=r0, offset_c=c0))
            d_out.append(encode_grid(out_g, max_size=max_size, offset_r=r0, offset_c=c0))
            mask.append(1.0)
        else:
            d_in.append(torch.full((max_size, max_size), 10, dtype=torch.long))
            d_out.append(torch.full((max_size, max_size), 10, dtype=torch.long))
            mask.append(0.0)
    return torch.stack(d_in), torch.stack(d_out), torch.tensor(mask, dtype=torch.float32)


def _pair_max_dim(pair: Dict) -> int:
    return max(
        len(pair["input"]),
        len(pair["input"][0]),
        len(pair["output"]),
        len(pair["output"][0]),
    )


def _task_max_dim(task: Dict) -> int:
    all_p = task.get("train", []) + [p for p in task.get("test", []) if "output" in p]
    return max((_pair_max_dim(p) for p in all_p), default=MAX_GRID_SIZE)


def _sample_pretrain_batch(
    batch_size: int,
    n_demos: int,
    rng: random.Random,
    proc_gen: ProceduralARCGenerator,
    real_by_bucket: Dict[int, List[Tuple[int, Dict]]],
    concept_by_bucket: Dict[int, List[Tuple[int, Dict]]],
    rearc_by_bucket: Dict[int, List[Tuple[int, List[Dict]]]],
    num_tasks_cap: int,
    device: Optional[torch.device],
    allowed_fam_indices: Optional[List[int]] = None,
    real_arc_prob: float = 0.30,
    extra_data_prob: float = 0.35,
    barc_by_bucket: Optional[Dict[int, List[Tuple[int, Dict]]]] = None,
    barc_prob: float = 0.0,
    dynamic_canvas: bool = True,
    changed_weight: float = 2.0,
    canvas_translate: bool = False,
) -> Tuple[torch.Tensor, ...]:
    if dynamic_canvas:
        target_canvas = rng.choices([14, 22, 30], weights=[0.45, 0.35, 0.20])[0]
    else:
        target_canvas = MAX_GRID_SIZE

    real_pool = real_by_bucket.get(target_canvas, [])
    concept_pool = concept_by_bucket.get(target_canvas, [])
    rearc_pool = rearc_by_bucket.get(target_canvas, [])
    barc_pool = barc_by_bucket.get(target_canvas, []) if barc_by_bucket is not None else []

    raw_samples: List[Tuple[Dict, int]] = []
    actual_max_dim = 4

    for _ in range(batch_size):
        u = rng.random()
        has_extra = bool(concept_pool or rearc_pool)
        has_barc = bool(barc_pool) and barc_prob > 0.0
        eff_barc = barc_prob if has_barc else 0.0
        use_real = bool(real_pool) and real_arc_prob > 0.0 and u < real_arc_prob
        use_barc = (not use_real) and has_barc and u < (real_arc_prob + eff_barc)
        use_extra = (not use_real) and (not use_barc) and has_extra and extra_data_prob > 0.0 and u < (
            real_arc_prob + eff_barc + extra_data_prob
        )

        if use_real:
            idx_offset, raw_task = rng.choice(real_pool)
            tid = (proc_gen.num_families + idx_offset) % num_tasks_cap
        elif use_barc:
            idx_offset, raw_task = rng.choice(barc_pool)
            tid = (proc_gen.num_families + 2500 + idx_offset) % num_tasks_cap
        elif use_extra:
            use_rearc = bool(rearc_pool) and (not concept_pool or rng.random() < 0.75)
            if use_rearc:
                idx_offset, pair_pool = rng.choice(rearc_pool)
                k_pick = min(len(pair_pool), n_demos + 1)
                picked = rng.sample(pair_pool, k_pick)
                raw_task = {"train": picked[:-1], "test": [picked[-1]]}
                tid = (proc_gen.num_families + 1000 + idx_offset) % num_tasks_cap
            else:
                idx_offset, raw_task = rng.choice(concept_pool)
                tid = (proc_gen.num_families + 2000 + idx_offset) % num_tasks_cap
        else:
            best_task: Optional[Dict] = None
            best_tid = 0
            best_dim = 999
            for _try in range(8):
                fam_idx = rng.choice(allowed_fam_indices) if allowed_fam_indices else rng.randrange(proc_gen.num_families)
                cand_task, _ = proc_gen.sample_task(fam_idx)
                cand_dim = _task_max_dim(cand_task)
                if cand_dim <= target_canvas:
                    best_task = cand_task
                    best_tid = fam_idx % num_tasks_cap
                    best_dim = cand_dim
                    break
                if cand_dim < best_dim:
                    best_task = cand_task
                    best_tid = fam_idx % num_tasks_cap
                    best_dim = cand_dim
            raw_task = best_task
            tid = best_tid

        transform = sample_random_transform(rng, use_color_perm=True)
        aug_task = transform.apply_task(raw_task)
        actual_max_dim = max(actual_max_dim, _task_max_dim(aug_task))
        raw_samples.append((aug_task, tid))

    batch_canvas = MAX_GRID_SIZE if not dynamic_canvas else min(MAX_GRID_SIZE, max(target_canvas, actual_max_dim))

    inputs: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
    weights_out: List[torch.Tensor] = []
    weights_in: List[torch.Tensor] = []
    demo_ins: List[torch.Tensor] = []
    demo_outs: List[torch.Tensor] = []
    demo_masks: List[torch.Tensor] = []
    task_ids: List[int] = []

    for aug_task, tid in raw_samples:
        all_pairs = aug_task["train"] + [p for p in aug_task["test"] if "output" in p]
        q_idx = rng.randrange(len(all_pairs))
        pair = all_pairs[q_idx]
        other_pairs = [p for i, p in enumerate(all_pairs) if i != q_idx] or [pair]
        rng.shuffle(other_pairs)

        in_grid = pair["input"]
        out_grid = pair["output"]

        r0, c0 = 0, 0
        if canvas_translate and rng.random() < 0.75:
            max_h = max(len(in_grid), len(out_grid))
            max_w = max(len(in_grid[0]), len(out_grid[0]))
            if batch_canvas > max_h:
                r0 = rng.randint(0, batch_canvas - max_h)
            if batch_canvas > max_w:
                c0 = rng.randint(0, batch_canvas - max_w)

        inp_t = encode_grid(in_grid, max_size=batch_canvas, offset_r=r0, offset_c=c0)
        tgt_t = encode_grid(out_grid, max_size=batch_canvas, offset_r=r0, offset_c=c0)
        inputs.append(inp_t)
        targets.append(tgt_t)
        weights_out.append(
            make_loss_weights(
                len(out_grid),
                len(out_grid[0]),
                max_size=batch_canvas,
                input_grid=inp_t,
                target_grid=tgt_t,
                changed_weight=changed_weight,
                offset_r=r0,
                offset_c=c0,
            )
        )
        weights_in.append(
            make_loss_weights(
                len(in_grid),
                len(in_grid[0]),
                max_size=batch_canvas,
                input_grid=tgt_t,
                target_grid=inp_t,
                changed_weight=changed_weight,
                offset_r=r0,
                offset_c=c0,
            )
        )

        di, do, dm = _pack_demos(
            other_pairs[:n_demos],
            max_demos=n_demos,
            max_size=batch_canvas,
            rng=rng,
            canvas_translate=canvas_translate,
        )
        demo_ins.append(di)
        demo_outs.append(do)
        demo_masks.append(dm)
        task_ids.append(tid)

    batch_cpu = (
        torch.stack(inputs),
        torch.stack(targets),
        torch.stack(weights_out),
        torch.stack(weights_in),
        torch.stack(demo_ins),
        torch.stack(demo_outs),
        torch.stack(demo_masks),
        torch.tensor(task_ids, dtype=torch.long),
    )
    if device is None:
        return batch_cpu
    return tuple(t.to(device, non_blocking=True) for t in batch_cpu)


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _quick_zero_shot_val(
    model: NEXUSv2,
    ema: ModelEMA,
    args: argparse.Namespace,
    device: torch.device,
    step: int,
    n_val: int = 32,
    allowed_fam_indices: Optional[List[int]] = None,
    eval_arc: bool = True,
) -> Tuple[float, float, float, float]:
    """Fast zero-shot validation (no TTT) on procedural + ARC-eval tasks."""
    val_rng = random.Random(args.seed + 999)
    val_gen = ProceduralARCGenerator(seed=args.seed + 999)
    use_amp = device.type == "cuda"

    def eval_task_list(task_list: List[Dict]) -> Tuple[float, float]:
        if not task_list:
            return 0.0, 0.0
        pix_scores: List[float] = []
        exact_hits = 0
        for t in task_list:
            all_p = t["train"] + [p for p in t.get("test", []) if "output" in p]
            q = all_p[-1]
            demos = all_p[:-1] or [q]
            d_in, d_out, d_mask = _pack_demos(demos[: args.n_demos], max_demos=args.n_demos)
            inp_t = encode_grid(q["input"]).unsqueeze(0).to(device)
            tgt_t = encode_grid(q["output"]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_closed_loop(
                    inp_t,
                    demo_inputs=d_in.unsqueeze(0).to(device),
                    demo_outputs=d_out.unsqueeze(0).to(device),
                    demo_mask=d_mask.unsqueeze(0).to(device),
                    act_threshold=args.act_threshold,
                )
            logits = out["logits"][0].float()
            pred = logits.argmax(dim=-1)
            active = tgt_t < 10
            pix_scores.append(float((pred[active] == tgt_t[active]).float().mean().item()))
            pred_grid = decode_grid(pred, logits)
            if pred_grid == q["output"]:
                exact_hits += 1
        return sum(pix_scores) / len(pix_scores), exact_hits / len(task_list)

    if allowed_fam_indices:
        proc_list = [
            val_gen.sample_task(allowed_fam_indices[i % len(allowed_fam_indices)])[0]
            for i in range(n_val)
        ]
    else:
        proc_list = [val_gen.sample_task(i % val_gen.num_families)[0] for i in range(n_val)]

    arc_list: List[Dict] = []
    if eval_arc:
        try:
            ev_dict = load_arc_tasks(args.data_dir, split="evaluation")
            keys = sorted(ev_dict.keys())
            val_rng.shuffle(keys)
            arc_list = [ev_dict[k] for k in keys[:n_val]]
        except FileNotFoundError:
            pass

    was_training = model.training
    with ema.apply_to(model):
        model.eval()
        with torch.no_grad():
            p_pix, p_ex = eval_task_list(proc_list)
            a_pix, a_ex = eval_task_list(arc_list)
    if was_training:
        model.train()

    if eval_arc:
        print(
            f"[Val @ {step:5d}] proc_pix={100*p_pix:.1f}% proc_exact={100*p_ex:.1f}% | "
            f"arc_eval_pix={100*a_pix:.1f}% arc_eval_exact={100*a_ex:.1f}%",
            flush=True,
        )
    else:
        print(
            f"[Val @ {step:5d}] proc_pix={100*p_pix:.1f}% proc_exact={100*p_ex:.1f}%",
            flush=True,
        )
    return p_pix, p_ex, a_pix, a_ex


def run_pretrain(
    args: argparse.Namespace,
    model: NEXUSv2,
    device: torch.device,
    steps: int,
    save_path: Path,
) -> Path:
    rng = random.Random(args.seed)
    proc_gen = ProceduralARCGenerator(seed=args.seed)
    fam_name_to_idx = {name: i for i, (name, _) in enumerate(proc_gen.families)}

    explicit_fam_indices: Optional[List[int]] = None
    if args.families:
        requested = [s.strip() for s in args.families.split(",") if s.strip()]
        unknown = [s for s in requested if s not in fam_name_to_idx]
        if unknown:
            raise ValueError(
                f"Unknown family name(s): {unknown}. Available families: {list(fam_name_to_idx.keys())}"
            )
        explicit_fam_indices = [fam_name_to_idx[s] for s in requested]
        print(f"Restricting procedural sampling to {len(explicit_fam_indices)} families: {requested}", flush=True)

    easy_atomic_names = (
        "d4_symmetry",
        "color_swap",
        "gravity_direction",
        "translate_objects",
        "upscale_tile",
        "grid_tiling",
        "mirror_complete_h",
        "mirror_complete_v",
    )
    easy_atomic_indices = [fam_name_to_idx[n] for n in easy_atomic_names if n in fam_name_to_idx]
    all_atomic_indices = [i for i, (name, _) in enumerate(proc_gen.families) if not name.startswith("comp_")]

    real_tasks: List[Tuple[int, Dict]] = []
    if args.real_arc_prob > 0.0:
        try:
            train_dict = load_arc_tasks(args.data_dir, split="training")
            real_tasks = [(i, t) for i, t in enumerate(train_dict.values())]
            print(
                f"Loaded {len(real_tasks)} ARC training tasks + {proc_gen.num_families} procedural families.",
                flush=True,
            )
        except FileNotFoundError:
            print(f"ARC training tasks not found under '{args.data_dir}', using pure procedural tasks.", flush=True)
    else:
        print(f"Pure procedural mode ({proc_gen.num_families} families available, real_arc_prob=0.0).", flush=True)

    concept_tasks: List[Dict] = []
    re_arc_tasks: List[Dict] = []
    if args.extra_data_prob > 0.0:
        concept_tasks, re_arc_tasks = load_extra_arc_datasets(args.data_dir)
        if concept_tasks or re_arc_tasks:
            n_re_pairs = sum(len(t["pairs"]) for t in re_arc_tasks)
            print(
                f"Loaded extra zero-leak datasets: {len(concept_tasks)} ConceptARC tasks + "
                f"{len(re_arc_tasks)} RE-ARC task pools ({n_re_pairs} pairs).",
                flush=True,
            )

    barc_tasks: List[Dict] = []
    if args.barc_prob > 0.0:
        barc_tasks = load_barc_datasets(args.data_dir, max_tasks=args.barc_max_tasks)
        if barc_tasks:
            print(f"Loaded extra zero-leak BARC / ARC-Heavy dataset: {len(barc_tasks)} tasks.", flush=True)

    buckets = (14, 22, 30)
    real_by_bucket = {
        b: [(idx, t) for idx, t in real_tasks if _task_max_dim(t) <= b]
        for b in buckets
    }
    concept_by_bucket = {
        b: [(idx, t) for idx, t in enumerate(concept_tasks) if _task_max_dim(t) <= b]
        for b in buckets
    }
    barc_by_bucket = {
        b: [(idx, t) for idx, t in enumerate(barc_tasks) if _task_max_dim(t) <= b]
        for b in buckets
    }
    rearc_by_bucket: Dict[int, List[Tuple[int, List[Dict]]]] = {b: [] for b in buckets}
    for idx, r_entry in enumerate(re_arc_tasks):
        pairs = r_entry["pairs"]
        for b in buckets:
            sub = [p for p in pairs if _pair_max_dim(p) <= b]
            if len(sub) >= 4:
                rearc_by_bucket[b].append((idx, sub))

    if args.optimizer == "muon":
        optimizer = build_muon_optimizer(
            model,
            muon_lr=args.lr_muon,
            adam_lr=args.lr_adam,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_adam, weight_decay=args.weight_decay)

    base_lrs = [g["lr"] for g in optimizer.param_groups]
    ema = ModelEMA(model, decay=args.ema_decay)

    start_step = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if ckpt.get("ema") is not None:
            ema.load_state_dict(ckpt["ema"], device=device)
        if ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0)) + 1
        print(f"Resumed from {args.resume} at step {start_step}", flush=True)
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        src_state = dict(ckpt["model"])
        raw_ema = ckpt.get("ema")
        if isinstance(raw_ema, dict) and isinstance(raw_ema.get("shadow"), dict):
            src_state.update(raw_ema["shadow"])
        cur_state = model.state_dict()
        matched = {
            k: v.to(device=cur_state[k].device, dtype=cur_state[k].dtype)
            for k, v in src_state.items()
            if k in cur_state and cur_state[k].shape == v.shape
        }
        if not matched:
            raise RuntimeError(f"Warm-start from {args.init_from} matched 0 tensors!")
        missing, unexpected = model.load_state_dict(matched, strict=False)
        ema = ModelEMA(model, decay=args.ema_decay)
        print(
            f"Warm-started from {args.init_from} (prior step={ckpt.get('step', '?')}): "
            f"loaded {len(matched)}/{len(cur_state)} tensors, newly initialized={len(missing)}, skipped={len(unexpected)}",
            flush=True,
        )

    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    warmup_steps = max(1, min(100, steps // 10))
    eff_bidir_every = 1 if steps <= 50 else max(1, args.bidir_every)
    if args.bidir_warmup_steps < 0:
        bidir_delay = 0 if steps <= 50 else min(300, steps // 4)
        bidir_ramp = 0 if steps <= 50 else max(1, min(300, steps // 4))
    else:
        bidir_delay = args.bidir_warmup_steps
        bidir_ramp = max(1, min(300, steps // 4)) if bidir_delay > 0 else 0

    model.train()
    t0 = time.perf_counter()
    running_loss = 0.0
    running_fwd_loss = 0.0
    running_inv_loss = 0.0
    running_pix = 0.0
    running_exact = 0.0
    log_count = 0
    best_arc_score = (-1.0, -1.0)
    best_proc_score = (-1.0, -1.0)

    def _sampling_schedule(step_idx: int):
        if explicit_fam_indices is not None:
            return explicit_fam_indices, args.real_arc_prob, 0.0, 0.0
        if args.curriculum:
            progress = float(step_idx - 1) / float(max(1, steps))
            if progress < 0.20:
                return easy_atomic_indices, 0.0, 0.0, 0.0
            if progress < 0.50:
                return (
                    all_atomic_indices,
                    min(0.10, args.real_arc_prob),
                    min(0.20, args.extra_data_prob),
                    min(0.15, args.barc_prob),
                )
        return None, args.real_arc_prob, args.extra_data_prob, args.barc_prob

    use_prefetch = bool(args.prefetch and steps > 10)
    batch_q: Optional["queue.Queue[object]"] = None
    stop_evt = threading.Event()
    prefetch_thread: Optional[threading.Thread] = None

    if use_prefetch:
        batch_q = queue.Queue(maxsize=4)
        worker_rng = random.Random(args.seed + 1337)
        worker_proc = ProceduralARCGenerator(seed=args.seed + 1337)

        def _prefetch_worker() -> None:
            try:
                for st in range(start_step, steps + 1):
                    c_fams, c_real, c_extra, c_barc = _sampling_schedule(st)
                    for _ in range(args.grad_accum):
                        if stop_evt.is_set():
                            return
                        b_cpu = _sample_pretrain_batch(
                            args.batch_size,
                            args.n_demos,
                            worker_rng,
                            worker_proc,
                            real_by_bucket,
                            concept_by_bucket,
                            rearc_by_bucket,
                            model.config.num_tasks,
                            device=None,
                            allowed_fam_indices=c_fams,
                            real_arc_prob=c_real,
                            extra_data_prob=c_extra,
                            barc_by_bucket=barc_by_bucket,
                            barc_prob=c_barc,
                            dynamic_canvas=args.dynamic_canvas,
                            changed_weight=args.changed_weight,
                            canvas_translate=args.canvas_translate,
                        )
                        if device.type == "cuda":
                            b_cpu = tuple(t.pin_memory() for t in b_cpu)
                        while not stop_evt.is_set():
                            try:
                                batch_q.put(b_cpu, timeout=0.2)
                                break
                            except queue.Full:
                                continue
            except Exception as exc:
                batch_q.put(exc)

        prefetch_thread = threading.Thread(target=_prefetch_worker, daemon=True)
        prefetch_thread.start()

    try:
        for step in range(start_step, steps + 1):
            lr_mult = _cosine_lr_multiplier(step - 1, steps, warmup_steps)
            for g, base_lr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = base_lr * lr_mult

            if not model.config.use_bidirectional or args.bidir_weight <= 0.0:
                eff_bidir_w = 0.0
            elif step <= bidir_delay:
                eff_bidir_w = 0.0
            elif bidir_ramp > 0 and step < bidir_delay + bidir_ramp:
                eff_bidir_w = args.bidir_weight * float(step - bidir_delay) / float(bidir_ramp)
            else:
                eff_bidir_w = args.bidir_weight

            cur_fams, cur_real_prob, cur_extra_prob, cur_barc_prob = _sampling_schedule(step)

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_fwd_loss = 0.0
            step_inv_loss = 0.0
            step_pix = 0.0
            step_exact = 0.0

            for _ in range(args.grad_accum):
                if batch_q is not None:
                    item = batch_q.get()
                    if isinstance(item, Exception):
                        raise item
                    inp, tgt, lw_out, lw_in, d_in, d_out, d_mask, tids = tuple(
                        t.to(device, non_blocking=True) for t in item
                    )
                else:
                    inp, tgt, lw_out, lw_in, d_in, d_out, d_mask, tids = _sample_pretrain_batch(
                        args.batch_size,
                        args.n_demos,
                        rng,
                        proc_gen,
                        real_by_bucket,
                        concept_by_bucket,
                        rearc_by_bucket,
                        model.config.num_tasks,
                        device,
                        allowed_fam_indices=cur_fams,
                        real_arc_prob=cur_real_prob,
                        extra_data_prob=cur_extra_prob,
                        barc_by_bucket=barc_by_bucket,
                        barc_prob=cur_barc_prob,
                        dynamic_canvas=args.dynamic_canvas,
                        changed_weight=args.changed_weight,
                        canvas_translate=args.canvas_translate,
                    )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    y, z_grid = model.init_carry(inp.shape[0], inp.shape[1], inp.shape[2], device)
                    rule_tokens, task_sig, _ = model.encode_demos(d_in, d_out, demo_mask=d_mask)
                    demo_kv, demo_key_mask = model.encode_demo_spatial(d_in, d_out, demo_mask=d_mask)

                rule_det = rule_tokens.detach() if rule_tokens is not None else None
                demo_kv_det = demo_kv.detach() if demo_kv is not None else None
                n_sup = model.config.n_sup_steps
                w_sum = n_sup * (n_sup + 1) / 2.0
                micro_fwd = 0.0
                micro_inv = 0.0
                last_logits = None

                # [FWD] X -> Y with per-step Deep Supervision backward
                for s in range(n_sup):
                    w_s = float(s + 1) / w_sum
                    p_in = rule_tokens if (s == n_sup - 1) else rule_det
                    kv_in = demo_kv if (s == n_sup - 1) else demo_kv_det
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        step_out, y, z_grid = model.forward_step(
                            inp,
                            y,
                            z_grid,
                            task_ids=None if p_in is not None else tids,
                            puzzle_embeds=p_in,
                            target_grid=tgt,
                            loss_weights=lw_out,
                            direction=0,
                            demo_kv=kv_in,
                            demo_key_mask=demo_key_mask,
                        )
                        loss_s = step_out["loss"]

                    if not torch.isfinite(loss_s):
                        raise RuntimeError(f"Non-finite FWD loss at step {step} sup {s}: {loss_s.item()}")

                    (loss_s * (w_s / args.grad_accum)).backward()
                    micro_fwd += float(loss_s.item()) * w_s
                    last_logits = step_out["logits"]

                # [INV] Y -> X (Pilier 5 bidirectional cycle supervision, run every `bidir_every` steps)
                if eff_bidir_w > 0.0 and (step % eff_bidir_every == 0):
                    n_inv = max(1, n_sup // 2)
                    w_inv_sum = n_inv * (n_inv + 1) / 2.0
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        y_inv, z_inv = model.init_carry(tgt.shape[0], tgt.shape[1], tgt.shape[2], device)
                        rule_inv, _, _ = model.encode_demos(d_in, d_out, demo_mask=d_mask)
                        kv_inv_full, km_inv = model.encode_demo_spatial(d_in, d_out, demo_mask=d_mask)
                    rule_inv_det = rule_inv.detach() if rule_inv is not None else None
                    kv_inv_det = kv_inv_full.detach() if kv_inv_full is not None else None
                    for s_inv in range(n_inv):
                        w_i = float(s_inv + 1) / w_inv_sum
                        p_inv = rule_inv if (s_inv == n_inv - 1) else rule_inv_det
                        kv_inv = kv_inv_full if (s_inv == n_inv - 1) else kv_inv_det
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            inv_out, y_inv, z_inv = model.forward_step(
                                tgt,
                                y_inv,
                                z_inv,
                                task_ids=None if p_inv is not None else tids,
                                puzzle_embeds=p_inv,
                                target_grid=inp,
                                loss_weights=lw_in,
                                direction=1,
                                demo_kv=kv_inv,
                                demo_key_mask=km_inv,
                            )
                            loss_inv = inv_out["loss"]
                        if not torch.isfinite(loss_inv):
                            raise RuntimeError(f"Non-finite INV loss at step {step}: {loss_inv.item()}")
                        (loss_inv * (eff_bidir_w * w_i / args.grad_accum)).backward()
                        micro_inv += float(loss_inv.item()) * w_i

                micro_loss = micro_fwd + eff_bidir_w * micro_inv
                step_loss += micro_loss / args.grad_accum
                step_fwd_loss += micro_fwd / args.grad_accum
                step_inv_loss += micro_inv / args.grad_accum

                with torch.no_grad():
                    preds = last_logits.argmax(dim=-1)
                    active_mask = tgt < 10
                    pix_acc = (preds[active_mask] == tgt[active_mask]).float().mean().item()
                    exact_vec = (preds == tgt).all(dim=(1, 2))
                    exact_acc = exact_vec.float().mean().item()
                    step_pix += pix_acc / args.grad_accum
                    step_exact += exact_acc / args.grad_accum

                    if model.task_bank is not None and task_sig is not None and rule_det is not None and exact_vec.any():
                        model.task_bank.store(task_sig[exact_vec], rule_det[exact_vec])

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)

            running_loss += step_loss
            running_fwd_loss += step_fwd_loss
            running_inv_loss += step_inv_loss
            running_pix += step_pix
            running_exact += step_exact
            log_count += 1

            if step % args.log_every == 0 or step == steps:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                samples_s = (log_count * args.batch_size * args.grad_accum) / elapsed
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                print(
                    f"[Step {step:5d}/{steps}] "
                    f"loss={running_loss/log_count:.4f} (fwd={running_fwd_loss/log_count:.4f} inv={running_inv_loss/log_count:.4f}) | "
                    f"pix={100*running_pix/log_count:.1f}% | "
                    f"exact={100*running_exact/log_count:.1f}% | "
                    f"vram={vram_gb:.2f}GB | "
                    f"{samples_s:.1f} samples/s",
                    flush=True,
                )
                running_loss = 0.0
                running_fwd_loss = 0.0
                running_inv_loss = 0.0
                running_pix = 0.0
                running_exact = 0.0
                log_count = 0
                t0 = time.perf_counter()

            if args.val_every > 0 and (step % args.val_every == 0 or step == steps):
                do_eval_arc = not (explicit_fam_indices is not None and args.real_arc_prob <= 0.0)
                p_pix, p_ex, a_pix, a_ex = _quick_zero_shot_val(
                    model,
                    ema,
                    args,
                    device,
                    step=step,
                    n_val=args.val_n_tasks,
                    allowed_fam_indices=explicit_fam_indices,
                    eval_arc=do_eval_arc,
                )
                if args.save_best:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    if do_eval_arc and (a_ex, a_pix) > best_arc_score:
                        best_arc_score = (a_ex, a_pix)
                        best_arc_path = save_path.parent / "nexus_v2_best_arc.pt"
                        torch.save(
                            {
                                "model": model.state_dict(),
                                "ema": ema.state_dict(),
                                "config": asdict(model.config),
                                "canvas_translate": bool(args.canvas_translate),
                                "step": step,
                                "val_metrics": {
                                    "proc_pix": p_pix,
                                    "proc_exact": p_ex,
                                    "arc_eval_pix": a_pix,
                                    "arc_eval_exact": a_ex,
                                },
                            },
                            best_arc_path,
                        )
                        print(
                            f"[Best ARC Val @ {step:5d}] arc_eval_exact={100*a_ex:.1f}% "
                            f"arc_eval_pix={100*a_pix:.1f}% -> {best_arc_path.name}",
                            flush=True,
                        )
                    if (p_ex, p_pix) > best_proc_score:
                        best_proc_score = (p_ex, p_pix)
                        best_proc_path = save_path.parent / "nexus_v2_best_proc.pt"
                        torch.save(
                            {
                                "model": model.state_dict(),
                                "ema": ema.state_dict(),
                                "config": asdict(model.config),
                                "canvas_translate": bool(args.canvas_translate),
                                "step": step,
                                "val_metrics": {
                                    "proc_pix": p_pix,
                                    "proc_exact": p_ex,
                                },
                            },
                            best_proc_path,
                        )

            is_milestone = args.save_milestone_every > 0 and (step % args.save_milestone_every == 0)
            if step % args.save_every == 0 or step == steps or is_milestone:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                ckpt_payload = {
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": asdict(model.config),
                    "canvas_translate": bool(args.canvas_translate),
                    "step": step,
                }
                if step % args.save_every == 0 or step == steps:
                    torch.save(ckpt_payload, save_path)
                if is_milestone:
                    mile_path = save_path.parent / f"nexus_v2_step{step}.pt"
                    torch.save(ckpt_payload, mile_path)
                    print(f"Saved milestone checkpoint to {mile_path}", flush=True)
    finally:
        stop_evt.set()
        if batch_q is not None:
            while not batch_q.empty():
                try:
                    batch_q.get_nowait()
                except queue.Empty:
                    break
        if prefetch_thread is not None:
            prefetch_thread.join(timeout=2.0)

    print(f"Saved checkpoint to {save_path}", flush=True)
    return save_path


def _score_ttt_on_train(
    model: NEXUSv2,
    puzzle_embed_canonical: torch.Tensor,
    train_examples: List[Dict],
    n_demos: int,
    device: torch.device,
    use_amp: bool,
    act_threshold: Optional[float],
    canvas_size: int = MAX_GRID_SIZE,
) -> Tuple[float, float]:
    """Verify adapted model via leave-one-out accuracy on the task's `train_examples`."""
    was_training = model.training
    model.eval()
    exact_hits = 0
    pix_scores: List[float] = []
    with torch.no_grad():
        for q_idx, q_pair in enumerate(train_examples):
            other = [p for i, p in enumerate(train_examples) if i != q_idx] or [q_pair]
            d_in, d_out, d_mask = _pack_demos(other[:n_demos], max_demos=n_demos, max_size=canvas_size)
            inp_t = encode_grid(q_pair["input"], max_size=canvas_size).unsqueeze(0).to(device)
            tgt_t = encode_grid(q_pair["output"], max_size=canvas_size).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_closed_loop(
                    inp_t,
                    puzzle_embeds=puzzle_embed_canonical.detach(),
                    demo_inputs=d_in.unsqueeze(0).to(device),
                    demo_outputs=d_out.unsqueeze(0).to(device),
                    demo_mask=d_mask.unsqueeze(0).to(device),
                    act_threshold=act_threshold,
                )
            logits = out["logits"][0].float()
            pred = logits.argmax(dim=-1)
            active = tgt_t < 10
            pix_scores.append(float((pred[active] == tgt_t[active]).float().mean().item()))
            if decode_grid(pred, logits) == q_pair["output"]:
                exact_hits += 1
    if was_training:
        model.train()
    return exact_hits / max(len(train_examples), 1), sum(pix_scores) / max(len(pix_scores), 1)


def _score_view_demo_evidence(
    model: NEXUSv2,
    puzzle_param: Optional[torch.Tensor],
    aug_demos: List[Dict],
    n_demos: int,
    eval_canvas: int,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    """
    Zero-leak Bayesian view evidence: evaluate the adapted model (fast 2-step FWD pass)
    on up to 2 leave-one-out `aug_demos` pairs under the SAME AIRV transform `tfm`.
    Returns `(demo_exact_rate, demo_mean_lp)`.
    """
    pairs = aug_demos[:2]
    inps, tgts, d_ins, d_outs, d_masks = [], [], [], [], []
    for q_idx, q_pair in enumerate(pairs):
        other = [p for i, p in enumerate(aug_demos) if i != q_idx] or [q_pair]
        di, do, dm = _pack_demos(other[:n_demos], max_demos=n_demos, max_size=eval_canvas)
        inps.append(encode_grid(q_pair["input"], max_size=eval_canvas))
        tgts.append(encode_grid(q_pair["output"], max_size=eval_canvas))
        d_ins.append(di)
        d_outs.append(do)
        d_masks.append(dm)

    inp_b = torch.stack(inps).to(device)
    tgt_b = torch.stack(tgts).to(device)
    di_b = torch.stack(d_ins).to(device)
    do_b = torch.stack(d_outs).to(device)
    dm_b = torch.stack(d_masks).to(device)
    p_emb = puzzle_param.detach().expand(len(pairs), -1, -1) if puzzle_param is not None else None

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        y, z_grid = model.init_carry(len(pairs), eval_canvas, eval_canvas, device)
        base_r, _, _ = model.encode_demos(di_b, do_b, demo_mask=dm_b, use_task_bank=True)
        dkv, dkm = model.encode_demo_spatial(di_b, do_b, demo_mask=dm_b)
        if base_r is not None and p_emb is not None:
            eff_p = base_r + p_emb.to(dtype=base_r.dtype)
        else:
            eff_p = base_r if base_r is not None else p_emb
        logits = None
        for _ in range(2):
            so, y, z_grid = model.forward_step(
                inp_b, y, z_grid, puzzle_embeds=eff_p, direction=0, demo_kv=dkv, demo_key_mask=dkm
            )
            logits = so["logits"]

    logits_f = logits.float()
    log_p = F.log_softmax(logits_f, dim=-1)
    exact_hits = 0
    lps: List[float] = []
    for i, q_pair in enumerate(pairs):
        tgt_i = tgt_b[i]
        lp_i = log_p[i].gather(-1, tgt_i.unsqueeze(-1)).squeeze(-1)
        active = tgt_i < 10
        lps.append(float(lp_i[active].mean().item()))
        pred_i = logits_f[i].argmax(dim=-1)
        pred_g, _ = decode_grid_with_box(pred_i, logits_f[i], allow_offset=False)
        if pred_g == q_pair["output"]:
            exact_hits += 1
    return exact_hits / max(len(pairs), 1), sum(lps) / max(len(lps), 1)


def _normalize_view_weights(
    views: List[Tuple[Tuple[int, int], torch.Tensor, float]],
    scale: float = 1.0,
) -> List[Tuple[Tuple[int, int], torch.Tensor, float]]:
    """Softmax-normalize view scores within one model so each model contributes total weight `scale`."""
    if not views:
        return []
    raw_scores = [s for _, _, s in views]
    max_s = max(raw_scores)
    exps = [math.exp(max(min(s - max_s, 0.0), -50.0)) for s in raw_scores]
    denom = sum(exps) or 1.0
    return [(shape_key, deaug_lp, scale * (e / denom)) for (shape_key, deaug_lp, _), e in zip(views, exps)]


def _aggregate_weighted_pixel_poe(
    weighted_views: List[Tuple[Tuple[int, int], torch.Tensor, float]],
) -> List[Tuple[List[List[int]], float, int]]:
    """Aggregate pre-weighted de-augmented pixel log-prob maps by output shape."""
    if not weighted_views:
        return []
    by_shape: Dict[Tuple[int, int], List[object]] = {}
    for shape_key, deaug_lp, w in weighted_views:
        if shape_key not in by_shape:
            by_shape[shape_key] = [deaug_lp * w, w, 1]
        else:
            acc = by_shape[shape_key]
            acc[0] = acc[0] + deaug_lp * w
            acc[1] += w
            acc[2] += 1

    ranked: List[Tuple[List[List[int]], float, int]] = []
    for sum_lp, total_w, count in by_shape.values():
        grid = sum_lp.argmax(dim=-1).cpu().tolist()
        ranked.append((grid, float(total_w), int(count)))
    ranked.sort(key=lambda item: (item[1], item[2]), reverse=True)
    return ranked


def _aggregate_pixel_poe(
    views: List[Tuple[Tuple[int, int], torch.Tensor, float]],
) -> List[Tuple[List[List[int]], float, int]]:
    """Aggregate de-augmented pixel log-prob maps by output shape via softmax-weighted PoE."""
    return _aggregate_weighted_pixel_poe(_normalize_view_weights(views, scale=1.0))


def _finalize_ensemble_predictions(
    per_model_outputs: List[
        Tuple[
            List[Tuple[List[List[int]], float]],
            List[Tuple[Tuple[int, int], torch.Tensor, float]],
            List[Tuple[Tuple[int, int], torch.Tensor, float]],
        ]
    ],
    voting: str = "poe",
    model_weights: Optional[List[float]] = None,
) -> List[Tuple[List[List[int]], float]]:
    """
    Combine discrete AIRV votes and pixel-level log-prob maps from 1 or N models.
    When N == 1, matches single-model AIRV + Pixel-PoE bit-for-bit.
    When N >= 2, normalizes each model to weight `w_i / sum(w)` (equal `1/N` by default)
    before merging both discrete AIRV votes and pixel-level Product-of-Experts (Pixel-PoE).
    """
    if not per_model_outputs:
        return [([[0]], 1.0)]

    if len(per_model_outputs) == 1:
        candidates, p2_views, p1_views = per_model_outputs[0]
        p2_shapes = _aggregate_pixel_poe(p2_views)
        p1_shapes = _aggregate_pixel_poe(p1_views)
        airv_top = airv_vote(candidates, k=4, mode=voting)

        cand1 = airv_top[0]
        diverse_pool: List[List[List[int]]] = []
        if p2_shapes:
            diverse_pool.append(p2_shapes[0][0])
        diverse_pool.extend(airv_top[1:])
        if p1_shapes:
            diverse_pool.append(p1_shapes[0][0])
        if len(p2_shapes) > 1:
            diverse_pool.append(p2_shapes[1][0])

        cand2: Optional[List[List[int]]] = None
        for alt in diverse_pool:
            if not grids_equal(alt, cand1):
                cand2 = alt
                break
        if cand2 is not None:
            return [(cand1, 2.0), (cand2, 1.0)]
        return [(cand1, 1.0)]

    n_models = len(per_model_outputs)
    if model_weights is not None and len(model_weights) == n_models:
        raw_w = [max(0.0, float(w)) for w in model_weights]
        w_tot = sum(raw_w)
        norm_w = [w / w_tot for w in raw_w] if w_tot > 0.0 else [1.0 / float(n_models)] * n_models
    else:
        norm_w = [1.0 / float(n_models)] * n_models

    ens_freq: Dict[Tuple[Tuple[int, ...], ...], float] = {}
    ens_prob: Dict[Tuple[Tuple[int, ...], ...], float] = {}
    ens_hits: Dict[Tuple[Tuple[int, ...], ...], int] = {}
    all_p2_weighted: List[Tuple[Tuple[int, int], torch.Tensor, float]] = []
    all_p1_weighted: List[Tuple[Tuple[int, int], torch.Tensor, float]] = []
    per_model_top1_weighted: List[Tuple[float, List[List[int]]]] = []

    for (candidates, p2_views, p1_views), m_w in zip(per_model_outputs, norm_w):
        if m_w <= 0.0:
            continue
        if candidates:
            m_top = airv_vote(candidates, k=2, mode=voting)
            per_model_top1_weighted.append((m_w, m_top[0]))
            raw_scores = [float(s) for _, s in candidates]
            max_s = max(raw_scores)
            exps = [math.exp(max(min(s - max_s, 0.0), -50.0)) for s in raw_scores]
            denom = sum(exps) or 1.0
            n_c = float(len(candidates))
            for (grid, _), e in zip(candidates, exps):
                key = grid_to_key(grid)
                ens_freq[key] = ens_freq.get(key, 0.0) + m_w / n_c
                ens_prob[key] = ens_prob.get(key, 0.0) + m_w * (e / denom)
                ens_hits[key] = ens_hits.get(key, 0) + 1
        all_p2_weighted.extend(_normalize_view_weights(p2_views, scale=m_w))
        all_p1_weighted.extend(_normalize_view_weights(p1_views, scale=m_w))

    per_model_top1_weighted.sort(key=lambda x: x[0], reverse=True)
    per_model_top1 = [g for _, g in per_model_top1_weighted]

    def _ens_rank(k: Tuple[Tuple[int, ...], ...]) -> Tuple[float, int]:
        if voting == "majority":
            return (ens_freq[k], ens_hits[k])
        return (0.5 * ens_freq[k] + 0.5 * ens_prob[k], ens_hits[k])

    ranked_keys = sorted(ens_freq.keys(), key=_ens_rank, reverse=True)
    ens_airv_top = [key_to_grid(k) for k in ranked_keys[:4]] if ranked_keys else [[[0]]]
    ens_p2_shapes = _aggregate_weighted_pixel_poe(all_p2_weighted)
    ens_p1_shapes = _aggregate_weighted_pixel_poe(all_p1_weighted)

    cand1 = ens_airv_top[0]
    diverse_pool = []
    if ens_p2_shapes:
        diverse_pool.append(ens_p2_shapes[0][0])
    diverse_pool.extend(ens_airv_top[1:])
    diverse_pool.extend(per_model_top1)
    if ens_p1_shapes:
        diverse_pool.append(ens_p1_shapes[0][0])
    if len(ens_p2_shapes) > 1:
        diverse_pool.append(ens_p2_shapes[1][0])

    cand2 = None
    for alt in diverse_pool:
        if not grids_equal(alt, cand1):
            cand2 = alt
            break

    if cand2 is not None:
        return [(cand1, 2.0), (cand2, 1.0)]
    return [(cand1, 1.0)]


def _ttt_collect_views(
    model: NEXUSv2,
    base_state: Dict[str, torch.Tensor],
    train_examples: List[Dict],
    test_input: List[List[int]],
    args: argparse.Namespace,
    device: torch.device,
    rng: random.Random,
    cache: Dict[str, Tuple[Dict[str, torch.Tensor], torch.Tensor]],
    allow_canvas_translate: bool = False,
) -> Tuple[
    List[Tuple[List[List[int]], float]],
    List[Tuple[Tuple[int, int], torch.Tensor, float]],
    List[Tuple[Tuple[int, int], torch.Tensor, float]],
]:
    """
    Adapt rule embeddings + model weights on `train_examples` via regularized
    Leave-One-Out TTT, then collect Closed-Loop Bidirectional AIRV candidates and
    CPU pixel log-prob maps over D4 (+ optional VARC canvas translation) views.
    """
    model.load_state_dict(base_state)
    use_amp = device.type == "cuda"
    model_translate = bool(getattr(args, "ttt_canvas_translate", False) and allow_canvas_translate)
    task_sig = json.dumps(train_examples, sort_keys=True)

    max_scale = max(
        max(
            len(ex["output"]) / max(len(ex["input"]), 1),
            len(ex["output"][0]) / max(len(ex["input"][0]), 1),
        )
        for ex in train_examples
    )
    if args.dynamic_canvas:
        max_train_dim = max(_pair_max_dim(ex) for ex in train_examples)
        max_test_in = max(len(test_input), len(test_input[0]))
        pad_margin = 4 if model_translate else 2
        ttt_canvas = min(MAX_GRID_SIZE, max(12, max_train_dim + pad_margin))
        eval_canvas = min(
            MAX_GRID_SIZE,
            max(ttt_canvas, int(math.ceil(max_test_in * max(1.0, max_scale))) + pad_margin),
        )
    else:
        ttt_canvas = MAX_GRID_SIZE
        eval_canvas = MAX_GRID_SIZE

    def _encode_episode(aug_demos: List[Dict], q_idx: int, use_translate: bool = False):
        q_pair = aug_demos[q_idx]
        other = [p for i, p in enumerate(aug_demos) if i != q_idx] or [q_pair]
        r0, c0 = 0, 0
        if use_translate and rng.random() < 0.5:
            max_h = max(len(q_pair["input"]), len(q_pair["output"]))
            max_w = max(len(q_pair["input"][0]), len(q_pair["output"][0]))
            if ttt_canvas > max_h:
                r0 = rng.randint(0, ttt_canvas - max_h)
            if ttt_canvas > max_w:
                c0 = rng.randint(0, ttt_canvas - max_w)
        d_in, d_out, d_mask = _pack_demos(
            other[: args.n_demos],
            max_demos=args.n_demos,
            max_size=ttt_canvas,
            rng=rng if use_translate else None,
            canvas_translate=use_translate,
        )
        inp_e = encode_grid(q_pair["input"], max_size=ttt_canvas, offset_r=r0, offset_c=c0)
        tgt_e = encode_grid(q_pair["output"], max_size=ttt_canvas, offset_r=r0, offset_c=c0)
        return (
            inp_e,
            tgt_e,
            make_loss_weights(
                len(q_pair["output"]),
                len(q_pair["output"][0]),
                max_size=ttt_canvas,
                input_grid=inp_e,
                target_grid=tgt_e,
                changed_weight=args.ttt_changed_weight,
                offset_r=r0,
                offset_c=c0,
            ),
            make_loss_weights(
                len(q_pair["input"]),
                len(q_pair["input"][0]),
                max_size=ttt_canvas,
                input_grid=tgt_e,
                target_grid=inp_e,
                changed_weight=args.ttt_changed_weight,
                offset_r=r0,
                offset_c=c0,
            ),
            d_in,
            d_out,
            d_mask,
        )

    puzzle_param: Optional[nn.Parameter] = None
    if args.ttt_steps > 0:
        if task_sig in cache:
            cached_state_cpu, cached_puzzle_cpu = cache[task_sig]
            model.load_state_dict({k: v.to(device) for k, v in cached_state_cpu.items()})
            puzzle_param = nn.Parameter(cached_puzzle_cpu.to(device), requires_grad=False)
        else:
            init_scale = 0.0 if model.config.use_delta_memory else 0.02
            puzzle_param = nn.Parameter(
                torch.randn(1, model.config.n_puzzle_tokens, model.config.d_model, device=device) * init_scale
            )

            canon_episodes = [_encode_episode(train_examples, q_idx, use_translate=False) for q_idx in range(len(train_examples))]
            aug_episodes = []
            n_aug_pool = max(24, args.ttt_steps * 2)
            for idx in range(n_aug_pool):
                tfm = sample_random_transform(
                    rng,
                    use_color_perm=(args.ttt_color_perm_prob > 0.0),
                    color_perm_prob=args.ttt_color_perm_prob,
                )
                aug_demos = [{"input": tfm.apply(ex["input"]), "output": tfm.apply(ex["output"])} for ex in train_examples]
                aug_episodes.append(_encode_episode(aug_demos, idx % len(aug_demos), use_translate=model_translate))

            model.train()
            opt = build_ttt_optimizer(
                model,
                extra_params=[puzzle_param],
                optimizer_type=args.ttt_optimizer,
                muon_lr=args.ttt_muon_lr,
                adam_lr=args.ttt_lr,
                extra_lr=args.ttt_lr * 5.0,
                weight_decay=0.01,
            )
            base_lrs = [g["lr"] for g in opt.param_groups]
            base_params_gpu = (
                {k: v.detach().clone().to(device) for k, v in model.named_parameters()}
                if args.ttt_mdl_lambda > 0.0
                else {}
            )
            batch_sz = 8
            n_sup = model.config.n_sup_steps
            w_sum = n_sup * (n_sup + 1) / 2.0
            min_early_steps = max(3, args.ttt_steps // 4)
            use_aug_verify = bool(getattr(args, "ttt_aug_verify", False))
            aug_val_sets: List[List[Dict]] = []
            if use_aug_verify:
                val_rng = random.Random(args.seed + 777)
                for d4_v in (1, 4):
                    tfm_v = GridTransform(d4_id=d4_v, color_perm=None)
                    aug_val_sets.append(
                        [{"input": tfm_v.apply(ex["input"]), "output": tfm_v.apply(ex["output"])} for ex in train_examples]
                    )
                tfm_c = sample_random_transform(val_rng, use_color_perm=True, color_perm_prob=1.0)
                aug_val_sets.append(
                    [{"input": tfm_c.apply(ex["input"]), "output": tfm_c.apply(ex["output"])} for ex in train_examples]
                )
            best_score: Tuple[float, ...] = (-1.0, -1.0, -1.0)
            best_model_state_cpu: Optional[Dict[str, torch.Tensor]] = None
            best_puzzle_cpu: Optional[torch.Tensor] = None

            for t_step in range(args.ttt_steps):
                progress = float(t_step) / float(max(1, args.ttt_steps - 1))
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
                for g, b_lr in zip(opt.param_groups, base_lrs):
                    g["lr"] = b_lr * lr_mult

                n_canon = min(2, batch_sz)
                items = [rng.choice(canon_episodes) for _ in range(n_canon)] + [
                    rng.choice(aug_episodes) for _ in range(batch_sz - n_canon)
                ]

                inp = torch.stack([b[0] for b in items]).to(device)
                tgt = torch.stack([b[1] for b in items]).to(device)
                lw_out = torch.stack([b[2] for b in items]).to(device)
                lw_in = torch.stack([b[3] for b in items]).to(device)
                d_in = torch.stack([b[4] for b in items]).to(device)
                d_out = torch.stack([b[5] for b in items]).to(device)
                d_mask = torch.stack([b[6] for b in items]).to(device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    y, z_grid = model.init_carry(batch_sz, inp.shape[1], inp.shape[2], device)
                    base_rule, _, _ = model.encode_demos(d_in, d_out, demo_mask=d_mask, use_task_bank=True)
                    demo_kv, demo_km = model.encode_demo_spatial(d_in, d_out, demo_mask=d_mask)

                demo_kv_det = demo_kv.detach() if demo_kv is not None else None
                any_valid = False
                for s in range(n_sup):
                    w_s = float(s + 1) / w_sum
                    kv_in = demo_kv if (s == n_sup - 1) else demo_kv_det
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        if base_rule is not None:
                            b_part = base_rule if (s == n_sup - 1) else base_rule.detach()
                            eff_p = b_part + puzzle_param.expand(batch_sz, -1, -1)
                        else:
                            eff_p = puzzle_param[0]
                        step_out, y, z_grid = model.forward_step(
                            inp,
                            y,
                            z_grid,
                            puzzle_embeds=eff_p,
                            target_grid=tgt,
                            loss_weights=lw_out,
                            direction=0,
                            demo_kv=kv_in,
                            demo_key_mask=demo_km,
                        )
                        loss_s = step_out["loss"]
                    if torch.isfinite(loss_s):
                        (loss_s * w_s).backward()
                        any_valid = True

                if model.config.use_bidirectional and args.ttt_bidir_weight > 0.0:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        y_inv, z_inv = model.init_carry(batch_sz, tgt.shape[1], tgt.shape[2], device)
                        base_inv, _, _ = model.encode_demos(d_in, d_out, demo_mask=d_mask, use_task_bank=True)
                        kv_inv, km_inv = model.encode_demo_spatial(d_in, d_out, demo_mask=d_mask)
                        eff_inv = (
                            base_inv + puzzle_param.expand(batch_sz, -1, -1)
                            if base_inv is not None
                            else puzzle_param[0]
                        )
                        inv_out, _, _ = model.forward_step(
                            tgt,
                            y_inv,
                            z_inv,
                            puzzle_embeds=eff_inv,
                            target_grid=inp,
                            loss_weights=lw_in,
                            direction=1,
                            demo_kv=kv_inv,
                            demo_key_mask=km_inv,
                        )
                        loss_inv = inv_out["loss"]
                    if torch.isfinite(loss_inv):
                        (loss_inv * args.ttt_bidir_weight).backward()
                        any_valid = True

                if any_valid:
                    if args.ttt_mdl_lambda > 0.0 and base_params_gpu:
                        # CompressARC-inspired MDL proximal anchor toward pretrained weights
                        with torch.no_grad():
                            for pname, p in model.named_parameters():
                                if p.grad is not None and pname in base_params_gpu:
                                    p.grad.add_(p.data - base_params_gpu[pname], alpha=args.ttt_mdl_lambda)
                    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [puzzle_param], 1.0)
                    opt.step()

                # Verifiable TTT: check canonical (+ optional D4/color augmented) LOO accuracy
                if args.ttt_verify_every > 0 and (
                    (t_step + 1) % args.ttt_verify_every == 0 or t_step == args.ttt_steps - 1
                ):
                    train_exact, train_pix = _score_ttt_on_train(
                        model,
                        puzzle_param,
                        train_examples,
                        args.n_demos,
                        device,
                        use_amp,
                        args.act_threshold,
                        canvas_size=ttt_canvas,
                    )
                    if use_aug_verify and aug_val_sets:
                        a_ex_sum = 0.0
                        a_px_sum = 0.0
                        for a_set in aug_val_sets:
                            ae, ap = _score_ttt_on_train(
                                model,
                                puzzle_param,
                                a_set,
                                args.n_demos,
                                device,
                                use_amp,
                                args.act_threshold,
                                canvas_size=ttt_canvas,
                            )
                            a_ex_sum += ae
                            a_px_sum += ap
                        aug_ex = a_ex_sum / len(aug_val_sets)
                        aug_px = a_px_sum / len(aug_val_sets)
                        cur_score: Tuple[float, ...] = (train_exact + aug_ex, train_exact, 0.5 * train_pix + 0.5 * aug_px)
                        can_stop = train_exact >= 1.0 and aug_ex >= 1.0 and (t_step + 1) >= min_early_steps
                    else:
                        cur_score = (train_exact, train_pix, 0.0)
                        can_stop = train_exact >= 1.0 and (t_step + 1) >= min_early_steps

                    if cur_score > best_score:
                        best_score = cur_score
                        best_model_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_puzzle_cpu = puzzle_param.detach().cpu().clone()
                    if can_stop:
                        break

            if best_model_state_cpu is not None and best_puzzle_cpu is not None:
                cache[task_sig] = (best_model_state_cpu, best_puzzle_cpu)
                model.load_state_dict({k: v.to(device) for k, v in best_model_state_cpu.items()})
                with torch.no_grad():
                    puzzle_param.copy_(best_puzzle_cpu.to(device))
            else:
                cache[task_sig] = (
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    puzzle_param.detach().cpu().clone(),
                )

    # Closed-Loop Bidirectional AIRV + Pixel-Level PoE Inference
    model.eval()
    d4_list = all_d4_transforms()
    transforms: List[GridTransform] = [
        d4_list[i] if i < 8 else sample_random_transform(rng, use_color_perm=True)
        for i in range(args.n_augments)
    ]

    candidates: List[Tuple[List[List[int]], float]] = []
    p2_views: List[Tuple[Tuple[int, int], torch.Tensor, float]] = []
    p1_views: List[Tuple[Tuple[int, int], torch.Tensor, float]] = []

    with torch.no_grad():
        for view_idx, tfm in enumerate(transforms):
            aug_in = tfm.apply(test_input)
            aug_demos = [
                {"input": tfm.apply(ex["input"]), "output": tfm.apply(ex["output"])}
                for ex in train_examples
            ]
            r0, c0 = 0, 0
            if model_translate and view_idx >= 8:
                est_h = max(len(aug_in), int(math.ceil(len(aug_in) * max(1.0, max_scale))))
                est_w = max(len(aug_in[0]), int(math.ceil(len(aug_in[0]) * max(1.0, max_scale))))
                if eval_canvas > est_h:
                    r0 = rng.randint(0, eval_canvas - est_h)
                if eval_canvas > est_w:
                    c0 = rng.randint(0, eval_canvas - est_w)
            is_shifted = (r0 > 0) or (c0 > 0)

            d_in_1, d_out_1, d_mask_1 = _pack_demos(
                aug_demos[: max(args.n_demos, len(aug_demos))],
                max_demos=max(args.n_demos, len(aug_demos)),
                max_size=eval_canvas,
                rng=rng if is_shifted else None,
                canvas_translate=is_shifted,
            )
            inp_t = encode_grid(aug_in, max_size=eval_canvas, offset_r=r0, offset_c=c0).unsqueeze(0).to(device)
            p_emb = puzzle_param.detach() if puzzle_param is not None else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_closed_loop(
                    inp_t,
                    puzzle_embeds=p_emb,
                    demo_inputs=d_in_1.unsqueeze(0).to(device),
                    demo_outputs=d_out_1.unsqueeze(0).to(device),
                    demo_mask=d_mask_1.unsqueeze(0).to(device),
                    act_threshold=args.act_threshold,
                )
            logits = out["logits"][0].float()
            pred_tokens = logits.argmax(dim=-1)
            pred_grid, (pr0, pc0, pr1, pc1) = decode_grid_with_box(pred_tokens, logits, allow_offset=is_shifted)

            log_probs = F.log_softmax(logits[pr0:pr1, pc0:pc1, :], dim=-1)
            chosen = pred_tokens[pr0:pr1, pc0:pc1].unsqueeze(-1)
            mean_fwd_lp = float(log_probs.gather(-1, chosen).mean().item())
            cycle_ll = float(out["cycle_ll"][0].item()) if model.config.use_bidirectional else 0.0
            halt_prob = float(out["halt_prob"][0].item())
            canon_bonus = 0.05 if (tfm.d4_id == 0 and tfm.color_perm is None and not is_shifted) else 0.0
            demo_ev_w = float(getattr(args, "ttt_demo_evidence", 0.0))
            ev_bonus = 0.0
            if demo_ev_w > 0.0:
                d_ex, d_lp = _score_view_demo_evidence(
                    model, puzzle_param, aug_demos, args.n_demos, eval_canvas, device, use_amp
                )
                ev_bonus = demo_ev_w * (d_lp + 0.5 * d_ex)

            score = mean_fwd_lp + 0.5 * cycle_ll + 0.25 * halt_prob + canon_bonus + ev_bonus
            deaug_grid = tfm.inverse(pred_grid)
            candidates.append((deaug_grid, score))

            color_lp = F.log_softmax(logits[pr0:pr1, pc0:pc1, :10], dim=-1)
            deaug_lp = tfm.inverse_tensor(color_lp).detach().cpu()
            p2_views.append(((deaug_lp.shape[0], deaug_lp.shape[1]), deaug_lp, score))

            if out.get("logits_pass1") is not None:
                logits_1 = out["logits_pass1"][0].float()
                p1_tok = logits_1.argmax(dim=-1)
                _, (p1r0, p1c0, p1r1, p1c1) = decode_grid_with_box(p1_tok, logits_1, allow_offset=is_shifted)
                lp1 = F.log_softmax(logits_1[p1r0:p1r1, p1c0:p1c1, :], dim=-1)
                mean_lp1 = float(lp1.gather(-1, p1_tok[p1r0:p1r1, p1c0:p1c1].unsqueeze(-1)).mean().item())
                p1_score = mean_lp1 + 0.5 * cycle_ll + 0.25 * halt_prob + canon_bonus + ev_bonus
                deaug_p1_lp = tfm.inverse_tensor(
                    F.log_softmax(logits_1[p1r0:p1r1, p1c0:p1c1, :10], dim=-1)
                ).detach().cpu()
                p1_views.append(((deaug_p1_lp.shape[0], deaug_p1_lp.shape[1]), deaug_p1_lp, p1_score))

    return candidates, p2_views, p1_views


def _ttt_and_predict(
    model: NEXUSv2,
    base_state: Dict[str, torch.Tensor],
    train_examples: List[Dict],
    test_input: List[List[int]],
    args: argparse.Namespace,
    device: torch.device,
    rng: random.Random,
    cache: Dict[str, Tuple[Dict[str, torch.Tensor], torch.Tensor]],
    allow_canvas_translate: bool = False,
) -> List[Tuple[List[List[int]], float]]:
    """Single-model TTT + AIRV + Pixel-PoE prediction wrapper."""
    views = _ttt_collect_views(
        model,
        base_state,
        train_examples,
        test_input,
        args,
        device,
        rng,
        cache,
        allow_canvas_translate=allow_canvas_translate,
    )
    return _finalize_ensemble_predictions([views], voting=args.voting)


def _load_eval_member(
    checkpoint_path: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[NEXUSv2, Dict[str, torch.Tensor], bool]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = NEXUSv2Config(**ckpt["config"])
    model = build_nexus_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    if "ema" in ckpt and ckpt["ema"] is not None:
        ema = ModelEMA(model, decay=args.ema_decay)
        ema.load_state_dict(ckpt["ema"], device=device)
        with ema.apply_to(model):
            base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    can_translate = bool(ckpt.get("canvas_translate", cfg.use_demo_xattn))
    print(
        f"Loaded eval checkpoint: {checkpoint_path.name} "
        f"(arch={cfg.arch}, step={ckpt.get('step', '?')}, params={model.count_parameters()/1e6:.2f}M, "
        f"demo_xattn={cfg.use_demo_xattn}, can_translate={can_translate})",
        flush=True,
    )
    return model, base_state, can_translate


def run_eval(
    args: argparse.Namespace,
    checkpoint_paths: List[Path],
    device: torch.device,
) -> Dict:
    members: List[Tuple[NEXUSv2, Dict[str, torch.Tensor], bool]] = []
    caches: List[Dict[str, Tuple[Dict[str, torch.Tensor], torch.Tensor]]] = []
    if not args.symbolic_only:
        for cp in checkpoint_paths:
            members.append(_load_eval_member(cp, args, device))
            caches.append({})

    model_weights: Optional[List[float]] = None
    if getattr(args, "model_weights", None):
        model_weights = [float(x.strip()) for x in args.model_weights.split(",") if x.strip()]
        if members and len(model_weights) != len(members):
            raise ValueError(
                f"--model-weights length ({len(model_weights)}) must match --checkpoints ({len(members)})"
            )
        print(f"Using ensemble model weights: {model_weights}", flush=True)

    tasks = load_arc_tasks(args.data_dir, split=args.split)
    if args.max_tasks is not None:
        keys = sorted(tasks.keys())[: args.max_tasks]
        tasks = {k: tasks[k] for k in keys}

    rng = random.Random(args.seed)
    total_pairs = sum(len(t.get("test", [])) for t in tasks.values())
    progress_state = {"done": 0}
    t0 = time.perf_counter()

    def predict_fn(train_examples: List[Dict], test_input: List[List[int]]):
        try:
            sym_cands: List[Tuple[List[List[int]], float, str]] = []
            if args.use_symbolic or args.symbolic_only:
                sym_cands = symbolic_solve(train_examples, test_input, max_candidates=2)

            if args.symbolic_only:
                out = [(g, sc) for g, sc, _ in sym_cands] if sym_cands else [(test_input, 0.0)]
            else:
                per_model_outputs = []
                for (m_model, m_base, m_can_trans), m_cache in zip(members, caches):
                    per_model_outputs.append(
                        _ttt_collect_views(
                            m_model,
                            m_base,
                            train_examples,
                            test_input,
                            args,
                            device,
                            rng,
                            m_cache,
                            allow_canvas_translate=m_can_trans,
                        )
                    )
                neural_out = _finalize_ensemble_predictions(
                    per_model_outputs, voting=args.voting, model_weights=model_weights
                )
                if sym_cands:
                    # Pass@1 = 100%-demo-verified Symbolic; Pass@2 = first distinct Neural (or Symbolic #2)
                    cand1 = sym_cands[0][0]
                    cand2: Optional[List[List[int]]] = None
                    # If Neural Pass@1 agrees with Symbolic #1 and Symbolic has a distinct #2, prefer Symbolic #2
                    if neural_out and grids_equal(neural_out[0][0], cand1) and len(sym_cands) > 1:
                        if not grids_equal(sym_cands[1][0], cand1):
                            cand2 = sym_cands[1][0]
                    if cand2 is None:
                        for g_n, _ in neural_out:
                            if not grids_equal(g_n, cand1):
                                cand2 = g_n
                                break
                    if cand2 is None and len(sym_cands) > 1 and not grids_equal(sym_cands[1][0], cand1):
                        cand2 = sym_cands[1][0]
                    out = [(cand1, 10.0), (cand2, 1.0)] if cand2 is not None else [(cand1, 10.0)]
                else:
                    out = neural_out

            progress_state["done"] += 1
            done = progress_state["done"]
            if done % 5 == 0 or done == total_pairs:
                elapsed_s = time.perf_counter() - t0
                n_cached = len(caches[0]) if caches else 0
                print(
                    f"[Eval {done:3d}/{total_pairs} pairs] models={len(members)} tasks_cached={n_cached} | elapsed={elapsed_s:.1f}s",
                    flush=True,
                )
            return out
        finally:
            for m_model, m_base, _ in members:
                m_model.load_state_dict(m_base)

    out_dir_p = Path(args.output_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    if getattr(args, "resume_eval", False):
        prog_path = out_dir_p / "eval_progress.json"
        saved_tasks: Dict[str, Dict] = {}
        if prog_path.exists():
            with open(prog_path, "r", encoding="utf-8") as f:
                saved_tasks = json.load(f)
            done_pairs = sum(len(v["task_entry"]["pairs"]) for k, v in saved_tasks.items() if k in tasks)
            progress_state["done"] = done_pairs
            print(
                f"Resuming eval from {prog_path}: {len([k for k in saved_tasks if k in tasks])}/{len(tasks)} tasks ({done_pairs}/{total_pairs} pairs) already done.",
                flush=True,
            )

        for tid in sorted(tasks.keys()):
            if tid in saved_tasks:
                continue
            sub_rep = evaluate_tasks({tid: tasks[tid]}, predict_fn=predict_fn, k=2)
            saved_tasks[tid] = {
                "task_entry": sub_rep["per_task"][tid],
                "n_pairs": sub_rep["n_pairs"],
                "pixel_acc_sum": sub_rep["pixel_acc_top1"] * sub_rep["n_pairs"],
                "shape_acc_sum": sub_rep["shape_acc_top1"] * sub_rep["n_pairs"],
            }
            tmp_path = prog_path.with_suffix(".json.tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(saved_tasks, f)
            tmp_path.replace(prog_path)

        per_task: Dict[str, Dict] = {}
        tot_pairs_acc = 0
        p1_pairs_acc = 0
        p2_pairs_acc = 0
        t1_acc = 0
        t2_acc = 0
        pix_sum = 0.0
        shape_sum = 0.0
        for tid in sorted(tasks.keys()):
            rec = saved_tasks[tid]
            te = rec["task_entry"]
            per_task[tid] = te
            tot_pairs_acc += int(rec["n_pairs"])
            p1_pairs_acc += sum(1 for pr in te["pairs"] if pr["pass_1"])
            p2_pairs_acc += sum(1 for pr in te["pairs"] if pr["pass_k"])
            t1_acc += int(te["task_pass_1"])
            t2_acc += int(te["task_pass_k"])
            pix_sum += float(rec["pixel_acc_sum"])
            shape_sum += float(rec["shape_acc_sum"])

        n_t = max(len(per_task), 1)
        n_p = max(tot_pairs_acc, 1)
        report = {
            "n_tasks": len(per_task),
            "n_pairs": tot_pairs_acc,
            "pair_pass_at_1": p1_pairs_acc / n_p,
            "pair_pass_at_2": p2_pairs_acc / n_p,
            "task_pass_at_1": t1_acc / n_t,
            "task_pass_at_2": t2_acc / n_t,
            "pixel_acc_top1": pix_sum / n_p,
            "shape_acc_top1": shape_sum / n_p,
            "per_task": per_task,
        }
    else:
        report = evaluate_tasks(tasks, predict_fn=predict_fn, k=2)
    elapsed = time.perf_counter() - t0

    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    print(
        f"\nEval ({report['n_tasks']} tasks, {report['n_pairs']} pairs, models={len(members)}) in {elapsed:.1f}s | "
        f"Pass@1={100*report['pair_pass_at_1']:.2f}% | "
        f"Pass@2={100*report['pair_pass_at_2']:.2f}% | "
        f"PixAcc={100*report['pixel_acc_top1']:.1f}% | "
        f"ShapeAcc={100*report['shape_acc_top1']:.1f}% | "
        f"MaxVRAM={vram_gb:.2f}GB"
    )

    out_json = Path(args.output_dir) / "eval_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved evaluation report to {out_json}")
    return report


def build_model_from_args(args: argparse.Namespace, device: torch.device) -> NEXUSv2:
    cfg = NEXUSv2Config(
        arch=args.arch,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_latent_steps=args.n_latent_steps,
        n_sup_steps=args.n_sup_steps,
        n_puzzle_tokens=args.n_puzzle_tokens,
        use_mhc=not args.no_mhc,
        use_topology_engram=not args.no_engram,
        use_delta_memory=not args.no_delta_mem,
        use_act_halting=not args.no_act,
        use_bidirectional=not args.no_bidir,
        use_demo_xattn=args.use_demo_xattn,
        use_spectral_fno=args.use_spectral_fno,
        use_axial_nca=args.use_axial_nca,
    )
    model = build_nexus_model(cfg).to(device)
    if args.compile and hasattr(torch, "compile"):
        try:
            # Compile trunk blocks in-place so model.state_dict() stays clean and forward_step benefits
            model._run_trunk = torch.compile(model._run_trunk, dynamic=True)  # type: ignore[method-assign]
        except Exception as exc:
            print(f"torch.compile skipped: {exc}")
    return model


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = _get_device()
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"Device: {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM, SM {props.major}.{props.minor})")
    else:
        print("Device: CPU")

    out_dir = Path(args.output_dir)
    if args.mode == "pretrain":
        model = build_model_from_args(args, device)
        print(f"NEXUSv2 parameters: {model.count_parameters()/1e6:.2f}M")
        run_pretrain(args, model, device, steps=args.steps, save_path=out_dir / "nexus_v2_latest.pt")
    elif args.mode == "eval":
        if args.checkpoints:
            ckpts = [Path(p.strip()) for p in args.checkpoints.split(",") if p.strip()]
        else:
            ckpts = [Path(args.checkpoint) if args.checkpoint else (out_dir / "nexus_v2_latest.pt")]
        run_eval(args, ckpts, device)
    elif args.mode == "smoke":
        model = build_model_from_args(args, device)
        print(f"NEXUSv2 parameters: {model.count_parameters()/1e6:.2f}M (smoke mode)")
        args.log_every = 10
        args.save_every = 20
        args.val_n_tasks = 8
        smoke_ckpt = out_dir / "smoke_ckpt.pt"
        run_pretrain(args, model, device, steps=20, save_path=smoke_ckpt)

        args.max_tasks = 3
        args.ttt_steps = 5
        args.n_augments = 4
        run_eval(args, [smoke_ckpt], device)
        print("Smoke test PASSED!")


if __name__ == "__main__":
    main()
