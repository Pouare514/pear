"""
Automated Ablation Runner for NEXUS v2.

Runs controlled pretrain + Pass@2 eval comparisons under identical seed and compute
budget, then writes a summary Markdown table to `checkpoints_v2/ablation_summary.md`.

Usage:
    python examples/run_ablations.py --steps 1000 --eval-tasks 50 --ttt-steps 30
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


EXPERIMENTS: List[Tuple[str, List[str]]] = [
    ("full_5_pillars", []),
    ("no_mhc", ["--no-mhc"]),
    ("no_engram", ["--no-engram"]),
    ("no_delta_mem", ["--no-delta-mem"]),
    ("no_bidir", ["--no-bidir"]),
    ("adamw_only", ["--optimizer", "adamw", "--ttt-optimizer", "adamw"]),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run NEXUS v2 controlled ablations")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-tasks", type=int, default=50)
    p.add_argument("--ttt-steps", type=int, default=30)
    p.add_argument("--n-augments", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", type=str, default="arc_data")
    p.add_argument("--out-root", type=str, default="checkpoints_v2/ablations")
    p.add_argument("--only", nargs="*", default=None, help="Optional subset of experiment names")
    return p.parse_args()


def _run_cmd(cmd: List[str]) -> None:
    print(f">>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {' '.join(cmd)}")


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    train_script = str(Path(__file__).resolve().parent / "train_local.py")

    selected = [
        (name, flags)
        for name, flags in EXPERIMENTS
        if args.only is None or name in args.only
    ]
    if not selected:
        raise ValueError(f"No matching experiments found for --only {args.only}")

    rows: List[Dict] = []
    for name, extra_flags in selected:
        exp_dir = out_root / name
        exp_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n==================== ABLATION: {name} ====================", flush=True)
        t0 = time.perf_counter()

        pretrain_cmd = [
            sys.executable,
            "-u",
            train_script,
            "--mode",
            "pretrain",
            "--steps",
            str(args.steps),
            "--batch-size",
            str(args.batch_size),
            "--grad-accum",
            str(args.grad_accum),
            "--seed",
            str(args.seed),
            "--data-dir",
            args.data_dir,
            "--output-dir",
            str(exp_dir),
            "--val-every",
            str(max(args.steps, 1)),
            "--save-every",
            str(args.steps),
            *extra_flags,
        ]
        _run_cmd(pretrain_cmd)

        eval_cmd = [
            sys.executable,
            "-u",
            train_script,
            "--mode",
            "eval",
            "--checkpoint",
            str(exp_dir / "nexus_v2_latest.pt"),
            "--data-dir",
            args.data_dir,
            "--output-dir",
            str(exp_dir),
            "--max-tasks",
            str(args.eval_tasks),
            "--ttt-steps",
            str(args.ttt_steps),
            "--n-augments",
            str(args.n_augments),
            "--seed",
            str(args.seed),
            *extra_flags,
        ]
        _run_cmd(eval_cmd)

        elapsed = time.perf_counter() - t0
        with open(exp_dir / "eval_report.json", "r", encoding="utf-8") as f:
            rep = json.load(f)

        rows.append({
            "name": name,
            "pass_1": rep["pair_pass_at_1"],
            "pass_2": rep["pair_pass_at_2"],
            "pix_acc": rep["pixel_acc_top1"],
            "shape_acc": rep["shape_acc_top1"],
            "elapsed_s": elapsed,
        })

    summary_path = Path("checkpoints_v2") / "ablation_summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# NEXUS v2 Ablation Summary\n",
        f"- Steps: `{args.steps}` | Eval tasks: `{args.eval_tasks}` | TTT steps: `{args.ttt_steps}` | Augments: `{args.n_augments}`\n",
        "| Experiment | Pass@1 | Pass@2 | Pixel Acc | Shape Acc | Duration (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['name']}` | {100*r['pass_1']:.2f}% | {100*r['pass_2']:.2f}% | "
            f"{100*r['pix_acc']:.1f}% | {100*r['shape_acc']:.1f}% | {r['elapsed_s']:.1f} |"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nAblation summary written to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
