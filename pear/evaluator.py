"""
Official ARC-AGI Evaluator (Zero Data Leakage) & AIRV-PoE Voting.

Evaluates every test pair in a task using Pass@1 and Pass@2 without ever
exposing ground-truth test outputs or shapes to the prediction function.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Dict, List, Sequence, Tuple


Grid = List[List[int]]
GridKey = Tuple[Tuple[int, ...], ...]
PredictFn = Callable[[List[Dict], Grid], List[Tuple[Grid, float]]]


def grids_equal(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> bool:
    if len(a) != len(b):
        return False
    return all(len(ra) == len(rb) and list(ra) == list(rb) for ra, rb in zip(a, b))


def grid_to_key(grid: Sequence[Sequence[int]]) -> GridKey:
    return tuple(tuple(int(v) for v in row) for row in grid)


def key_to_grid(key: GridKey) -> Grid:
    return [list(row) for row in key]


def airv_vote(
    candidates: List[Tuple[Grid, float]],
    k: int = 2,
    mode: str = "poe",
    score_weight: float = 0.5,
) -> List[Grid]:
    """
    Aggregate de-augmented candidate grids and their confidence/log-prob scores.

    Args:
        candidates: list of `(grid, score)` tuples (higher score = better).
        k: number of top unique grids to return (default 2 for ARC Pass@2).
        mode: `"poe"` (frequency + softmax-normalized score) or `"majority"`.
        score_weight: blend weight for score vs frequency in `"poe"` mode.
    """
    if not candidates:
        return [[[0]]]

    counts: Counter[GridKey] = Counter()
    score_sums: Dict[GridKey, float] = {}

    raw_scores = [float(s) for _, s in candidates]
    max_s = max(raw_scores)
    exp_scores = [math.exp(max(min(s - max_s, 0.0), -50.0)) for s in raw_scores]
    denom = sum(exp_scores) or 1.0
    norm_probs = [e / denom for e in exp_scores]

    for (grid, _), prob in zip(candidates, norm_probs):
        key = grid_to_key(grid)
        counts[key] += 1
        score_sums[key] = score_sums.get(key, 0.0) + prob

    n = len(candidates)

    def rank_key(item_key: GridKey) -> Tuple[float, int]:
        freq = counts[item_key] / n
        if mode == "majority":
            return (float(counts[item_key]), score_sums[item_key])
        blended = (1.0 - score_weight) * freq + score_weight * score_sums[item_key]
        return (blended, counts[item_key])

    ranked_keys = sorted(counts.keys(), key=rank_key, reverse=True)
    return [key_to_grid(key) for key in ranked_keys[:k]]


def _pixel_and_shape_accuracy(pred: Grid, target: Grid) -> Tuple[float, float]:
    shape_ok = float(len(pred) == len(target) and (len(pred) == 0 or len(pred[0]) == len(target[0])))
    if not target or not target[0]:
        return 0.0, shape_ok
    th, tw = len(target), len(target[0])
    ph, pw = len(pred), len(pred[0]) if pred else 0
    matches = 0
    total = th * tw
    for r in range(min(th, ph)):
        for c in range(min(tw, pw)):
            if pred[r][c] == target[r][c]:
                matches += 1
    return matches / total, shape_ok


def evaluate_tasks(
    tasks: Dict[str, Dict],
    predict_fn: PredictFn,
    k: int = 2,
) -> Dict:
    """
    Evaluate ARC tasks cleanly without data leakage.

    `predict_fn(train_examples, test_input)` receives ONLY `task["train"]`
    and `test_pair["input"]` and must return a list of `(predicted_grid, score)`
    candidates (or top-k grids).
    """
    per_task: Dict[str, Dict] = {}
    total_pairs = 0
    pair_pass_1 = 0
    pair_pass_k = 0
    task_pass_1 = 0
    task_pass_k = 0
    pix_accs: List[float] = []
    shape_accs: List[float] = []

    for task_id, task in tasks.items():
        train_examples = task["train"]
        test_pairs = task.get("test", [])
        if not test_pairs:
            continue

        all_ok_1 = True
        all_ok_k = True
        pair_results = []

        for pair_idx, test_pair in enumerate(test_pairs):
            test_input = test_pair["input"]
            test_output = test_pair.get("output")

            raw = predict_fn(train_examples, test_input)
            if raw and isinstance(raw[0], tuple):
                # Already [(grid, score), ...] -> rank top-k if not already unique
                top_preds = airv_vote(raw, k=k, mode="poe") if len(raw) > k else [g for g, _ in raw[:k]]
            else:
                top_preds = list(raw[:k]) if raw else [[[0]]]

            total_pairs += 1
            if test_output is not None:
                ok_1 = len(top_preds) >= 1 and grids_equal(top_preds[0], test_output)
                ok_k = any(grids_equal(p, test_output) for p in top_preds[:k])
                pix_acc, shape_acc = _pixel_and_shape_accuracy(top_preds[0], test_output)
                pix_accs.append(pix_acc)
                shape_accs.append(shape_acc)

                pair_pass_1 += int(ok_1)
                pair_pass_k += int(ok_k)
                all_ok_1 = all_ok_1 and ok_1
                all_ok_k = all_ok_k and ok_k
            else:
                ok_1 = False
                ok_k = False
                all_ok_1 = False
                all_ok_k = False

            pair_results.append({"pair_idx": pair_idx, "pass_1": ok_1, "pass_k": ok_k})

        task_pass_1 += int(all_ok_1)
        task_pass_k += int(all_ok_k)
        per_task[task_id] = {
            "task_pass_1": all_ok_1,
            "task_pass_k": all_ok_k,
            "pairs": pair_results,
        }

    n_tasks = max(len(per_task), 1)
    n_pairs = max(total_pairs, 1)
    return {
        "n_tasks": len(per_task),
        "n_pairs": total_pairs,
        "pair_pass_at_1": pair_pass_1 / n_pairs,
        "pair_pass_at_2": pair_pass_k / n_pairs,
        "task_pass_at_1": task_pass_1 / n_tasks,
        "task_pass_at_2": task_pass_k / n_tasks,
        "pixel_acc_top1": sum(pix_accs) / max(len(pix_accs), 1),
        "shape_acc_top1": sum(shape_accs) / max(len(shape_accs), 1),
        "per_task": per_task,
    }
