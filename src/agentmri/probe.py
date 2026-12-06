"""Linear probes on decision-token activations, with task-grouped splits and baselines (research.md §3.5).

A probe that predicts failure may only be reading how hard the task is (2607.06503 vs 2610.05572). So
folds never share a task, and the probe is reported next to baselines fitted in the same folds:
majority class, task family alone, prompt length, and (when tasks repeat) task identity with a
within-task split, the upper bound of what memorising tasks would give.
"""

import json
from pathlib import Path

import numpy as np
import torch

from agentmri.capture import load_activations

TARGETS = {
    "correct": (None, "correct"),  # correct vs everything else
    "wrong_argument": ({"wrong_argument", "correct"}, "wrong_argument"),  # wrong_argument vs correct
}


def group_folds(groups: list[str], n_splits: int, seed: int = 0) -> list[np.ndarray]:
    """Test-index arrays, one per fold; every group lands in exactly one fold (like GroupKFold,
    balanced by size, shuffled by seed)."""
    rng = np.random.default_rng(seed)
    names = sorted(set(groups))
    rng.shuffle(names)
    sizes = {g: groups.count(g) for g in names}
    fold_of, load = {}, [0] * n_splits
    for g in sorted(names, key=lambda g: -sizes[g]):  # biggest first, into the emptiest fold
        k = int(np.argmin(load))
        fold_of[g], load[k] = k, load[k] + sizes[g]
    return [np.array([i for i, g in enumerate(groups) if fold_of[g] == k]) for k in range(n_splits)]


def _fit_predict(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, c: float = 1.0) -> np.ndarray:
    """L2 logistic regression (sklearn's objective: C * sum(logloss) + ||w||^2 / 2) on features
    standardised with train statistics only; returns test probabilities."""
    if ytr.min() == ytr.max():
        return np.full(len(xte), float(ytr[0]))
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr_t, xte_t = (torch.tensor((x - mu) / sd, dtype=torch.float64) for x in (xtr, xte))
    y = torch.tensor(ytr, dtype=torch.float64)
    w = torch.zeros(xtr.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = c * torch.nn.functional.binary_cross_entropy_with_logits(xtr_t @ w + b, y, reduction="sum")
        loss = loss + 0.5 * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return torch.sigmoid(xte_t @ w + b).numpy()


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """P(score of a random positive > a random negative), ties count half; nan if one class."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def balanced_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    pred = p >= 0.5
    return float(np.mean([np.mean(pred[y == k] == k) for k in (0, 1) if (y == k).any()]))


def _evaluate(x: np.ndarray, y: np.ndarray, folds: list[np.ndarray]) -> dict:
    aurocs, baccs = [], []
    for test in folds:
        train = np.setdiff1d(np.arange(len(y)), test)
        p = _fit_predict(x[train], y[train], x[test])
        aurocs.append(auroc(y[test], p))
        baccs.append(balanced_accuracy(y[test], p))
    a = np.array(aurocs)
    ok = ~np.isnan(a)  # a test fold with one class has no AUROC
    return {"auroc_mean": float(a[ok].mean()) if ok.any() else None,
            "auroc_std": float(a[ok].std()) if ok.any() else None,
            "bacc_mean": float(np.mean(baccs)), "bacc_std": float(np.std(baccs)), "folds_with_auroc": int(ok.sum())}


def _one_hot(values: list[str]) -> np.ndarray:
    names = sorted(set(values))
    return np.array([[v == n for n in names] for v in values], dtype=np.float64)


def probe(run_dirs, target: str = "correct", layers: list[int] | None = None, groups: str = "task_id",
          n_splits: int = 5, seed: int = 0, out: str | Path | None = None) -> dict:
    """Fit a logistic-regression probe per layer on each run's step-0 decision activation.

    run_dirs: directories written by collect (activations.safetensors, label.json, meta.json).
    target: "correct" (correct vs rest) or "wrong_argument" (wrong_argument vs correct only).
    groups: "task_id" or "family"; no group is ever in both train and test of a fold.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}")
    if groups not in ("task_id", "family"):
        raise ValueError("groups must be 'task_id' or 'family'")
    keep, positive = TARGETS[target]
    rows, feats, skipped = [], [], 0
    for d in sorted(Path(r) for r in run_dirs):
        label = json.loads((d / "label.json").read_text())
        if label.get("capture_error"):
            skipped += 1
            continue
        if keep is not None and label["label"] not in keep:
            continue
        meta = json.loads((d / "meta.json").read_text())
        rows.append({**label, "prompt_len": len(meta["prompt_ids"][0]) if meta.get("prompt_ids") else 0})
        feats.append(load_activations(d)[0]["decision"][0].float().numpy())  # [layers, d], step 0
    if not rows:
        raise ValueError("no usable runs (all skipped, filtered out, or none given)")
    x_all = np.stack(feats)  # [runs, layers, d]
    y = np.array([r["label"] == positive for r in rows], dtype=np.float64)
    group_of = [r[groups] for r in rows]
    if y.min() == y.max():
        raise ValueError(f"target {target!r} has a single class ({int(y[0])} for all {len(y)} runs); need both")
    if len(set(group_of)) < n_splits:
        raise ValueError(f"only {len(set(group_of))} distinct {groups} values; need at least n_splits={n_splits}")

    folds = group_folds(group_of, n_splits, seed)
    for test in folds:  # the whole point: a fold never tests on a task it trained on
        train_groups = {group_of[i] for i in np.setdiff1d(np.arange(len(y)), test)}
        assert not train_groups & {group_of[i] for i in test}, "a group is in both train and test"

    layers = list(range(x_all.shape[1])) if layers is None else layers
    table = [{"layer": layer, **_evaluate(x_all[:, layer], y, folds)} for layer in layers]
    baselines = {
        "majority": _evaluate(np.zeros((len(y), 1)), y, folds),  # constant features: predicts the train prior
        "family": _evaluate(_one_hot([r["family"] for r in rows]), y, folds),
        "prompt_length": _evaluate(np.array([[r["prompt_len"]] for r in rows], dtype=np.float64), y, folds),
    }
    tasks = [r["task_id"] for r in rows]
    if len(set(tasks)) < len(tasks):  # repeats exist: within-task split, task identity as features
        idx = np.random.default_rng(seed).permutation(len(y))
        within = [np.sort(f) for f in np.array_split(idx, n_splits)]
        baselines["task_identity_within_task"] = {
            **_evaluate(_one_hot(tasks), y, within),
            "note": "upper bound: memorising tasks, split within tasks (not grouped)"}
    else:
        baselines["task_identity_within_task"] = "n/a (no repeats)"

    scored = [t for t in table if t["auroc_mean"] is not None]
    result = {
        "target": target, "groups": groups, "n_splits": n_splits, "seed": seed,
        "n_runs": len(y), "n_tasks": len(set(tasks)), "n_groups": len(set(group_of)),
        "class_balance": {"positive": int(y.sum()), "negative": int(len(y) - y.sum())},
        "skipped_capture_error": skipped, "layers": table, "baselines": baselines,
        "best_layer": max(scored, key=lambda t: t["auroc_mean"]) if scored else None,
    }
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "probe.json").write_text(json.dumps(result, indent=1))
    return result
