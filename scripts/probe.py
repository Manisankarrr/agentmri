"""Probe collected runs: per-layer AUROC with task-grouped splits, next to baselines.

    python scripts/probe.py runs/1b --target correct --groups task_id
Reads every run dir under the root (label.json + activations.safetensors) and writes root/probe.json.
"""

import argparse
from pathlib import Path

from agentmri.probe import probe

MARGIN = 0.05  # the best layer must beat the best real baseline's AUROC by this much to count


def fmt(r):
    if isinstance(r, str):
        return r
    a = "  n/a" if r["auroc_mean"] is None else f"{r['auroc_mean']:.3f} ± {r['auroc_std']:.3f}"
    return f"AUROC {a}   bal.acc {r['bacc_mean']:.3f} ± {r['bacc_std']:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory holding the run dirs collect wrote")
    ap.add_argument("--target", default="correct", choices=["correct", "wrong_argument"])
    ap.add_argument("--groups", default="task_id", choices=["task_id", "family"])
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dirs = [p.parent for p in Path(args.root).glob("*/label.json")]
    try:
        r = probe(dirs, args.target, args.layers, args.groups, args.n_splits, args.seed, out=args.root)
    except ValueError as e:  # single class, too few groups, no usable runs: say so without a traceback
        raise SystemExit(f"cannot probe target={args.target}: {e}")
    print(f"target={r['target']} groups={r['groups']} folds={r['n_splits']}: {r['n_runs']} runs, "
          f"{r['n_tasks']} tasks, balance {r['class_balance']}, skipped (capture error) {r['skipped_capture_error']}")
    for t in r["layers"]:
        print(f"  layer {t['layer']:>3}  {fmt(t)}")
    print("baselines (same folds):")
    for name, b in r["baselines"].items():
        print(f"  {name:<26} {fmt(b)}")

    best = r["best_layer"]
    real = [b["auroc_mean"] for k, b in r["baselines"].items()
            if k != "task_identity_within_task" and b["auroc_mean"] is not None]
    if best is None or not real:
        print("WARNING: no fold had both classes in its test set; AUROC is undefined")
    elif best["folds_with_auroc"] < r["n_splits"]:
        print(f"WARNING: best layer {best['layer']} (AUROC {best['auroc_mean']:.3f}) rests on {best['folds_with_auroc']} "
              f"of {r['n_splits']} folds; the others had one class in their test set. No margin over baselines "
              "is reported: use more groups, or groups that each contain both classes")
    elif best["auroc_mean"] < max(real) + MARGIN:
        print(f"WARNING: best layer {best['layer']} (AUROC {best['auroc_mean']:.3f}) does not beat the best "
              f"baseline ({max(real):.3f}) by {MARGIN}: the probe may only read task difficulty or format")
    else:
        print(f"best layer {best['layer']}: AUROC {best['auroc_mean']:.3f}, "
              f"{best['auroc_mean'] - max(real):+.3f} over the best baseline")
    print(f"wrote {Path(args.root) / 'probe.json'}")


if __name__ == "__main__":
    main()
