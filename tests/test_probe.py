import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from agentmri import probe
from agentmri.collect import collect
from agentmri.probe import group_folds
from agentmri.tasks import TASK_SETS
from conftest import tiny_gemma


def write_runs(root, x, labels, tasks, errors=()):
    """Fake collect output: x [runs, layers, d] becomes each run's step-0 decision activation."""
    dirs = []
    for i, (label, task) in enumerate(zip(labels, tasks)):
        d = root / f"run{i:03d}"
        d.mkdir(parents=True)
        error = "FloatingPointError: non-finite residual" if i in errors else None
        if error is None:
            save_file({"decision": torch.tensor(x[i][None], dtype=torch.float16)},
                      d / "activations.safetensors", metadata={"agentmri": "{}"})
        (d / "label.json").write_text(json.dumps(
            {"task_id": task, "family": f"fam{i % 3}", "label": label, "capture_error": error}))
        (d / "meta.json").write_text(json.dumps({"prompt_ids": [[0] * 10]}))
        dirs.append(d)
    return dirs


def test_planted_layer_is_found_and_other_layers_stay_at_chance(tmp_path):
    rng = np.random.default_rng(0)
    n, layers, d = 100, 4, 16
    y = rng.permutation(np.arange(n) % 2)
    x = rng.standard_normal((n, layers, d))
    x[:, 2, 0] += 3.0 * y  # the label is linearly readable in layer 2 only
    labels = ["correct" if v else "wrong_tool" for v in y]
    r = probe(write_runs(tmp_path, x, labels, [f"t{i}" for i in range(n)]), out=tmp_path)
    auc = {t["layer"]: t["auroc_mean"] for t in r["layers"]}
    print("\nplanted layer 2:", {k: round(v, 3) for k, v in auc.items()})
    assert r["best_layer"]["layer"] == 2 and auc[2] > 0.95
    assert all(abs(auc[k] - 0.5) < 0.2 for k in (0, 1, 3))
    assert r["baselines"]["task_identity_within_task"] == "n/a (no repeats)"
    assert abs(r["baselines"]["majority"]["auroc_mean"] - 0.5) < 1e-9
    assert json.loads((tmp_path / "probe.json").read_text())["best_layer"]["layer"] == 2


def test_task_identity_leak_is_caught(tmp_path):
    """The label depends only on which task it is and the activations encode the task. The
    task-grouped probe must stay near chance, while the within-task task-identity baseline shows
    what memorising tasks would give (2607.06503 vs 2610.05572)."""
    rng = np.random.default_rng(1)
    n_tasks, repeats, d = 40, 3, 16
    task_label = rng.permutation(np.arange(n_tasks) % 2)
    centers = 3.0 * rng.standard_normal((n_tasks, d))
    tasks = [t for t in range(n_tasks) for _ in range(repeats)]
    x = np.stack([centers[t] + 0.3 * rng.standard_normal(d) for t in tasks])[:, None, :].repeat(2, axis=1)
    labels = ["correct" if task_label[t] else "wrong_argument" for t in tasks]
    r = probe(write_runs(tmp_path, x, labels, [f"task{t}" for t in tasks]))
    grouped = [t["auroc_mean"] for t in r["layers"]]
    upper = r["baselines"]["task_identity_within_task"]["auroc_mean"]
    print(f"\nleak: grouped probe AUROC {[round(a, 3) for a in grouped]}, within-task task identity {upper:.3f}")
    assert all(abs(a - 0.5) < 0.2 for a in grouped)
    assert upper > 0.95


def test_folds_never_share_a_group():
    rng = np.random.default_rng(2)
    groups = [f"g{rng.integers(30)}" for _ in range(200)]
    folds = group_folds(groups, 5, seed=3)
    assert sorted(np.concatenate(folds).tolist()) == list(range(200))  # every run tested exactly once
    for i, test in enumerate(folds):
        train = np.concatenate([f for j, f in enumerate(folds) if j != i])
        assert not {groups[k] for k in test} & {groups[k] for k in train}


def test_single_class_too_few_groups_and_skipped_runs(tmp_path):
    x = np.random.default_rng(3).standard_normal((12, 2, 4))
    with pytest.raises(ValueError, match="single class"):
        probe(write_runs(tmp_path / "a", x, ["correct"] * 12, [f"t{i}" for i in range(12)]))
    with pytest.raises(ValueError, match="need at least n_splits=5"):
        probe(write_runs(tmp_path / "b", x, ["correct", "no_call"] * 6, ["t0", "t1", "t2"] * 4))
    labels = ["correct", "wrong_argument", "no_call"] * 4
    r = probe(write_runs(tmp_path / "c", x, labels, [f"t{i}" for i in range(12)], errors={0, 4}),
              target="wrong_argument", n_splits=2)
    assert r["skipped_capture_error"] == 2 and r["n_runs"] == 6  # 10 usable, minus 4 no_call
    assert r["class_balance"] == {"positive": 3, "negative": 3}


def test_end_to_end_on_real_shards(tok, tmp_path):
    collect(tiny_gemma(), tok, TASK_SETS["basic"][:6], tmp_path, max_new_tokens=2)
    dirs = [p.parent for p in tmp_path.glob("*/label.json")]
    assert len(dirs) == 6
    with pytest.raises(ValueError, match="single class"):  # a random tiny model never calls a tool
        probe(dirs)
