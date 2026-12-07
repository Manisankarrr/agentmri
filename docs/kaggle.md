# Running agentmri on a Kaggle T4

One session covers five jobs: the format check, batch collection, probes, steering branches, and
downloading the results. Branch on the same GPU you collected on. Greedy runs repeat exactly only on the same
device and dtype, so a T4 recording must be branched on a T4.

## Before you start
- Notebook settings: **Accelerator: GPU T4** (with T4 x2, only one GPU is used), **Internet: on**.
- The code must be reachable from Kaggle: push this repo to GitHub, or upload it as a Kaggle Dataset.
- No Hugging Face login is needed. The `unsloth/gemma-3-*-it` repos are ungated copies of Google's
  weights.

## Run it as a committed version (recommended)
Use **Save Version → Save & Run All (Commit)**, not an interactive session:
- Kaggle stops idle interactive sessions (the "Are you still there?" prompt) and wipes
  `/kaggle/working` when it does.
- A committed version runs to the end without you and keeps its output files. You can download
  them later from the version's Output tab.

For a committed run:
- Leave out Cells 2–3; run them interactively first, on their own.
- Run Cells 1, 4, 5, 6, 7. Cell 5 zips the runs before Cell 6 starts steering, so a steering
  failure can't lose them.

## Cell 1: get the code and install
```bash
!nvidia-smi --query-gpu=name,memory.total --format=csv
!git clone https://github.com/Manisankarrr/agentmri.git
%cd agentmri
# Keep Kaggle's CUDA build of torch: install agentmri without deps, then only what's missing.
!pip install -q --no-deps -e .
!pip install -q "transformers>=5.26" "nnsight>=0.8" safetensors
!python -c "import torch, transformers, nnsight; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, nnsight.__version__)"
```
Check that the last line prints `True`. If pip upgraded torch, CUDA may no longer match the driver;
restart and pin the torch version Kaggle shipped.

## Cell 2: smoke test for 1B and 4B (a few minutes), before spending the session
```bash
!python scripts/collect.py unsloth/gemma-3-1b-it --n 3 --out runs/smoke-1b
!python scripts/collect.py unsloth/gemma-3-4b-it --n 2 --out runs/smoke-4b
```
fp16 overflow during generation produces garbage text, which format_rate would count as "answered
without a tool". Capture catches the overflow, so check here first. Look for `"capture_failures": 0`
in each summary. A failure that reads `non-finite residual at layer
L, token T (torch.float16)` is the Gemma 3 fp16 overflow. In that case, add `--dtype float32` to
every later command (1B in fp32 is about 4 GB and fits). 4B in fp32 doesn't fit on a T4.

## Cell 3: format check for 1B and 4B
```bash
!python scripts/format_rate.py unsloth/gemma-3-1b-it --n 20
!python scripts/format_rate.py unsloth/gemma-3-4b-it --n 20
```
Read the `...naming a real tool` line and the `labels` line, not just `well-formed`. On 270M, every
"well-formed" call was a word-for-word copy of the template's example `function_name(arg="value")`.

## Cell 4: collect 100 tasks × 3 repeats on 1B, with capture
```bash
!python scripts/collect.py unsloth/gemma-3-1b-it --tasks basic --n 100 --repeats 3 --out /kaggle/working/runs/1b
```
This makes 100 distinct tasks (33 weather, 34 conversion, 33 capital lookups), 300 runs in total.
Repeat 0 of each task is greedy. Repeats 1 and 2 are sampled with seeds 1 and 2 at temperature 0.7.

Why 3 repeats: `probe()` reports a task-identity baseline only when tasks repeat. That baseline
shows how far simply recognising a task gets you. Without repeats it reads "n/a (no repeats)", and
you can't tell whether the probe reads more than task identity.

Estimated time: 5–10 s per run, so 300 runs take about 25–50 min. Estimated disk: about 2.8 MB per
run, so about 0.85 GB (table below). If the session is short, use `--n 60` (180 runs, about 15–30
min).

The script is resumable: run the same command again and it skips finished runs.

## Cell 5: probes on the collected runs
```bash
%%bash
OUT=/kaggle/working/runs/1b
for T in correct wrong_argument; do
  if python scripts/probe.py $OUT --target $T; then
    cp $OUT/probe.json $OUT/probe_$T.json
  else
    echo "skipping $T (message above; e.g. a single class)"
  fi
done
```
Each run prints the per-layer AUROC table and the baselines. Every target writes `probe.json`, so
each one is copied to `probe_<target>.json` and Cell 7 zips them with the runs. If a target has
only one class (for example, no `wrong_argument` runs), the script prints that and the loop moves
on. Read the margin line: a best layer that doesn't beat the best real baseline by 0.05 AUROC is
probably reading task difficulty or format, not the decision.

Zip now, before steering, so a failure in Cell 6 can't cost you the runs:
```bash
!cd /kaggle/working && zip -qr runs_1b.zip runs && ls -lh runs_1b.zip
```

## Cell 6: steering branches (same session, same GPU)
```python
# The cloned repo folder shadows the editable install ("cannot import name 'Trace' from 'agentmri'
# (unknown location)"), so import from its src/ directly.
import sys; sys.path.insert(0, "/kaggle/working/agentmri/src"); sys.modules.pop("agentmri", None)
import json, dataclasses, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from agentmri import Trace, branch, load_activations, steering_vector

name, out = "unsloth/gemma-3-1b-it", Path("/kaggle/working/runs/1b")
runs = {p.parent: json.loads(p.read_text()) for p in out.glob("*/label.json")}
ok = [d for d, l in runs.items() if l["label"] == "correct" and not l["capture_error"]]
bad = [d for d, l in runs.items() if l["label"] in ("wrong_argument", "wrong_tool") and not l["capture_error"]]
print(len(ok), "correct,", len(bad), "wrong")
if not ok or not bad:
    raise SystemExit("need >=1 correct and >=1 wrong run with a shard")

dtype = getattr(torch, Trace.load(ok[0]).dtype)  # the dtype the runs were recorded in (Cell 4)
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to("cuda").eval()
layer = load_activations(ok[0])[1]["layers_full"][0]
v = steering_vector(ok, bad, layer)  # mean(correct) - mean(wrong) at the decision tokens

branches = Path("/kaggle/working/runs/1b_branches")
for d in bad[:20]:
    trace = Trace.load(d)
    same, diff0 = branch(trace, model, tok, at_step=0)
    assert diff0.first_divergent_step is None, f"{d.name}: unsteered branch did not reproduce"
    for alpha in (0.5, 1.0, 2.0):
        new, diff = branch(trace, model, tok, at_step=0, steer=(layer, v, alpha))
        new.save(branches / f"{d.name}-a{alpha}")
        (branches / f"{d.name}-a{alpha}" / "diff.json").write_text(json.dumps(dataclasses.asdict(diff)))
        print(d.name, alpha, diff.calls_changed or diff.calls_removed or "no call change")
```
This is a baseline only. The vector is trained and evaluated on the same runs, so it isn't evidence
of anything until probes with task-grouped splits exist.

## Cell 7: download
```bash
!cd /kaggle/working && zip -qr runs_1b.zip runs && ls -lh runs_1b.zip
```
This re-zips the runs with the branches. Measured: 1.1 GB for 300 runs plus branches.

Download the zip from the Output panel, or from the committed version's Output tab. Files in
`/kaggle/working` are lost when an interactive session ends; a committed version keeps them. To resume in a new session, upload the zip as a Dataset, unzip it into
`/kaggle/working`, and rerun Cell 4. Finished runs are skipped.

To look at a run offline, open `view.html` after `python scripts/view.py <run dir>`. For a branch
next to its original, use `--diff`.

## Troubleshooting
- **"ConcurrencyViolation ... Sequence number"**: a conflict while saving the notebook (for example,
  two tabs saving at once). It doesn't affect the run or its files. Reload the editor.
- **Commands for your own machine:** a line like `ls ~/Downloads` or `unzip runs_1b.zip` that works
  on the downloaded zip runs in a terminal on your Mac, not in a notebook cell.

## Expected disk use and time (estimates, not measured on a T4)
Disk use is extrapolated from 270M on a Mac: one 2-step run of 165 tokens gave a 0.77 MB shard
(d_model 640, 18 layers, bf16). 4 runs of the `basic` set gave 6.1 MB, about 1.5 MB per run. The
step-0 prompt of a `basic` task measures 260 tokens, mostly the 3 tool schemas. The per-model figures
below are derived from these with this formula, not measured. In fp16 the shard is about
`3 × tokens × d_model × 2 B` for the full layers, plus `(steps + spans) × layers × d_model × 2 B`.

| Model | d_model / layers | Weights download | Shard per run | 100 runs | 300 runs (Cell 4) |
|---|---|---|---|---|---|
| gemma-3-1b-it | 1152 / 26 | ~2 GB | ~2.8 MB | ~0.3 GB | ~0.85 GB |
| gemma-3-4b-it | 2560 / 34 | ~8.6 GB | ~6.5 MB | ~0.65 GB | ~2 GB |

The time figures are a guess: HF `generate` at batch 1 on a T4 in fp16 runs at roughly 25–35
tokens/s for 1B. With replies of 20–60 tokens and 2–3 steps, that's about 5–10 s per run, so 100
runs take 10–20 minutes, and Cell 4's 300 runs take 25–50 minutes. Capture adds well under a second per run. 4B is about 2–3× slower, so
format_rate with 20 tasks takes 5–10 minutes. Cell 6 runs 4 branches for each of 20 runs, which is
about the cost of 80 more runs.
