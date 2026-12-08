# agentmri

Interpretability for LLM agents, from capture to steering: record an agent run with activations
aligned to each step, probe any step, replay from any turn with steering, and compare the branches.

Status: early. Done so far:
- `span_map`: maps every token of a run to its message.
- A Gemma 3 tool-calling chat template.
- An agent loop that records a replayable trace.
- NNsight activation capture.
- Resumable batch collection with automatic labels.
- `branch()`: replay with steering, plus a diff of the two runs.

Probes and the viewer are next. Research and plan: [docs/research.md](docs/research.md).

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from agentmri import RecordedTools, Trace, branch, capture, check_alignment, hf_generator, run_agent

tok = AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it")
model = AutoModelForCausalLM.from_pretrained("unsloth/gemma-3-1b-it")
tools = {"get_weather": lambda city: f"31 C sunny in {city}"}
schemas = [{"type": "function", "function": {"name": "get_weather", "parameters": {"city": "string"}}}]
trace = run_agent(hf_generator(model, tok), tools, [{"role": "user", "content": "Weather in Chennai?"}], schemas)
trace.save("runs/0")                        # trace.jsonl + meta.json
check_alignment(Trace.load("runs/0"), tok)  # each step's input is a prefix of one forward pass
capture(trace, model, tok, "runs/0")        # + activations.safetensors (one forward pass, native dtype)
same, diff = branch(trace, model, tok, at_step=0)  # steer=None: must equal the original
```

## Setup
```bash
uv sync                                  # Python 3.11
uv run pytest                            # fast tests; no weights downloaded (tokenizer only)
AGENTMRI_SLOW=1 uv run pytest -s -k "slow or smoke"   # runs Gemma 3 270M on CPU/MPS
```

## Reproducibility
Greedy runs repeat exactly on the same device and dtype. This has been verified on CPU and MPS, not
yet on CUDA. Runs aren't guaranteed to match across devices (CPU, CUDA, MPS) or dtypes, so compare
branches recorded on the same setup. Load the model in the dtype you want before calling
`hf_generator` (float16 on a T4, which has no bf16). `capture` raises on inf/NaN, which is how
Gemma 3 float16 overflow would show up.

## Run directory
Each run lives in one directory:
- `trace.jsonl` holds one message per line in OpenAI format. Assistant messages keep the model's
  exact text in `raw`.
- `meta.json` holds the tool schemas, the calls with their results, model id, template hash,
  sampling settings, seed, dtype, stop reason, and each step's prompt and generated token ids.
- `activations.safetensors` holds the residual stream after each decoder layer (before the final
  norm), in the model's native dtype:
  - `decision` `[steps, layers, d]`: at each step's decision token;
  - `span_mean` `[spans, layers, d]`: the mean over each message's tokens;
  - `full_L{l}` `[tokens, d]`: every token, for a few late layers.

  Load it with `load_activations(run_dir)`, which returns the tensors and the metadata.

A chat template change makes older traces fail `check_alignment`. This is by design: their token
positions would no longer match.

## Batch collection: `scripts/collect.py` (CLI over `agentmri.collect`)
- **Run dirs:** each run gets `out/{task_id}-{i}/`, which holds the three files above plus
  `label.json`.
- **Labels:** the label is `correct`, `wrong_tool`, `wrong_argument` or `no_call`. It judges the
  run's first well-formed call against the task's expected tool and arguments.
- **Capture errors:** `capture_error` is null, or the exception that stopped capture (fp16
  overflow, misalignment, out of memory). If it's set, that run has no shard.
- **Source of truth:** `label.json` is the record. `out/index.jsonl` is an append-only log, and it
  can miss a run that was killed between the two writes.
- **Resume:** rerunning skips every run that has a `label.json`, including runs whose capture
  failed. Each out dir holds one model, dtype and chat template, recorded in `out/collect.json`.
  Resuming with a different model, `--dtype` or template is refused, so use a new out dir for those.
- **Task sets (`--tasks`):**
  - `basic`: 102 plain tasks.
  - `basic2`: 100 harder tasks. In every family, a right and a wrong argument are both plausible:
    accented or multi-word names, unit aliases, reordered questions, number formats, and countries
    named by a city in them.
  - A basic2 task's `kind` is copied into `label.json`.
  - City and country names are expected exactly as the question spells them, accents included.
    A `wrong_argument` that would match once accents are stripped (NFKD) gets `"accent_only": true`
    in `label.json`, so you can count or exclude those runs without changing the label.

## Branching
`branch(trace, model, tok, at_step, steer=(layer, vector, alpha))` re-generates from the 0-based
generated step `at_step`. Recorded tool results are served until the calls diverge.
- **Steering:** `alpha * vector` is added, unnormalised, to that decoder layer's output from step
  `at_step`'s decision token on.
- **Same setup:** use the device and dtype the run was recorded with; `branch` refuses a different
  dtype.
- **Fairness check:** with `steer=None`, a greedy branch reproduces the original exactly (verified
  on CPU and MPS, not yet on CUDA).
- **Old traces:** a trace recorded before `max_steps` was stored needs
  `branch(..., max_steps=N)`. Pass the value the run used.

Kaggle T4 session (format check, batch collection, steering): see [docs/kaggle.md](docs/kaggle.md).

## Probes: `scripts/probe.py out/` (CLI over `agentmri.probe`)
`probe(run_dirs, target="correct")` fits a probe for each layer on the step-0 decision activation,
cast to float32. The probe is L2 logistic regression with C=1.0, on features standardised with
training-fold statistics only.
- **Targets:** `correct` (correct vs everything else) or `wrong_argument` (wrong_argument vs
  correct only).
- **Grouped splits:** folds split on `task_id`, or on `family` with `--groups family`. The code
  asserts that no group is ever in both train and test. Without this, a probe can score well just
  by recognising tasks it has seen.
- **Baselines (same folds):**
  - majority class;
  - task family one-hot;
  - prompt length;
  - task identity with a within-task split, only when tasks repeat. This is the upper bound of
    what memorising tasks would give, and it is not a fair comparison.
- **Output:** `out/probe.json` holds, for each layer, the mean and std across folds of AUROC and
  balanced accuracy, plus run and task counts, class balance, skipped runs (`capture_error`), the
  split settings and the best layer.
- **Margin warning:** the CLI warns if the best layer beats the best real baseline by less than
  0.05 AUROC.
- **Errors:** a target with only one class, or fewer groups than folds, raises a clear error.

## Viewer: `scripts/view.py RUN [RUN_B --diff]` (CLI over `agentmri.view`)
`view(run_dir)` writes `run_dir/view.html`: one self-contained page that opens offline, with no
JavaScript and no network requests. It shows:
- the task, its label, and the expected vs actual call;
- the run settings (model, dtype, template hash, seed, sampling);
- every message, with its role and span kind, and the tool calls and results;
- a marker for each step's decision token;
- one strip per fully stored layer (`full_L{l}`), shaded by residual norm. Hover a cell for the
  layer, token and value. A run with a `capture_error` shows the error instead of strips.

Strips are capped at the first 2000 tokens, which keeps a page under about 1 MB.
`view_diff(run_a, run_b)` writes `run_b/diff.html`. It puts the two runs side by side and lists:
- the first divergent step;
- changed calls, argument by argument;
- the branch's steer settings.

All run text is HTML-escaped: model output and tool results are untrusted.

## License
MIT; see [LICENSE](LICENSE).
