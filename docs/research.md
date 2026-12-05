# Project: Interpretability for agents, from capture to steering

Research notes, 5 December 2026. Sources are at the end. Most are preprints or READMEs, and I read
snippets, not full code. Re-check the "closest competitors" section before starting.

---

## 1. The gap

Two kinds of tools exist, and **nothing joins them**:

| Kind | Tools | What they do | What they lack |
|---|---|---|---|
| **Agent trajectory tools** | `dreadnode/agent-lens` | Records multi-session agent runs. Replays any turn and branches from it. An LLM judge reviews the run. | **Doesn't capture activations.** |
| **Activation tools** | TransformerLens, NNsight, nnterp, SAELens | Capture activations, patch them, probe them and steer the model. | Built for single prompts. A 2026 paper says they don't model agent trajectories or environment steps. |
| **Fast serving with hooks** | `vllm-lens`, `vllm-steering`, realmlabs vLLM fork, OrigaMI | Capture activations and steer at serving speed, per request. | Work per request, with no idea of an agent run, its steps or its tool calls. |
| **Research code** | "Beyond the Black Box" (2605.06890) | Probes on multi-step function-calling traces (tool needed? tool risk?). GPT-OSS 20B and Gemma 3 27B. Late layers carry the signal. | A one-off study, not a reusable toolkit. Single dataset (Nemotron function-calling). |

**The project:** one library that joins them. Record an agent run with activations aligned to each step →
probe any step → replay from any turn with steering → compare the branches → view it all.

## 2. Closest competitors (check these first)

- **OrigaMI** (2607.22595, Technion, v2 9 Nov 2026), "an LLM serving system with first-class
  interpretability apps". **Checked 5 Dec 2026:** it's a vLLM feature for live steering, probes and SAE
  apps per request (a Python DSL compiled into the CUDA graph; Llama-3.1-8B, Mistral, Mixtral, Qwen3).
  It stores no activations: outputs are "a few bytes per request". The checked parts never mention
  agents, tool calls, turns, replay or branching, and they describe no probe training or viewer. No code
  link was found.
  Overlap: (a) capture aligned to spans **partial** · (b) probes per step **none** · (c) replay, branching
  and diffs **partial** (steering only) · (d) viewer **none**. **Verdict: the gap stands.** Possible
  backend later. Its limits: requests sharing a prefix-cache entry can't run different apps, and each new
  architecture needs hooks added by hand.
- **dreadnode/agent-lens**: check its issues and roadmap for activation capture.
- **vllm-steering** already has *dynamic, activation-conditioned steering*. Reuse it as a backend.

## 3. Design: how to do it efficiently

### 3.1 The core idea: activations aligned to spans

Every token in the context belongs to a **span**: system prompt, user turn k, assistant reasoning, tool
call (name and arguments), tool result, or summary. Store the token→span map next to the activations.
Then you can ask, for example:
- "the residual stream at the last token before the tool call at step 7";
- "the mean activation over tool result 3";
- "how much attention the argument tokens paid to the tool result they came from".

This map is what single-prompt tools lack. It is your main contribution and should be cheap to build.

### 3.2 Capture backends (pluggable)
| Backend | Use when | Why |
|---|---|---|
| **NNsight** on Hugging Face models | Research and correctness | Exact HF numerics. TransformerLens reimplements models and can drift numerically, and a 2026 benchmark found it ~2.2× slower. |
| **vllm-lens / vllm-steering** | Collecting many runs | Serving speed. Steering per request through OpenAI-compatible endpoints. |
| llama.cpp control vectors | Demos on a laptop | Steering only, no capture. |

### 3.3 Storage, the main efficiency problem

A full capture is huge (every layer × every token × hidden size × every step). Strategies, from the research:
- **Keep the native precision:** bf16 forward means bf16 storage, which is lossless. int8 halves the size
  but adds error (fp16 at 1536 B/token vs rot-int8 at 772 B/token on the measured model).
- **Store selectively by default**, the nnsight tutorial approach (10.7 GiB instead of 69 GiB):
  - **decision tokens at full detail:** the last token before each tool call and before each final
    answer, at all layers;
  - **span means:** one vector per span per layer;
  - **every token at a few chosen layers** (late layers carry tool decisions, per 2605.06890);
  - every token at every layer only for a small sample of runs.
- **Compression:** int8 + zstd gives up to 3.6× smaller files (CLT-Forge). Offer it as an option.
- **Format:** sharded safetensors or Arrow, one shard per run, plus a JSONL trace (OpenAI message format)
  and the span map. Sharding makes interrupted runs resumable.

### 3.4 Deterministic replay, so branches are fair
- **Record every tool result** on the first run. When replaying, serve the recorded results, so the
  environment can't change between branches.
- Fix the seed and the sampling settings. Branch at turn *k* with an intervention: steering vector,
  feature ablation, or activation patch from another run.
- **Compare branches:** first point where the runs diverge, differences in tool-call arguments, outcome,
  tokens used.

### 3.5 Probes with the right controls built in
- Per-step logistic-regression probes on decision tokens.
- **Split by task by default.** "Doomed from the Start" (2607.06503) claimed early failure prediction, and
  a follow-up (2610.05572) showed the signal may only reflect how hard the task is. Your toolkit should
  enforce task-grouped splits and report a probe trained on task identity alone as a baseline. That one
  feature makes it more rigorous than existing research code.
- Option to probe raw activations or SAE features. 2605.06890 found raw activations sometimes more
  accurate, and SAE features easier to interpret.

### 3.6 SAE features at no cost
- **Gemma Scope 2:** SAEs and transcoders for **every layer of every Gemma 3 model** (270M, 1B, 4B, 12B,
  27B), base and instruction-tuned, plus cross-layer transcoders for 270M and 1B. Loads with SAELens.
- Use Gemma 3 1B or 4B as the default model. It fits free GPUs, and the SAEs come ready-made.

### 3.7 Viewer
- A static HTML page per run: the steps in a timeline; click a step to see probe scores, top SAE
  features and the branch comparison. No server needed. Can be published on GitHub Pages.

## 4. MVP scope (first public release)
1. `capture(agent_loop, model)`: runs the agent and saves the trace, span map and selective activations.
2. `probe(runs, label_fn, site="pre_tool_call")`: task-grouped split with baselines.
3. `branch(run, at_step, intervention)`: replay with recorded tools, then a diff.
4. `view(run)`: static HTML.
5. One backend (NNsight + HF), one model family (Gemma 3 1B/4B), one demo.

Leave out for v1: vLLM backend, multiple model families, a web server, training your own SAEs.

## 5. Demos: each one stands alone as a finding
1. **Why tool arguments go wrong** (main research): probe and steer argument-level errors in multi-turn
   runs. 2605.07990 reported that argument steering *failed* (0/30) and tested only single turns. Answer it.
2. **Loops seen from inside the model:** find the signal before a repeated tool call. Catch loops that
   hash-based detectors miss (changing timestamps, slightly altered arguments).
3. **Reproduce a small Tool-Need probe:** rebuild 2605.06890 on Gemma 3 4B with task-grouped splits, and
   check whether the reported accuracy holds.
4. **Multilingual argument values:** does an English internal route cause wrong-language parameter values
   (Lost in Execution, 2601.05366)? Causal test with branch().
5. **Numbers misquoted from tool output:** where in the model does a figure from tool result 3 get
   miscopied?

## 6. Compute plan (free)
| Task | Where |
|---|---|
| Develop the toolkit, run unit tests on Gemma 3 270M | Mac (CPU/MPS) |
| Captures and probes on Gemma 3 1B/4B | Kaggle / Colab T4 (16 GB; use fp16, since T4 has no bf16) |
| Larger runs (12B) or the vLLM backend | Modal credits |
| Agent tasks | Synthetic tool environments + BFCL multi-turn (public) |

## 7. Milestones (about 8 weeks for v1, then demos)
| Week | Deliverable |
|---|---|
| 1 | Read OrigaMI, 2605.06890, the agent-lens code and the vllm-lens code. Decide: build on top or stand alone. |
| 2–3 | Agent loop, span map, NNsight capture, selective storage format. |
| 4 | Deterministic replay plus branch() with steering. |
| 5 | Probes with task-grouped splits and baselines, plus Gemma Scope 2 features. |
| 6 | Static viewer, docs, PyPI release. |
| 7–8 | Demo 1 (tool arguments) write-up on LessWrong or arXiv. |
| 9+ | Demos 2–5, vLLM backend. |

## 8. Resume lines (fill in your real numbers)
- *"Built an open-source toolkit for interpretability across whole agent runs: activations aligned to each
  span, deterministic replay with steering, and probes with task-grouped splits. On PyPI, N users."*
- *"Used it to show why LLM agents get tool arguments wrong in multi-turn chats. Steering cut argument
  errors by X% on Gemma 3 4B, where earlier work reported that argument steering fails."*

## 9. All ideas for this project (backlog)
- Span-aligned activation capture for agents (core).
- Selective storage presets: decision tokens, span means, chosen layers.
- Deterministic replay with recorded tool results, and branch diffs.
- Probes that enforce task-grouped splits (fixes the 2607.06503 vs 2610.05572 confound).
- Tool-argument error mechanism and steering (demo 1).
- Activation-based loop detection versus hash-based detectors (demo 2).
- Reproduce and stress-test Tool-Need/Tool-Risk probes (demo 3).
- English-pivot → wrong-language argument values, causal test (demo 4).
- Number miscopying from tool output (demo 5).
- Probe-triggered steering in llama.cpp for local models (check whether llama.cpp already has it).
- vLLM backend through vllm-lens / vllm-steering for large-scale collection.
- Link to the memory project (01): view what a compaction step does inside the model, and which facts
  the activations still hold after a fold.

## Sources
- [dreadnode/agent-lens](https://github.com/dreadnode/agent-lens)
- [Capability-typed interface for world-model interpretability (2606.09936)](https://arxiv.org/pdf/2606.09936)
- [nnterp (2511.14465)](https://arxiv.org/pdf/2511.14465) · [NNbench (2612.00974)](https://arxiv.org/pdf/2612.00974)
- [Beyond the Black Box: Interpretability of Agentic AI Tool Use (2605.06890)](https://arxiv.org/pdf/2605.06890) · [LessWrong post](https://www.lesswrong.com/posts/Zd4zNxHoJwZmmuLrq/rogue-ai-agents-is-surface-level-monitoring-enough)
- [vllm-lens](https://github.com/senku14x/vllm-lens) · [vllm-steering](https://github.com/DGoettlich/vllm-steering) · [realmlabs vLLM fork](https://github.com/realmlabs-ai/vllm) · [OrigaMI (2607.22595)](https://arxiv.org/pdf/2607.22595)
- [nnsight dataset-scale activation caching](https://nnsight.net/tutorials/tutorials/engineering/activation_caching/) · [CLT-Forge (2603.21014)](https://arxiv.org/pdf/2603.21014) · [Activation-cache compression (2611.08551)](https://arxiv.org/html/2611.08551)
- [Gemma Scope 2 (DeepMind)](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/) · [HF: gemma-scope-2-4b-it](https://huggingface.co/google/gemma-scope-2-4b-it)
- [Doomed from the Start (2607.06503)](https://arxiv.org/abs/2607.06503) · [Disentangling Task Difficulty (2610.05572)](https://arxiv.org/html/2610.05572)
- [Tool Calling is Linearly Readable and Steerable (2605.07990)](https://arxiv.org/html/2605.07990v1)
- [Lost in Execution (2601.05366)](https://arxiv.org/pdf/2601.05366) · [The Readout Shortcut (2605.22870)](https://arxiv.org/pdf/2605.22870)
- [hermes-agent loop issue](https://github.com/NousResearch/hermes-agent/issues/512) · [llama.cpp control vectors](https://lemmy.world/post/13208947)
