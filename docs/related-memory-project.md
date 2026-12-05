# Project: Teaching a small model to manage its own memory

Research notes, 5 December 2026. Sources are at the end. Most of them are preprints. Claims marked
*(unverified)* come from secondary write-ups, not the original paper.

---

## 1. Short answer: does this already exist?

**Yes. The core idea, a model trained with RL to compact or fold its own context, is taken.** It became
an active research area in 2025–2026, and at least two open models were trained this way. A project that
only says "I trained a model to summarize its own history" would repeat published work.

What's still open is listed in section 4. Those gaps are where a project can stand out.

## 2. Which models already use it

| Model | Who | How it manages memory | Evidence |
|---|---|---|---|
| **GLM-4.5-Air** (106B-A12B) | Tsinghua / Zhipu (GLM team) | **CompactionRL**: PPO trains the model to write summaries of its own history during rollouts, jointly with the task. SWE-bench Verified 66.4%, Terminal-Bench 2.0 26.2%: +6.6 and +4.9 points over the same model compacting only at inference. | Paper, arXiv 2607.05378 |
| **GLM-5.2** (~750B) | Zhipu | CompactionRL reportedly used in its training. | *(unverified)*: one blog |
| **Tongyi-DeepResearch-30B-A3B** | Alibaba Tongyi Lab | **ReSum**: periodic summaries of the history, plus ReSum-GRPO so the agent learns to reason from summaries. | Paper, arXiv 2509.13313. The summarizer model isn't public. |
| **Kimi K3** | Moonshot | RL penalties on long rollouts may teach it to save tokens. It compacts earlier than other models. | An inference by other researchers, not a documented method |
| **OpenAI Codex / GPT models** | OpenAI | Codex CLI auto-compacts at a token threshold (a fixed rule). An experimental context-management mode exists. How the models were trained isn't public. | Blog, and the "Letting Models Manage Their Own Context" study |
| **Claude Opus 4.6** | Anthropic | Has a compaction feature for long tasks. Whether training targets it isn't public. In one study it compacted on its own in only ~4% of tasks. | Same study *(numbers unverified)* |
| **MiniMax** | MiniMax | Nothing found. | — |

**Key point:** the open models that learn compaction are huge (30B–750B). Learned memory management in a
**small model (≤4B) that runs on a laptop or phone** remains under-explored. That is your angle.

## 3. Research papers already published (know these before you start)

| Paper | What it does | Model and scale | Code |
|---|---|---|---|
| Context-Folding / FoldGRPO (2510.11967, ICML 2026) | The agent branches into subtasks, then folds each branch into a short result. Dense per-token process rewards. Without RL, folding was *worse* than plain ReAct. | — | **Public:** `MiaoLu3/Context_Folding` (verl) |
| AgeMem (2601.01885) | summarize, store and discard as tool actions. Step-wise GRPO, 3-stage curriculum. | — | ? |
| SWE-MeM (2606.28434) | Memory-aware GRPO that splits rollouts at compression points. | Coding agents | ? |
| MemSearcher (2511.02805) | The search agent's own LLM manages its memory, trained end to end with multi-context GRPO. | — | ? |
| MEM1 | Fixed-size internal state learned with RL. Uses about 3× the tokens of ReSum for +1.2%. | — | ? |
| MEMENTO (2611.00244) | Context management for long-context agents, GRPO in modified verl. | Qwen3-8B | ? |
| ContextPilot (2608.28476) | Fine-grained RL for proactive context management. | Qwen3-30B-A3B summarizer | ? |
| AutoCompact (2610.02163) | Learns *when* to compact, for coding agents. | — | ? |
| RECAP (2611.31258) | Training long-horizon agents with compaction. | — | ? |
| ContextBudget (2604.01664) | Budget-aware context management for search agents. | — | ? |
| Learning Agent-Compatible Context Mgmt (2605.30785) | A separate 4B "manager" model compacts for other agents. | 4B manager | ? |
| Agent-R1 (2511.14460) | A sliding window beat append-only and LLM summaries on GSM8K (small models). | small | Public framework |
| Letting Models Manage Their Own Context: Where We Stand (2611.34147) | Measures how often frontier models compact on their own and how well. | GPT, Claude, Kimi, … | — |

## 4. Gaps that remain (taken from the papers' own limitations)

1. **A manager that helps one agent can hurt another.** A trained manager helped one agent and hurt
   another. Self-managing baselines (MemAct, SumAgent) were unstable and didn't beat ReAct on every
   agent. (2605.30785)
2. **Small managers lose evidence.** A 4B manager may not keep the facts strong agents need. (2605.30785)
3. **Rewrites break the KV cache.** Rewriting earlier context throws away cached states, so a compaction
   that saves tokens can still cost more time and money. Most papers count tokens, not real latency or
   cost. (2605.30785)
4. **Sparse, delayed rewards.** A reward only at the end of the task gives weak credit to each compaction.
   (ContextBudget)
5. **Narrow domains.** Most work tests search/QA browsing or SWE. Open-ended tool use, multi-session
   *chat assistants* and multimodal settings are barely tested. (ContextBudget)
6. **Faithfulness vs cost.** Keeping summaries faithful while bounding cost is called a key open problem
   in a 2026 harness survey.
7. **Small models.** Almost all published results use 8B–750B models.

## 5. The project worth building

### "Faithful, cache-aware memory for small models"

Train a **≤4B model** to manage its own memory with a reward that targets gaps 2, 3, 4 and 7 together:

```
reward = task_success
       − α · tokens_used
       − β · facts_lost          ← dense, checked by code (gap 2 and 4)
       + γ · kv_cache_reuse      ← real cost, not just tokens (gap 3)
```

- **facts_lost**: pull the figures, entities and value pairs out of the folded
  span, then check that each one survives in the summary. Code does the checking, with no LLM judge. That
  makes it cheap, dense and reliable. It gives a reward at *every* compaction, not just at the end of
  the task, which addresses gap 4.
- **kv_cache_reuse**: reward folds that keep the cached prefix intact (append-only folds, or folds only
  at block boundaries). Report the real time to first token and the $ cost, not only the token count.
  Nobody reports this.
- **Domain**: multi-session tool-using chat (gap 5), not another search or SWE benchmark.

### Recommended research questions (pick 1–2 for the write-up)
- RQ1: Does a dense fact-preservation reward beat a task-only reward (ReSum/FoldGRPO style) at the
  same token budget on a ≤4B model?
- RQ2: How much of the "tokens saved" from learned compaction is lost to KV-cache invalidation when you
  measure wall-clock time and $?
- RQ3: Does a memory policy learned on one small model transfer to another (gap 1, smaller scale)?

## 6. How to do it efficiently and cheaply

### Stack
- **Model:** Qwen3-1.7B, then 4B. These are the most-used small models for RL recipes.
- **RL library:**
  - **Unsloth GRPO + TRL** for single-GPU LoRA. It fits free Colab or Kaggle GPUs at 1.5B.
  - Move to **verl** only if you get an 80GB GPU (the Qwen docs: 1.7B GRPO on verl needs a single 80GB
    GPU and more than 64GB of RAM).
  - Read `MiaoLu3/Context_Folding` for how rollouts with folded contexts are implemented. Don't
    reimplement it from scratch.
- **Environment:** synthetic, cheap and checkable by code (no LLM judge, no paid API):
  - multi-session "assistant" tasks: facts appear early, change later, and are asked about at the end;
  - tool tasks with long tool outputs (JSON tables) where the final answer needs a figure from step 3;
  - a small context budget (4K–8K tokens) to force memory decisions. Small contexts keep RL affordable.
- **Memory tools the model can call:** `fold(span_id, summary)`, `drop(span_id)`, `recall(query)`
  (from a store outside the context), `note(text)`.

### Compute plan (free, but check the current allowances)
| Stage | Where | Notes |
|---|---|---|
| Environment, baselines, evals | Mac (Ollama) | No GPU needed. |
| SFT warm-start (teach the tool format) | Kaggle / Colab | LoRA at 1.7B, under 1 hour. Context-Folding found RL from scratch struggles. |
| GRPO runs | Kaggle (~30 GPU-hrs/week), Colab, Modal credits | 1.7B LoRA, 8K context, group size 4–8. |
| Final 4B run | Modal credits, or apply to Google TPU Research Cloud / HF community grants | Apply early, since approval takes weeks. |

### Baselines (must have)
1. No management (plain truncation).
2. Fixed rule: fold before cutting.
3. Prompted summary (no training).
4. Task-only RL reward (ReSum / FoldGRPO style).
5. Your reward.

### Metrics
Task accuracy · tokens · **facts kept %** · **wall-clock time and $ with KV cache** · how often it compacts
· transfer to a second model.

### Milestones (about 10–12 weeks)
| Week | Deliverable |
|---|---|
| 1 | Read FoldGRPO, ReSum, CompactionRL, 2605.30785 and 2611.34147 in full. Confirm the gaps still hold. |
| 2–3 | Environment, the fact extractor, the baselines, and the eval harness. |
| 4 | SFT warm-start on the memory-tool format. |
| 5–8 | GRPO: task-only reward, then the reward with facts lost added, then the KV-cache term. |
| 9–10 | Measure wall-clock and $ with the KV cache, transfer tests, ablations. |
| 11–12 | Paper or arXiv write-up, open-source environment and weights, blog post. |

### Risks
- **RL on free GPUs is slow:** stay at ≤4B and short contexts. Use LoRA. Cap the runs.
- **Reward hacking:** the model may copy every fact into the summary to dodge the penalty. The token
  penalty and a summary-length cap counter this, so check for it in samples.
- **Someone publishes first:** the field moves monthly, so re-check arXiv every 2 weeks.

## 7. Resume lines (fill in your real numbers)
- *"Trained a 1.7B model with GRPO to manage its own memory. A reward checked by code for lost facts cut
  facts dropped by X% versus task-only RL at the same token budget."*
- *"Showed that Y% of the tokens saved by learned compaction is lost to KV-cache invalidation. Open-sourced
  the environment, the reward and the weights."*

## 8. All ideas for this project (backlog)
- Fact-preservation reward checked by code (main idea).
- Compaction that keeps the KV cache (append-only folds, block-aligned folds).
- A memory policy that transfers across model families (Qwen to Llama to Gemma).
- Learned "when to compact" for small models (AutoCompact did it for coding agents only).
- Multi-session assistant memory where facts change (pair with the Memora / Supersede benchmarks).
- Distilling a big model's compactions (e.g., GLM or a frontier model) into a 1.7B model as a cheap
  warm start, then RL.
- A Tamil/Hindi version: does compaction drop more facts in non-English chats? (Ties to the
  multilingual idea.)
- An injection-safety reward: penalize keeping instructions that came from tool output (ties to
  "Bad Memory", 2607.14611).

## Sources
- [CompactionRL (2607.05378)](https://arxiv.org/pdf/2607.05378) · [alphaXiv](https://www.alphaxiv.org/abs/2607.05378)
- [Blog: Slipstream, SelfCompact, CompactionRL (GLM-5.2 claim)](https://codex.danielvaughan.com/2026/07/28/next-generation-context-compaction-slipstream-selfcompact-compactionrl-codex-cli-long-horizon-sessions/)
- [Letting Models Manage Their Own Context: Where We Stand (2611.34147)](https://arxiv.org/pdf/2611.34147) · [summary article](https://i10x.ai/news/ai-agents-manage-own-context-compaction-study)
- [ReSum (2509.13313)](https://arxiv.org/pdf/2509.13313)
- [Context-Folding (2510.11967)](https://arxiv.org/pdf/2510.11967) · [code](https://github.com/MiaoLu3/Context_Folding)
- [AgeMem (2601.01885)](https://arxiv.org/pdf/2601.01885) · [SWE-MeM (2606.28434)](https://arxiv.org/pdf/2606.28434) · [MemSearcher (2511.02805)](https://arxiv.org/pdf/2511.02805) · [Agent-R1 (2511.14460)](https://arxiv.org/pdf/2511.14460)
- [MEMENTO (2611.00244)](https://arxiv.org/pdf/2611.00244) · [ContextPilot (2608.28476)](https://arxiv.org/pdf/2608.28476) · [AutoCompact (2610.02163)](https://arxiv.org/pdf/2610.02163) · [RECAP (2611.31258)](https://arxiv.org/pdf/2611.31258)
- [ContextBudget (2604.01664)](https://arxiv.org/pdf/2604.01664) · [Agent-Compatible Context Management (2605.30785)](https://arxiv.org/html/2605.30785v1)
- [Harness survey (preprints.org)](https://www.preprints.org/manuscript/202606.1312)
- [Qwen verl docs](https://qwen.readthedocs.io/en/latest/training/verl.html)
- [Bad Memory (2607.14611)](https://arxiv.org/pdf/2607.14611) · [Memora (2604.20006)](https://arxiv.org/pdf/2604.20006) · [Supersede (2606.27472)](https://arxiv.org/html/2606.27472v1)
