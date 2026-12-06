# agentmri

Interpretability for LLM agents, from capture to steering: record an agent run with activations
aligned to each step, probe any step, replay from any turn with steering, and compare the branches.

Status: early. Done so far: `span_map` (every token of a run → its message), a Gemma 3 tool-calling
chat template, and an agent loop that records a replayable trace.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from agentmri import RecordedTools, Trace, capture, check_alignment, hf_generator, run_agent

tok = AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it")
model = AutoModelForCausalLM.from_pretrained("unsloth/gemma-3-1b-it")
tools = {"get_weather": lambda city: f"31 C sunny in {city}"}
schemas = [{"type": "function", "function": {"name": "get_weather", "parameters": {"city": "string"}}}]
trace = run_agent(hf_generator(model, tok), tools, [{"role": "user", "content": "Weather in Chennai?"}], schemas)
trace.save("runs/0")                        # trace.jsonl + meta.json
check_alignment(Trace.load("runs/0"), tok)  # each step's input is a prefix of one forward pass
replay = run_agent(hf_generator(model, tok), RecordedTools(trace), trace.messages[:1], schemas)
capture(trace, model, tok, "runs/0")        # + activations.safetensors (one forward pass, native dtype)
```

Greedy runs repeat exactly on the same device and dtype. They are not guaranteed to match across
devices (CPU vs CUDA vs MPS) or dtypes, because kernels round differently, so compare branches recorded
on the same setup. Load the model in the dtype you want before calling `hf_generator`: float16 on a
T4 (no bf16). `capture` raises on inf/NaN, which is how Gemma 3 float16 overflow shows up.

Check how often a model follows the tool-call format (Kaggle/Colab T4):
`python scripts/format_rate.py unsloth/gemma-3-1b-it --n 20`

Research and plan: [docs/research.md](docs/research.md).

```bash
uv run pytest
```
