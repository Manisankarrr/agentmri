# agentmri

Interpretability for LLM agents, from capture to steering: record an agent run with activations
aligned to each step, probe any step, replay from any turn with steering, and compare the branches.

Status: early. Done so far: `span_map`, which maps every token of a run to its message
(system, user, assistant, tool call, tool result).

Research and plan: [docs/research.md](docs/research.md).

```bash
uv run pytest
```
