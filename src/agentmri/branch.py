"""Replay a recorded run from step k, optionally steering one decoder layer, and diff the branches."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from agentmri.agent import RecordedTools, Trace, check_alignment, hf_generator, run_agent
from agentmri.capture import decoder_layers, load_activations
from agentmri.templates import GEMMA3_TOOLS


@dataclass
class Diff:
    first_divergent_step: int | None  # first step whose assistant text differs; None if identical
    calls_added: list[dict]  # calls only the branch made (extra calls within a step)
    calls_removed: list[dict]  # calls only the original made
    calls_changed: list[dict]  # same step and index in it, different name or arguments (argument-level diff)
    stop_reason: tuple[str | None, str | None]
    steps: tuple[int, int]
    generated_tokens: tuple[int, int]
    replay_diverged_at: int | None  # RecordedTools' first unmatched call step


def compare(a: Trace, b: Trace, replay_diverged_at: int | None = None) -> Diff:
    """Diff two runs of the same task, step by step and call by call."""
    ra, rb = ([m.get("raw", m["content"]) for m in t.messages if m["role"] == "assistant"] for t in (a, b))
    first = next((k for k in range(max(len(ra), len(rb))) if k >= min(len(ra), len(rb)) or ra[k] != rb[k]), None)
    changed, added, removed = [], [], []
    for step in sorted({c["step"] for c in a.calls + b.calls}):  # align by (step, index within step)
        xs, ys = ([c for c in t.calls if c["step"] == step] for t in (a, b))
        for x, y in zip(xs, ys):
            if (x["name"], x["arguments"]) != (y["name"], y["arguments"]):
                keys = sorted(set(x["arguments"]) | set(y["arguments"]))
                changed.append({"step": step, "name": (x["name"], y["name"]), "arguments": {
                    k: (x["arguments"].get(k), y["arguments"].get(k))
                    for k in keys if x["arguments"].get(k) != y["arguments"].get(k)}})
        added += ys[len(xs):]
        removed += xs[len(ys):]
    return Diff(first, added, removed, changed, (a.stop_reason, b.stop_reason),
                (len(ra), len(rb)), (sum(map(len, a.generated_ids)), sum(map(len, b.generated_ids))),
                replay_diverged_at)


def branch(trace: Trace, model: Any, tokenizer: Any, at_step: int, steer: tuple[int, torch.Tensor, float] | None = None,
           live_tools: dict | None = None, chat_template: str = GEMMA3_TOOLS,
           max_steps: int | None = None) -> tuple[Trace, Diff]:
    """Re-generate the run from step at_step, with the same sampling settings and seed.

    Messages before step at_step's reply are kept exactly as recorded; tool results come from the
    recording until a call differs, then from live_tools (or an error). steer = (layer, vector, alpha)
    adds alpha * vector to that decoder layer's output at every position from step at_step's decision
    token on. With steer=None on the same device the branch must equal the original (greedy).
    max_steps defaults to the recorded one; traces from before it was recorded must pass it.
    """
    max_steps = max_steps or trace.max_steps
    if max_steps is None:
        raise ValueError("this trace predates recorded max_steps: pass branch(..., max_steps=N) with the value "
                         "the run used, or the branch may stop at a different step than the original")
    check_alignment(trace, tokenizer, chat_template)  # also refuses a trace recorded with another template
    dtype = str(model.dtype).removeprefix("torch.")
    if trace.dtype is not None and trace.dtype != dtype:
        raise ValueError(f"model is {dtype} but the run was recorded in {trace.dtype}: "
                         "branch on the same dtype the run was recorded with")
    start = trace.n_start_messages or 0  # assistant turns in the starting history are not steps
    replies = [i for i, m in enumerate(trace.messages) if m["role"] == "assistant" and i >= start]
    if not 0 <= at_step < min(len(replies), len(trace.prompt_ids)):
        raise ValueError(f"at_step {at_step} out of range: the trace has {len(trace.prompt_ids)} recorded steps")
    decision = len(trace.prompt_ids[at_step]) - 1
    gen = hf_generator(model, tokenizer, chat_template, seed=trace.seed or 0, **trace.sampling)
    tools = RecordedTools(trace, live_tools, from_step=at_step)

    handle, steer_meta = None, None
    if steer is not None:
        layer, vector, alpha = steer
        delta = (alpha * vector.detach().float()).to(model.dtype).to(model.device)

        def add(module, args, kwargs, out):
            pos = kwargs.get("position_ids")
            if pos is None:
                raise RuntimeError("decoder layer got no position_ids; can't find the decision token")
            h = out[0] if isinstance(out, tuple) else out
            h = h + (pos[0] >= decision).to(h.dtype)[None, :, None] * delta  # cached steps see absolute positions
            return (h, *out[1:]) if isinstance(out, tuple) else h

        handle = model.get_submodule(decoder_layers(model))[layer].register_forward_hook(add, with_kwargs=True)
        raw = vector.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        steer_meta = {"layer": layer, "alpha": alpha, "vector_norm": vector.float().norm().item(),
                      "vector_hash": hashlib.sha256(raw).hexdigest()[:16]}
    try:
        new = run_agent(gen, tools, trace.messages[: replies[at_step]], trace.tool_schemas,
                        max_steps=max_steps, start_step=at_step)
    finally:
        if handle is not None:
            handle.remove()  # the caller's model is unchanged afterwards
    if new.prompt_ids[0] != trace.prompt_ids[at_step]:
        raise RuntimeError(f"branch prompt differs from the recorded step {at_step} prompt")

    new.calls = [c for c in trace.calls if c["step"] < at_step] + new.calls
    new.prompt_ids = trace.prompt_ids[:at_step] + new.prompt_ids
    new.generated_ids = trace.generated_ids[:at_step] + new.generated_ids
    new.branched_at, new.steer, new.n_start_messages = at_step, steer_meta, trace.n_start_messages
    return new, compare(trace, new, tools.diverged_at)


def steering_vector(runs_a: list[str | Path], runs_b: list[str | Path], layer: int, site: str = "decision") -> torch.Tensor:
    """mean(A) - mean(B) of the stored decision activations at `layer`, pooled over every step of every
    run (accumulated in float32, returned in the shards' dtype). The simplest baseline."""
    if site != "decision":
        raise ValueError("only site='decision' is stored for every layer")

    def mean(runs):
        acts = [load_activations(r)[0]["decision"][:, layer] for r in runs]
        if not acts:
            raise ValueError("need at least one run in each set")
        return torch.cat(acts).float().mean(0), acts[0].dtype

    (ma, dtype), (mb, _) = mean(runs_a), mean(runs_b)
    return (ma - mb).to(dtype)
