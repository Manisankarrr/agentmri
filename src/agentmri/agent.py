"""A minimal tool-using agent loop that records a replayable trace."""

import ast
import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentmri.spans import Span, span_map
from agentmri.templates import GEMMA3_TOOLS

# An unclosed block (generation cut off mid-call) still counts, so it gets parsed or reported.
_BLOCK = re.compile(r"```tool_code[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL)


def _parse_block(src: str) -> dict:
    """One tool_code block -> a call dict. Raises ValueError with a message for the model."""
    try:
        node = ast.parse(src.strip(), mode="eval").body
    except SyntaxError as e:
        raise ValueError(f"syntax error: {e.msg}") from None
    # Google's Gemma examples wrap the call in print(...): unwrap exactly one print around one call.
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"
            and len(node.args) == 1 and not node.keywords and isinstance(node.args[0], ast.Call)):
        node = node.args[0]
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
        raise ValueError("expected exactly one call like name(key=value, ...)")
    if node.args or any(k.arg is None for k in node.keywords):
        raise ValueError("use keyword arguments only, like name(key=value)")
    args = {}
    for k in node.keywords:
        try:
            value = ast.literal_eval(k.value)  # literals only: model output is never eval'd
        except (ValueError, SyntaxError, TypeError):
            raise ValueError(f"argument {k.arg!r} is not a literal") from None
        try:
            # tuples, sets, inf (1e999): wouldn't round-trip a trace as valid JSON
            if json.loads(json.dumps(value, allow_nan=False)) != value:
                raise TypeError
        except (TypeError, ValueError):
            raise ValueError(f"argument {k.arg!r} is not JSON (use str, number, bool, None, list, dict)") from None
        args[k.arg] = value
    return {"type": "function", "function": {"name": node.func.id, "arguments": args}}


def _blocks(text: str) -> list[tuple[re.Match, dict | str]]:
    """Every tool_code block with its parsed call, or an error string if malformed."""
    out = []
    for m in _BLOCK.finditer(text):
        try:
            out.append((m, _parse_block(m.group(1))))
        except ValueError as e:
            out.append((m, f"error: malformed tool_code block: {e}"))
    return out


def parse_tool_calls(text: str) -> tuple[list[dict], list[str]]:
    """Return (calls, errors): parsed tool_code calls in order, and one error per malformed block."""
    blocks = [r for _, r in _blocks(text)]
    return [r for r in blocks if isinstance(r, dict)], [r for r in blocks if isinstance(r, str)]


def _call_tool(tools: Any, step: int, name: str, args: dict) -> str:
    if not isinstance(tools, Mapping):  # e.g. RecordedTools
        return tools(step, name, args)
    if name not in tools:
        return f"error: unknown tool {name!r}; available: {', '.join(tools)}"
    try:
        return str(tools[name](**args))
    except Exception as e:  # the model sees the failure and the run goes on
        return f"error: {name} raised {type(e).__name__}: {e}"


@dataclass
class Trace:
    messages: list[dict]
    tool_schemas: list[dict] | None = None
    calls: list[dict] = field(default_factory=list)  # {step, name, arguments, result}, in call order
    model_id: str | None = None
    template_hash: str | None = None
    sampling: dict = field(default_factory=dict)
    seed: int | None = None
    stop_reason: str | None = None  # "final_answer" | "max_steps"
    prompt_ids: list[list[int]] = field(default_factory=list)  # step k's exact model input
    generated_ids: list[list[int]] = field(default_factory=list)  # step k's exact output tokens
    dtype: str | None = None  # the model's dtype when the run was recorded, e.g. "float16"
    max_steps: int | None = None
    branched_at: int | None = None  # set by branch(): steps before this are copied from the original
    steer: dict | None = None  # set by branch(): {layer, alpha, vector_norm, vector_hash}
    n_start_messages: int | None = None  # messages given to run_agent; generated steps come after them
    generation_config: dict | None = None  # model.generation_config diff (e.g. Gemma's implicit top_k/top_p)

    def save(self, dir: str | Path) -> Path:
        """Write dir/trace.jsonl and dir/meta.json; activation shards can sit beside them later."""
        d = Path(dir)
        d.mkdir(parents=True, exist_ok=True)
        meta = asdict(self)
        msgs = meta.pop("messages")
        (d / "trace.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in msgs))
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
        return d

    @classmethod
    def load(cls, dir: str | Path) -> "Trace":
        d = Path(dir)
        msgs = [json.loads(line) for line in (d / "trace.jsonl").read_text().splitlines()]
        return cls(messages=msgs, **json.loads((d / "meta.json").read_text()))


def template_hash(chat_template: str) -> str:
    return hashlib.sha256(chat_template.encode()).hexdigest()[:16]


def run_agent(
    generate: Callable[[list[dict], list[dict] | None], str],
    tools: Mapping[str, Callable] | Callable[[int, str, dict], str],
    messages: list[dict],
    tool_schemas: list[dict] | None,
    max_steps: int = 8,
    start_step: int = 0,
) -> Trace:
    """Generate, run tool calls, feed results back; stop on a reply without calls or at max_steps.

    tools is a dict name -> callable, or a callable (step, name, arguments) -> str such as
    RecordedTools. If generate has .meta and .prompt_ids (see hf_generator), the trace keeps them.
    start_step numbers the first step (branch() resumes a run mid-way); max_steps counts from 0.
    """
    messages = [dict(m) for m in messages]
    prompts = getattr(generate, "prompt_ids", None)
    outputs = getattr(generate, "generated_ids", None)
    first_prompt = len(prompts) if prompts is not None else 0
    trace = Trace(messages, tool_schemas, **getattr(generate, "meta", {}), max_steps=max_steps,
                  n_start_messages=len(messages))
    for step in range(start_step, max_steps):
        text = generate(messages, tool_schemas)
        blocks = _blocks(text)
        calls = [r for _, r in blocks if isinstance(r, dict)]
        # Parsed blocks are re-rendered from tool_calls by the template; malformed ones stay in
        # content so the model still sees what it wrote next to the error.
        content = text
        for m, r in reversed(blocks):
            if isinstance(r, dict):
                content = content[: m.start()] + content[m.end() :]
        msg = {"role": "assistant", "content": content.strip(), "raw": text}
        if calls:
            msg["tool_calls"] = calls
        messages.append(msg)
        if not blocks:
            trace.stop_reason = "final_answer"
            break
        for c in calls:
            name, args = c["function"]["name"], c["function"]["arguments"]
            result = _call_tool(tools, step, name, args)
            trace.calls.append({"step": step, "name": name, "arguments": args, "result": result})
            messages.append({"role": "tool", "content": result})
        # shortcut: malformed-block errors come after the valid calls' results, not in block order.
        messages += [{"role": "tool", "content": r} for _, r in blocks if isinstance(r, str)]
    else:
        trace.stop_reason = "max_steps"
    if prompts is not None:
        trace.prompt_ids = [list(p) for p in prompts[first_prompt:]]
    if outputs is not None:
        trace.generated_ids = [list(g) for g in outputs[first_prompt:]]
    return trace


class RecordedTools:
    """Serve recorded tool results while a replay makes the same calls as the recorded run.

    The first call that differs (name, arguments or step, at the same position) sets
    diverged_at to its step; from then on live_tools answers, or an error if there are none.
    """

    def __init__(self, trace: Trace, live_tools: Mapping[str, Callable] | None = None, from_step: int = 0):
        self.calls, self.live_tools = trace.calls, live_tools
        self.position = sum(c["step"] < from_step for c in trace.calls)  # a branch resumes at from_step
        self.diverged_at: int | None = None

    def __call__(self, step: int, name: str, args: dict) -> str:
        if self.diverged_at is None and self.position < len(self.calls):
            rec = self.calls[self.position]
            if (rec["step"], rec["name"], rec["arguments"]) == (step, name, args):
                self.position += 1
                return rec["result"]
        if self.diverged_at is None:
            self.diverged_at = step
        if self.live_tools is None:
            return f"error: no recorded result for {name} and no live tools after divergence"
        return _call_tool(self.live_tools, step, name, args)


def encode_ids(encoded: Any) -> list[int]:
    """apply_chat_template output (a list, or a BatchEncoding in newer transformers) -> token ids."""
    return list(encoded["input_ids"] if isinstance(encoded, Mapping) else encoded)


def hf_generator(model: Any, tokenizer: Any, chat_template: str = GEMMA3_TOOLS, max_new_tokens: int = 256,
                 seed: int = 0, **sampling: Any) -> Callable[[list[dict], list[dict] | None], str]:
    """A generate() for run_agent backed by a Hugging Face model. Greedy unless sampling says otherwise.

    The model is used as given: pick its dtype at load time (float16 on a T4, which has no bf16).
    """
    import torch

    sampling = {"do_sample": False, "max_new_tokens": max_new_tokens, **sampling}

    def generate(messages: list[dict], tool_schemas: list[dict] | None) -> str:
        ids = encode_ids(tokenizer.apply_chat_template(
            messages, tools=tool_schemas, chat_template=chat_template, add_generation_prompt=True, tokenize=True))
        generate.prompt_ids.append(ids)
        # Seed by step, so a replay that reaches step k with the same prompt samples the same reply.
        torch.manual_seed(seed + sum(m["role"] == "assistant" for m in messages))
        x = torch.tensor([ids], device=model.device)
        with torch.no_grad():
            out = model.generate(x, attention_mask=torch.ones_like(x), **sampling)
        new = out[0, len(ids):].tolist()
        generate.generated_ids.append(new)
        return tokenizer.decode(new, skip_special_tokens=True)

    generate.prompt_ids, generate.generated_ids = [], []
    generate.meta = {"model_id": getattr(model.config, "_name_or_path", None),
                     "template_hash": template_hash(chat_template), "sampling": sampling, "seed": seed,
                     "dtype": str(model.dtype).removeprefix("torch."),
                     "generation_config": (model.generation_config.to_diff_dict()
                                           if getattr(model, "generation_config", None) else None)}
    return generate


def check_alignment(trace: Trace, tokenizer: Any, chat_template: str = GEMMA3_TOOLS) -> list[Span]:
    """Assert one forward pass over the final run sees each step's exact input as a prefix.

    Returns the span map, so step k's decision token is position len(trace.prompt_ids[k]) - 1.
    """
    if trace.template_hash is not None and trace.template_hash != template_hash(chat_template):
        raise ValueError(
            f"chat_template hash {template_hash(chat_template)} != recorded {trace.template_hash}: the template "
            "changed since this run was recorded (likely an agentmri upgrade); pass the original chat_template")
    spans = span_map(tokenizer, trace.messages, trace.tool_schemas, chat_template)
    full = encode_ids(tokenizer.apply_chat_template(
        trace.messages, tools=trace.tool_schemas, chat_template=chat_template, tokenize=True))
    for k, p in enumerate(trace.prompt_ids):
        if full[: len(p)] != p:
            raise ValueError(f"step {k}'s prompt is not a prefix of the final rendered run")
    return spans
