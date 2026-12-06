"""One forward pass over a recorded run, stored selectively in the model's native dtype."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import nnsight
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from agentmri.agent import Trace, check_alignment, encode_ids
from agentmri.templates import GEMMA3_TOOLS

SHARD = "activations.safetensors"


def default_layers_full(n_layers: int) -> list[int]:
    """Three late layers (60%, 80%, last): tool decisions are read out late (2605.06890)."""
    return sorted({round(f * (n_layers - 1)) for f in (0.6, 0.8, 1.0)})


def decoder_layers(model: torch.nn.Module) -> str:
    """Dotted path of the text decoder's layer list (model.layers, or language_model.layers in Gemma 3 4B+)."""
    n = model.config.get_text_config().num_hidden_layers
    found = [name for name, m in model.named_modules()
             if name.endswith("layers") and isinstance(m, torch.nn.ModuleList) and len(m) == n
             and "vision" not in name]
    if len(found) != 1:
        raise ValueError(f"can't find the decoder layer list (candidates: {found})")
    return found[0]


def capture(trace: Trace, model: Any, tokenizer: Any, run_dir: str | Path, layers_full: list[int] | None = None,
            chat_template: str = GEMMA3_TOOLS) -> Path:
    """Run the final rendered trace through the model once and write run_dir/activations.safetensors.

    Stores the residual stream after each decoder layer, before the final norm. (HF's
    hidden_states[i + 1] is layer i's output, except the last entry, which has the final norm
    applied; we read layer outputs directly, so every layer is stored the same way.)
      decision  [n_steps, n_layers, d_model]  at each step's decision token (last prompt token)
      span_mean [n_spans, n_layers, d_model]  mean over each span's tokens
      full_L{l} [n_tokens, d_model]           every token, for l in layers_full
    The trace is saved alongside, so run_dir holds trace.jsonl, meta.json and the shard.
    """
    spans = check_alignment(trace, tokenizer, chat_template)
    if not trace.prompt_ids:
        raise ValueError("trace has no prompt_ids (record it with hf_generator), so decision tokens are unknown")
    ids = encode_ids(tokenizer.apply_chat_template(
        trace.messages, tools=trace.tool_schemas, chat_template=chat_template, tokenize=True))
    path = decoder_layers(model)
    n = len(model.get_submodule(path))
    layers_full = default_layers_full(n) if layers_full is None else sorted(layers_full)

    # Plain NNsight, not LanguageModel: LanguageModel builds an HF pipeline that moves the model to
    # the default accelerator. NNsight only hooks modules, so the model stays where it is.
    lm = nnsight.NNsight(model)
    envoy = lm
    for part in path.split("."):
        envoy = getattr(envoy, part)
    outs = []  # created outside the trace: names first bound inside it don't survive the block
    with torch.no_grad(), lm.trace(input_ids=torch.tensor([ids], device=model.device)):
        for i in range(n):
            outs.append(envoy[i].output.save())
    h = torch.stack([(o[0] if isinstance(o, tuple) else o)[0] for o in outs]).cpu()  # [n_layers, n_tokens, d]

    # Every stored value is derived from h (span means cover all tokens), so checking h checks them all.
    bad = ~torch.isfinite(h).all(-1)
    if bad.any():
        layer, pos = bad.nonzero()[0].tolist()
        raise FloatingPointError(
            f"non-finite residual at layer {layer}, token {pos} ({h.dtype}); "
            "float16 overflow? load the model in float32 or bfloat16")

    decision_positions = [len(p) - 1 for p in trace.prompt_ids]
    tensors = {
        "decision": h[:, decision_positions].transpose(0, 1).contiguous(),
        # accumulate in float32, store in the native dtype
        "span_mean": torch.stack([h[:, s.start:s.end].float().mean(1) for s in spans]).to(h.dtype),
        **{f"full_L{l}": h[l].clone() for l in layers_full},
    }
    meta = {
        "residual": "decoder layer output, before the final norm",
        "layers": n, "layers_full": layers_full, "n_tokens": len(ids),
        "decision_positions": decision_positions, "spans": [asdict(s) for s in spans],
        "dtype": str(h.dtype).removeprefix("torch."), "model_id": trace.model_id,
        "template_hash": trace.template_hash, "nnsight": nnsight.__version__,
    }

    run_dir = Path(run_dir)
    trace.save(run_dir)
    tmp = run_dir / (SHARD + ".tmp")
    try:  # write then rename, so an interrupted capture never leaves a half-written shard
        save_file(tensors, tmp, metadata={"agentmri": json.dumps(meta)})
        os.replace(tmp, run_dir / SHARD)
    finally:
        tmp.unlink(missing_ok=True)
    return run_dir / SHARD


def load_activations(run_dir: str | Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Return (tensors, metadata) from run_dir/activations.safetensors."""
    with safe_open(Path(run_dir) / SHARD, framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, json.loads(f.metadata()["agentmri"])
