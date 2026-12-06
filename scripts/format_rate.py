"""How often does a model follow the GEMMA3_TOOLS tool_code format? Plain script for Kaggle/Colab.

    uv run python scripts/format_rate.py unsloth/gemma-3-1b-it --n 20
On CUDA the model loads in float16 (a T4 has no bf16); elsewhere in its own dtype.
"""

import argparse
import re
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agentmri import hf_generator, run_agent
from agentmri.tasks import SCHEMAS, TASK_SETS, TOOLS, label_run, messages_for

PRINT_CALL = re.compile(r"```tool_code\s*\n\s*print\(")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tasks", default="basic", choices=list(TASK_SETS))
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"],
                    help="default: float16 on CUDA (T4 has no bf16), the model's own elsewhere; "
                         "use float32 if capture reports fp16 overflow")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype) if args.dtype else torch.float16 if args.device == "cuda" else "auto").to(args.device).eval()
    gen = hf_generator(model, tok, max_new_tokens=args.max_new_tokens)
    tasks = TASK_SETS[args.tasks][: args.n]
    print(f"{args.model} on {args.device} ({model.dtype}), {len(tasks)} tasks")

    called = real = malformed = no_tool = used_print = 0
    errors, labels = Counter(), Counter()
    for task in tasks:
        q = task["question"]
        t = run_agent(gen, TOOLS, messages_for(task), SCHEMAS, max_steps=3)
        bad = [m["content"] for m in t.messages if m["role"] == "tool" and "malformed tool_code" in m["content"]]
        raws = [m["raw"] for m in t.messages if "raw" in m]
        called += bool(t.calls)
        real += any(c["name"] in TOOLS for c in t.calls)  # a copied example parses but names no real tool
        labels[label_run(t, task)["label"]] += 1
        malformed += bool(bad)
        no_tool += not t.calls and not bad
        used_print += any(PRINT_CALL.search(r) for r in raws)
        errors.update(e.split(": ", 2)[-1] for e in bad)
        print(f"- {q!r}: calls={[(c['name'], c['arguments']) for c in t.calls]} malformed={len(bad)} "
              f"first reply={raws[0][:80]!r}")

    pct = lambda k: f"{100 * k / len(tasks):.0f}%"  # noqa: E731
    print(f"\nwell-formed tool call (>=1): {pct(called)}")
    print(f"  ...naming a real tool:     {pct(real)}  (the rest copied the example or invented a name)")
    print(f"malformed block (>=1):       {pct(malformed)}"
          + (f"  most common: {errors.most_common(1)[0][0]!r}" if errors else ""))
    print(f"answered without a tool:     {pct(no_tool)}")
    print(f"used print(...) around call: {'yes' if used_print else 'no'} ({used_print} runs)")
    print("labels (first call vs expected):", ", ".join(f"{k} {pct(v)}" for k, v in labels.most_common()))


if __name__ == "__main__":
    main()
