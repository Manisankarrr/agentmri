"""How often does a model follow the GEMMA3_TOOLS tool_code format? Plain script for Kaggle/Colab.

    uv run python scripts/format_rate.py unsloth/gemma-3-1b-it --tasks basic2 --n 100
    uv run python scripts/format_rate.py unsloth/gemma-3-1b-it --tasks basic --family capital
On CUDA the model loads in float16 (a T4 has no bf16); elsewhere in its own dtype. On a Mac, 1B is
much faster with --device cpu --dtype float32 than on MPS.
"""

import argparse
import re
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from agentmri import GEMMA3_TOOLS, hf_generator, run_agent
from agentmri.models import load_model
from agentmri.tasks import SCHEMAS, TASK_SETS, TOOLS, label_run, messages_for

PRINT_CALL = re.compile(r"```tool_code\s*\n\s*print\(")


def rate(gen, tasks, verbose=True) -> list[dict]:
    """Run each task once; one record per run (label, calls, off-list names, malformed blocks)."""
    out = []
    for task in tasks:
        t = run_agent(gen, TOOLS, messages_for(task), SCHEMAS, max_steps=3)
        bad = [m["content"] for m in t.messages if m["role"] == "tool" and "malformed tool_code" in m["content"]]
        raws = [m["raw"] for m in t.messages if "raw" in m]
        out.append({"task": task, "label": label_run(t, task)["label"], "calls": t.calls, "malformed": bad,
                    "offlist": [c["name"] for c in t.calls if c["name"] not in TOOLS],  # copied example or invented
                    "print": any(PRINT_CALL.search(r) for r in raws)})
        if verbose:
            print(f"- {task['question']!r}: calls={[(c['name'], c['arguments']) for c in t.calls]} "
                  f"malformed={len(bad)} first reply={raws[0][:80]!r}")
    return out


def _off_first(r):
    return bool(r["calls"]) and r["calls"][0]["name"] not in TOOLS


def report(recs: list[dict]) -> None:
    n = len(recs)
    pct = lambda k: f"{100 * k / n:.0f}%"  # noqa: E731
    errors = Counter(e.split(": ", 2)[-1] for r in recs for e in r["malformed"])
    print(f"\nwell-formed tool call (>=1): {pct(sum(bool(r['calls']) for r in recs))}")
    print(f"  ...naming a real tool:     {pct(sum(any(c['name'] in TOOLS for c in r['calls']) for r in recs))}")
    print(f"first call off-list:         {pct(sum(map(_off_first, recs)))}"
          f"  (all off-list names: {dict(Counter(x for r in recs for x in r['offlist']))})")
    print(f"malformed block (>=1):       {pct(sum(bool(r['malformed']) for r in recs))}"
          + (f"  most common: {errors.most_common(1)[0][0]!r}" if errors else ""))
    print(f"answered without a tool:     {pct(sum(not r['calls'] and not r['malformed'] for r in recs))}")
    print(f"used print(...) around call: {sum(r['print'] for r in recs)} runs")
    print("labels (first call vs expected):", ", ".join(
        f"{k} {pct(v)}" for k, v in Counter(r["label"] for r in recs).most_common()))
    for key in ("family", "kind"):
        groups = defaultdict(list)
        for r in recs:
            groups[str(r["task"].get(key))].append(r)
        if len(groups) < 2:
            continue
        print(f"by {key:<8}    n  correct  wrong_arg  wrong_tool  no_call  off-list first")
        for g, rs in sorted(groups.items()):
            c = Counter(r["label"] for r in rs)
            print(f"  {g:<10} {len(rs):>3}  {c['correct']:>7}  {c['wrong_argument']:>9}  {c['wrong_tool']:>10}"
                  f"  {c['no_call']:>7}  {sum(map(_off_first, rs)):>14}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tasks", default="basic", choices=list(TASK_SETS))
    ap.add_argument("--family", default=None, choices=["weather", "convert", "capital"],
                    help="only this family (applied before --n)")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"],
                    help="default: float16 on CUDA (T4 has no bf16), the model's own elsewhere; "
                         "use float32 if capture reports fp16 overflow")
    ap.add_argument("--device", default=None, help="default: cuda > mps > cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, args.device, args.dtype)
    gen = hf_generator(model, tok, chat_template=GEMMA3_TOOLS, max_new_tokens=args.max_new_tokens)
    tasks = [t for t in TASK_SETS[args.tasks] if args.family in (None, t["family"])][: args.n]
    print(f"{args.model} on {model.device} ({model.dtype}), {len(tasks)} tasks")
    report(rate(gen, tasks))


if __name__ == "__main__":
    main()
