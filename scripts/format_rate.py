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

CITIES = ["Chennai", "Oslo", "Lima", "Nairobi", "Hanoi", "Denver", "Porto"]
CONVERSIONS = [(12, "km", "miles"), (70, "kg", "pounds"), (30, "celsius", "fahrenheit"), (5, "feet", "meters")]
COUNTRIES = ["Peru", "Kenya", "Norway", "Vietnam", "Chile", "Ghana"]
WEATHER = {"Chennai": "31 C, sunny", "Oslo": "-2 C, snow", "Lima": "19 C, cloudy", "Nairobi": "24 C, rain",
           "Hanoi": "28 C, humid", "Denver": "8 C, windy", "Porto": "16 C, clear"}
CAPITALS = {"Peru": "Lima", "Kenya": "Nairobi", "Norway": "Oslo", "Vietnam": "Hanoi", "Chile": "Santiago",
            "Ghana": "Accra"}
FACTORS = {("km", "miles"): lambda v: v * 0.621371, ("kg", "pounds"): lambda v: v * 2.20462,
           ("celsius", "fahrenheit"): lambda v: v * 9 / 5 + 32, ("feet", "meters"): lambda v: v * 0.3048}

TOOLS = {  # a bad argument raises; run_agent turns that into an error result the model sees
    "get_weather": lambda city: WEATHER[city],
    "convert_units": lambda value, from_unit, to_unit: f"{FACTORS[(from_unit, to_unit)](value):.2f} {to_unit}",
    "lookup_capital": lambda country: CAPITALS[country],
}


def schema(name, description, **params):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: {"type": t} for k, t in params.items()}, "required": list(params)}}}


SCHEMAS = [
    schema("get_weather", "Current weather for a city", city="string"),
    schema("convert_units", "Convert a value between units", value="number", from_unit="string", to_unit="string"),
    schema("lookup_capital", "Capital city of a country", country="string"),
]


def tasks(n):
    """n synthetic questions that need a tool: live weather, exact conversions, a lookup."""
    pool = ([f"What is the weather in {c} right now?" for c in CITIES]
            + [f"Convert {v} {a} to {b}." for v, a, b in CONVERSIONS]
            + [f"Look up the capital of {c}." for c in COUNTRIES])
    return [pool[i % len(pool)] for i in range(n)]


PRINT_CALL = re.compile(r"```tool_code\s*\n\s*print\(")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if args.device == "cuda" else "auto").to(args.device).eval()
    gen = hf_generator(model, tok, max_new_tokens=args.max_new_tokens)
    print(f"{args.model} on {args.device} ({model.dtype}), {args.n} tasks")

    called = malformed = no_tool = used_print = 0
    errors = Counter()
    system = {"role": "system", "content": "Answer using the tools when they help."}
    for q in tasks(args.n):
        t = run_agent(gen, TOOLS, [system, {"role": "user", "content": q}], SCHEMAS, max_steps=3)
        bad = [m["content"] for m in t.messages if m["role"] == "tool" and "malformed tool_code" in m["content"]]
        raws = [m["raw"] for m in t.messages if "raw" in m]
        called += bool(t.calls)
        malformed += bool(bad)
        no_tool += not t.calls and not bad
        used_print += any(PRINT_CALL.search(r) for r in raws)
        errors.update(e.split(": ", 2)[-1] for e in bad)
        print(f"- {q!r}: calls={[(c['name'], c['arguments']) for c in t.calls]} malformed={len(bad)} "
              f"first reply={raws[0][:80]!r}")

    pct = lambda k: f"{100 * k / args.n:.0f}%"  # noqa: E731
    print(f"\nwell-formed tool call (>=1): {pct(called)}")
    print(f"malformed block (>=1):       {pct(malformed)}"
          + (f"  most common: {errors.most_common(1)[0][0]!r}" if errors else ""))
    print(f"answered without a tool:     {pct(no_tool)}")
    print(f"used print(...) around call: {'yes' if used_print else 'no'} ({used_print} runs)")


if __name__ == "__main__":
    main()
