"""Batch agent runs with capture and labels, resumable. Plain script for Kaggle/Colab.

    python scripts/collect.py unsloth/gemma-3-1b-it --tasks basic --n 100 --out runs/1b
Writes out/{task_id}-{i}/ (trace.jsonl, meta.json, activations.safetensors, label.json) and appends
one line per finished run to out/index.jsonl. Re-running skips finished runs, so an interrupted
session loses at most the run in progress. One out dir holds one model and dtype (out/collect.json).
"""

import argparse
import json

from transformers import AutoTokenizer

from agentmri.collect import collect, summary
from agentmri.models import load_model
from agentmri.tasks import TASK_SETS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tasks", default="basic", choices=list(TASK_SETS))
    ap.add_argument("--n", type=int, default=20, help="number of distinct tasks")
    ap.add_argument("--repeats", type=int, default=1, help="runs per task; repeats after the first sample")
    ap.add_argument("--out", required=True)
    ap.add_argument("--capture", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--layers-full", type=int, nargs="*", help="default: 60/80/100%% of depth")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"],
                    help="default: float16 on CUDA (T4 has no bf16), the model's own elsewhere; "
                         "use float32 if capture reports fp16 overflow")
    ap.add_argument("--device", default=None, help="default: cuda > mps > cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, args.device, args.dtype)
    print(f"{args.model} on {model.device} ({model.dtype}) -> {args.out}")
    collect(model, tok, TASK_SETS[args.tasks][: args.n], args.out, repeats=args.repeats, do_capture=args.capture,
            layers_full=args.layers_full, max_new_tokens=args.max_new_tokens)
    print(json.dumps(summary(args.out)))


if __name__ == "__main__":
    main()
