"""Batch agent runs with capture and labels, resumable. Plain script for Kaggle/Colab.

    python scripts/collect.py unsloth/gemma-3-1b-it --tasks basic --n 100 --out runs/1b
Writes out/{task_id}-{i}/ (trace.jsonl, meta.json, activations.safetensors, label.json) and appends
one line per finished run to out/index.jsonl. Re-running skips finished runs, so an interrupted
session loses at most the run in progress.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agentmri import capture, hf_generator, run_agent
from agentmri.tasks import SCHEMAS, TASK_SETS, TOOLS, label_run, messages_for


def collect(model, tokenizer, tasks, out, repeats=1, do_capture=True, layers_full=None, max_steps=3,
            max_new_tokens=128, temperature=0.7):
    """Run every task `repeats` times. Repeat 0 is greedy; later repeats sample (seed = repeat index),
    since greedy repeats would be identical. Returns the number of runs done now (not skipped)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for task in tasks:
        for i in range(repeats):
            run_dir = out / f"{task['task_id']}-{i}"
            if (run_dir / "label.json").exists():  # written last, so it marks a finished run
                continue
            sampling = {} if i == 0 else {"do_sample": True, "temperature": temperature}
            gen = hf_generator(model, tokenizer, max_new_tokens=max_new_tokens, seed=i, **sampling)
            trace = run_agent(gen, TOOLS, messages_for(task), SCHEMAS, max_steps=max_steps)
            trace.save(run_dir)
            error = None
            if do_capture:
                try:
                    capture(trace, model, tokenizer, run_dir, layers_full=layers_full)
                except Exception as e:  # fp16 overflow, misalignment, OOM: log it and keep the batch going
                    error = f"{type(e).__name__}: {e}"
            label = {"task_id": task["task_id"], "family": task["family"], "repeat": i,
                     **label_run(trace, task), "capture_error": error}
            tmp = run_dir / "label.json.tmp"
            tmp.write_text(json.dumps(label))
            os.replace(tmp, run_dir / "label.json")
            with open(out / "index.jsonl", "a") as f:
                f.write(json.dumps({"run": run_dir.name, **label}) + "\n")
            done += 1
            print(f"{run_dir.name}: {label['label']}" + (f"  CAPTURE FAILED: {error}" if error else ""), flush=True)
    return done


def summary(out):
    labels = [json.loads(p.read_text()) for p in Path(out).glob("*/label.json")]
    mb = sum(p.stat().st_size for p in Path(out).glob("*/activations.safetensors")) / 1e6
    failed = [x for x in labels if x["capture_error"]]
    return {"runs": len(labels), "labels": dict(Counter(x["label"] for x in labels)),
            "capture_failures": len(failed), "shard_mb": round(mb, 1)}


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
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(  # float16 on CUDA: a T4 has no bf16
        args.model, dtype=getattr(torch, args.dtype) if args.dtype else torch.float16 if args.device == "cuda" else "auto").to(args.device).eval()
    print(f"{args.model} on {args.device} ({model.dtype}) -> {args.out}")
    collect(model, tok, TASK_SETS[args.tasks][: args.n], args.out, repeats=args.repeats, do_capture=args.capture,
            layers_full=args.layers_full, max_new_tokens=args.max_new_tokens)
    print(json.dumps(summary(args.out)))


if __name__ == "__main__":
    main()
