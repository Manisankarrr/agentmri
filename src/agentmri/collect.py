"""Batch agent runs with capture and labels, resumable (scripts/collect.py is the CLI)."""

import json
import os
from collections import Counter
from pathlib import Path

from agentmri.agent import hf_generator, run_agent, template_hash
from agentmri.capture import capture
from agentmri.templates import GEMMA3_TOOLS
from agentmri.tasks import SCHEMAS, TOOLS, check_task_ids, label_run, messages_for


def _guard_out_dir(out: Path, model) -> None:
    """Record model id, dtype and chat template on the first run; refuse to mix them in one out dir."""
    setup = {"model_id": getattr(model.config, "_name_or_path", None), "dtype": str(model.dtype).removeprefix("torch."),
             "template_hash": template_hash(GEMMA3_TOOLS)}  # collect always renders with GEMMA3_TOOLS
    path = out / "collect.json"
    if not path.exists():
        path.write_text(json.dumps(setup))
        return
    recorded = json.loads(path.read_text())
    if recorded != setup:
        raise ValueError(f"{out} was collected with {recorded}, not {setup}: "
                         "use a new out dir for a different model, dtype or chat template")


def collect(model, tokenizer, tasks, out, repeats=1, do_capture=True, layers_full=None, max_steps=3,
            max_new_tokens=128, temperature=0.7):
    """Run every task `repeats` times into out/{task_id}-{i}/. Repeat 0 is greedy; later repeats sample
    (seed = repeat index), since greedy repeats would be identical. Returns the number of runs done now
    (not skipped)."""
    check_task_ids(tasks)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _guard_out_dir(out, model)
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
            label = {"task_id": task["task_id"], "family": task["family"], "kind": task.get("kind"), "repeat": i,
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
