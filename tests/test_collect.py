import json

import pytest
import torch

from agentmri import Trace
from agentmri.tasks import SCHEMAS, TASK_SETS, TOOLS, check_task_ids, label_run
from agentmri.collect import collect, summary
from conftest import tiny_gemma

TASK = {"task_id": "convert-12-km-miles", "family": "convert", "question": "Convert 12 km to miles.",
        "tool": "convert_units", "arguments": {"value": 12, "from_unit": "km", "to_unit": "miles"}}


def run_with(*calls, malformed=0):
    msgs = [{"role": "tool", "content": "error: malformed tool_code block: x"}] * malformed
    return Trace(messages=msgs, calls=[{"step": 0, "name": n, "arguments": a, "result": ""} for n, a in calls])


@pytest.mark.parametrize("trace, label", [
    (run_with(("convert_units", {"value": 12.0, "from_unit": " KM", "to_unit": "miles"})), "correct"),
    (run_with(("get_weather", {"city": "Chennai"}), ("convert_units", TASK["arguments"])), "wrong_tool"),
    (run_with(("convert_units", {"value": 12, "from_unit": "kilometers", "to_unit": "miles"})), "wrong_argument"),
    (run_with(("convert_units", {"value": "12", "from_unit": "km", "to_unit": "miles"})), "wrong_argument"),
    (run_with(("convert_units", {"value": 12, "from_unit": "km"})), "wrong_argument"),
    (run_with(malformed=1), "no_call"),
])
def test_labels(trace, label):
    out = label_run(trace, TASK)
    assert out["label"] == label and out["expected"]["name"] == "convert_units"


def test_accent_only_flags_mismatches_that_vanish_without_accents():
    task = next(t for t in TASK_SETS["basic2"] if t["task_id"] == "weather-accent-sao_paulo")
    for city, label, accent_only in [("Sao Paulo", "wrong_argument", True), ("são paulo ", "correct", False),
                                     ("Sao Paolo", "wrong_argument", False)]:
        out = label_run(run_with(("get_weather", {"city": city})), task)
        assert (out["label"], out["accent_only"]) == (label, accent_only)
    lodz = next(t for t in TASK_SETS["basic2"] if t["task_id"] == "weather-accent-lodz")
    assert label_run(run_with(("get_weather", {"city": "Lodz"})), lodz)["accent_only"]
    assert label_run(run_with(malformed=1), task)["accent_only"] is False


def test_task_set_has_unique_ids_and_covers_families():
    tasks = TASK_SETS["basic"]
    assert len(tasks) >= 100 and len({t["task_id"] for t in tasks}) == len(tasks)
    assert {t["family"] for t in tasks[:3]} == {"weather", "convert", "capital"}


def test_basic2_is_balanced_runnable_and_labels_within_each_family():
    tasks = TASK_SETS["basic2"]
    assert len(tasks) == 100 and len({t["task_id"] for t in tasks}) == 100
    assert not {t["task_id"] for t in tasks} & {t["task_id"] for t in TASK_SETS["basic"]}  # can share an out dir
    assert {t["family"] for t in tasks[:3]} == {"weather", "convert", "capital"}
    for t in tasks:  # every expected call runs, and copying it exactly is "correct"
        TOOLS[t["tool"]](**t["arguments"])
        assert label_run(run_with((t["tool"], t["arguments"])), t)["label"] == "correct"
    by = {t["task_id"]: t for t in tasks}
    plausible_mistakes = [  # correct and wrong_argument can both occur inside each family
        ("weather-accent-sao_paulo", {"city": "Sao Paulo"}),
        ("convert-alias-12_pounds_kg", {"value": 12, "from_unit": "lbs", "to_unit": "kilograms"}),
        ("convert-reorder-30_km_miles", {"value": 30, "from_unit": "miles", "to_unit": "km"}),
        ("convert-number-1500_feet_meters", {"value": "1,500", "from_unit": "feet", "to_unit": "meters"}),
        ("capital-indirect-sweden", {"country": "Malmö"}),
    ]
    for task_id, args in plausible_mistakes:
        assert label_run(run_with((by[task_id]["tool"], args)), by[task_id])["label"] == "wrong_argument"


def test_convert_units_schema_names_the_canonical_units():
    desc = next(s for s in SCHEMAS if s["function"]["name"] == "convert_units")["function"]["description"]
    units = {u for t in TASK_SETS["basic"] + TASK_SETS["basic2"] if t["tool"] == "convert_units"
             for u in (t["arguments"]["from_unit"], t["arguments"]["to_unit"])}
    assert all(u in desc for u in units)


def test_resume_skips_finished_runs(tok, tmp_path):
    model, tasks = tiny_gemma(), TASK_SETS["basic"][:2]
    assert collect(model, tok, tasks, tmp_path, max_new_tokens=4) == 2
    assert sorted(p.name for p in (tmp_path / "weather-chennai-0").iterdir()) == [
        "activations.safetensors", "label.json", "meta.json", "trace.jsonl"]
    assert collect(model, tok, tasks, tmp_path, max_new_tokens=4) == 0  # all done: nothing re-run
    (tmp_path / "weather-chennai-0" / "label.json").unlink()  # as if killed before the run finished
    assert collect(model, tok, tasks, tmp_path, max_new_tokens=4) == 1
    assert summary(tmp_path)["runs"] == 2


def test_any_capture_error_is_logged_and_skipped_on_rerun(tok, tmp_path, monkeypatch):
    import agentmri.collect as collect_module

    def misaligned(*a, **k):
        raise ValueError("step 0's prompt is not a prefix of the final rendered run")

    monkeypatch.setattr(collect_module, "capture", misaligned)
    model, tasks = tiny_gemma(), TASK_SETS["basic"][:2]
    assert collect(model, tok, tasks, tmp_path, max_new_tokens=1) == 2  # the batch finishes
    label = json.loads((tmp_path / "weather-chennai-0" / "label.json").read_text())
    assert label["capture_error"] == "ValueError: step 0's prompt is not a prefix of the final rendered run"
    assert len((tmp_path / "index.jsonl").read_text().splitlines()) == 2
    assert collect(model, tok, tasks, tmp_path, max_new_tokens=1) == 0  # rerun skips, doesn't crash


def test_capture_failure_is_logged_and_batch_continues(tok, tmp_path):
    model = tiny_gemma()
    model.model.layers[2].register_forward_hook(lambda m, a, out: out.fill_(float("inf")))
    assert collect(model, tok, TASK_SETS["basic"][:2], tmp_path, max_new_tokens=1) == 2
    index = [json.loads(line) for line in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert len(index) == 2 and all("layer 2" in r["capture_error"] for r in index)
    assert not list(tmp_path.glob("*/activations.safetensors"))
    assert summary(tmp_path)["capture_failures"] == 2


def test_resume_refuses_a_different_dtype_or_model(tok, tmp_path):
    tasks = TASK_SETS["basic"][:1]
    collect(tiny_gemma(), tok, tasks, tmp_path, max_new_tokens=1, do_capture=False)
    assert json.loads((tmp_path / "collect.json").read_text())["dtype"] == "float32"
    with pytest.raises(ValueError, match="use a new out dir"):
        collect(tiny_gemma(torch.bfloat16), tok, tasks, tmp_path, max_new_tokens=1)
    other = tiny_gemma()
    other.config._name_or_path = "someone/else"
    with pytest.raises(ValueError, match="use a new out dir"):
        collect(other, tok, tasks, tmp_path, max_new_tokens=1)
    # a dir collected with another chat template (or before the hash was recorded) is refused too
    setup = json.loads((tmp_path / "collect.json").read_text())
    (tmp_path / "collect.json").write_text(json.dumps({k: v for k, v in setup.items() if k != "template_hash"}))
    with pytest.raises(ValueError, match="chat template"):
        collect(tiny_gemma(), tok, tasks, tmp_path, max_new_tokens=1)


@pytest.mark.parametrize("bad", ["../escape", "a/b", "/abs", "Upper", "", ".hidden", "-dash", "sp ace"])
def test_unsafe_task_ids_are_refused_before_any_write(bad, tmp_path):
    with pytest.raises(ValueError, match="must match"):
        check_task_ids([{"task_id": bad}])
    with pytest.raises(ValueError, match="must match"):
        collect(None, None, [{**TASK, "task_id": bad}], tmp_path / "out")
    assert not (tmp_path / "out").exists()
