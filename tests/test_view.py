import json
from html import escape

from agentmri import Trace, branch, hf_generator, run_agent, view, view_diff
from agentmri.capture import load_activations
from agentmri.collect import collect
from agentmri.tasks import TASK_SETS
from conftest import SCHEMAS, START, TOOLS, FakeModel, block, tiny_gemma

PAYLOAD = '"><script>alert(1)</script><img src=x onerror=alert(1)>'


def test_view_of_a_collected_tiny_run(tok, tmp_path):
    collect(tiny_gemma(), tok, TASK_SETS["basic"][:1], tmp_path, max_new_tokens=4)
    run = next(p.parent for p in tmp_path.glob("*/label.json"))
    page = view(run).read_text()
    trace = Trace.load(run)
    print(f"\nview.html for one tiny run ({load_activations(run)[1]['n_tokens']} tokens): "
          f"{len(page.encode()) / 1024:.1f} KB")
    assert all(escape(m["content"]) in page for m in trace.messages)
    assert page.count('class="dec"') == len(trace.prompt_ids) > 0
    assert page.count('class="strip"') == len(load_activations(run)[1]["layers_full"])
    assert "<script" not in page and "http" not in page  # no JS, nothing fetched

    label = json.loads((run / "label.json").read_text())
    (run / "label.json").write_text(json.dumps({**label, "capture_error": "FloatingPointError: <b>overflow</b>"}))
    page = view(run, out=tmp_path / "err.html").read_text()
    assert "capture failed: FloatingPointError: &lt;b&gt;overflow&lt;/b&gt;" in page
    assert 'class="strip"' not in page


def test_view_diff_of_a_scripted_branch(tok, tmp_path):
    call = lambda city: block(f'get_weather(city="{city}")')  # noqa: E731
    trace = run_agent(hf_generator(FakeModel(tok, [call("Oslo"), call("Lima"), "Done."]), tok), TOOLS, START, SCHEMAS)
    new, _ = branch(trace, FakeModel(tok, [call("Oslo"), call("Quito"), "Done."]), tok, at_step=1,
                    live_tools={"get_weather": lambda city: f"LIVE {city}"})
    new.steer = {"layer": 2, "alpha": 1.5, "vector_norm": 3.0, "vector_hash": "abc"}  # as branch(steer=...) records
    page = view_diff(trace.save(tmp_path / "a"), new.save(tmp_path / "b")).read_text()
    assert "<th>first divergent step</th><td>1</td>" in page
    assert "<td>city</td><td>&quot;Lima&quot;</td><td>&quot;Quito&quot;</td>" in page
    assert "&quot;alpha&quot;: 1.5" in page and "LIVE Quito" in page
    assert page.count('class="dec"') == len(trace.prompt_ids) + len(new.prompt_ids)


def test_untrusted_text_is_escaped(tmp_path):
    msgs = START + [{"role": "assistant", "content": PAYLOAD, "raw": PAYLOAD + block("x()")},
                    {"role": "tool", "content": PAYLOAD}, {"role": PAYLOAD, "content": "odd role"}]
    trace = Trace(messages=msgs, calls=[{"step": 0, "name": PAYLOAD, "arguments": {PAYLOAD: PAYLOAD},
                                         "result": PAYLOAD}],
                  prompt_ids=[[2, 5]], n_start_messages=len(START), model_id=PAYLOAD, sampling={"x": PAYLOAD})
    run = trace.save(tmp_path / "run")
    (run / "label.json").write_text(json.dumps({"task_id": PAYLOAD, "family": PAYLOAD, "label": PAYLOAD,
                                                "expected": None, "actual": {"name": PAYLOAD}, "capture_error": None}))
    for page in (view(run).read_text(), view_diff(run, run, out=tmp_path / "d.html").read_text()):
        assert PAYLOAD not in page and "<script" not in page.lower() and "<img" not in page.lower()
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
