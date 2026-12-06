import os

import pytest
import torch

from agentmri import Trace, branch, capture, compare, hf_generator, load_activations, run_agent, steering_vector
from conftest import SCHEMAS, START, TOOLS, FakeModel, block, tiny_gemma


def call(city):
    return block(f'get_weather(city="{city}")')


def tiny_run(model, tok, n=6):
    return run_agent(hf_generator(model, tok, max_new_tokens=n), TOOLS, START, SCHEMAS)


def test_unsteered_branch_reproduces_a_real_greedy_run(tok):
    model = tiny_gemma()
    trace = tiny_run(model, tok)
    new, diff = branch(trace, model, tok, at_step=0)
    assert new.messages == trace.messages and new.generated_ids == trace.generated_ids
    assert new.prompt_ids == trace.prompt_ids and new.branched_at == 0 and new.steer is None
    assert diff.first_divergent_step is None and diff.calls_changed == [] and diff.replay_diverged_at is None


def test_unsteered_branch_mid_run_replays_recorded_tools(tok):
    replies = [call("Oslo"), call("Lima"), "Done."]
    trace = run_agent(hf_generator(FakeModel(tok, replies), tok), TOOLS, START, SCHEMAS)
    live = {"get_weather": lambda city: "LIVE"}  # must not be used while calls match
    new, diff = branch(trace, FakeModel(tok, replies), tok, at_step=1, live_tools=live)
    assert new.messages == trace.messages and new.calls == trace.calls and new.prompt_ids == trace.prompt_ids
    assert diff.first_divergent_step is None and diff.replay_diverged_at is None


def test_diff_reports_first_divergent_step_and_argument_change(tok):
    trace = run_agent(hf_generator(FakeModel(tok, [call("Oslo"), call("Lima"), "Done."]), tok), TOOLS, START, SCHEMAS)
    other = FakeModel(tok, [call("Oslo"), call("Quito"), "Done."])
    new, diff = branch(trace, other, tok, at_step=1, live_tools={"get_weather": lambda city: f"LIVE {city}"})
    assert diff.first_divergent_step == 1 and diff.replay_diverged_at == 1
    assert diff.calls_changed == [{"step": 1, "name": ("get_weather", "get_weather"),
                                   "arguments": {"city": ("Lima", "Quito")}}]
    assert diff.calls_added == diff.calls_removed == [] and diff.stop_reason == ("final_answer", "final_answer")
    assert new.calls[1]["result"] == "LIVE Quito" and new.calls[0] == trace.calls[0]
    assert compare(trace, trace).first_divergent_step is None


def test_compare_aligns_calls_within_steps():
    f, g, h = ({"step": s, "name": n, "arguments": a} for s, n, a in
               [(0, "f", {"x": 1}), (1, "g", {}), (0, "h", {})])
    diff = compare(Trace(messages=[], calls=[f, g]), Trace(messages=[], calls=[f, h, g]))
    assert diff.calls_added == [h] and diff.calls_changed == [] and diff.calls_removed == []
    diff = compare(Trace(messages=[], calls=[f, h, g]), Trace(messages=[], calls=[f]))
    assert diff.calls_removed == [h, g] and diff.calls_added == []


def test_history_with_an_assistant_turn_branches_at_step_0(tok):
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."},
               {"role": "user", "content": "weather in Oslo?"}]
    # FakeModel indexes replies by model turns in the prompt; replies[0] is the history turn
    replies = ["Hello.", call("Oslo"), "Done."]
    trace = run_agent(hf_generator(FakeModel(tok, replies), tok), TOOLS, history, SCHEMAS)
    assert trace.n_start_messages == 3 and len(trace.prompt_ids) == 2
    new, diff = branch(trace, FakeModel(tok, replies), tok, at_step=0)
    assert new.messages == trace.messages and diff.first_divergent_step is None
    assert new.n_start_messages == 3


def test_branch_refuses_a_different_dtype(tok):
    trace = tiny_run(tiny_gemma(), tok)
    with pytest.raises(ValueError, match="same dtype the run was recorded with"):
        branch(trace, tiny_gemma(torch.bfloat16), tok, at_step=0)


def test_steering_leaves_positions_before_the_decision_token_untouched(tok):
    model = tiny_gemma()
    trace = tiny_run(model, tok)
    decision = len(trace.prompt_ids[0]) - 1
    prompt_pass = []  # the last layer's output on the first (full-prompt) forward of each branch

    def keep(module, args, out):
        if out.shape[1] > 1:
            prompt_pass.append(out.detach().clone())

    handle = model.model.layers[-1].register_forward_hook(keep)
    try:
        branch(trace, model, tok, at_step=0)
        branch(trace, model, tok, at_step=0, steer=(1, torch.randn(64), 50.0))
    finally:
        handle.remove()
    plain, steered = prompt_pass
    assert torch.equal(plain[:, :decision], steered[:, :decision])
    assert not torch.equal(plain[:, decision], steered[:, decision])


def test_hook_is_removed_when_generation_raises(tok, monkeypatch):
    model = tiny_gemma()
    trace = tiny_run(model, tok)

    def oom(*a, **k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(model, "generate", oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        branch(trace, model, tok, at_step=0, steer=(1, torch.randn(64), 1.0))
    assert all(not layer._forward_hooks for layer in model.model.layers)


def test_steering_changes_tokens_and_leaves_model_clean(tok):
    model = tiny_gemma()
    trace = tiny_run(model, tok)
    x = torch.tensor([trace.prompt_ids[0]])
    with torch.no_grad():
        before = model(x).logits
    torch.manual_seed(1)
    vector = torch.randn(64)
    new, diff = branch(trace, model, tok, at_step=0, steer=(2, vector, 50.0))
    assert new.generated_ids != trace.generated_ids and diff.first_divergent_step == 0
    assert new.steer["layer"] == 2 and new.steer["alpha"] == 50.0 and len(new.steer["vector_hash"]) == 16
    assert abs(new.steer["vector_norm"] - vector.norm().item()) < 1e-4
    assert all(not layer._forward_hooks for layer in model.model.layers)
    with torch.no_grad():
        assert torch.equal(model(x).logits, before)


def test_steering_vector_is_mean_difference_in_model_dtype(tok, tmp_path):
    model = tiny_gemma(torch.bfloat16)
    dirs = []
    for i, n in enumerate([3, 5, 7]):
        dirs.append(tmp_path / str(i))
        capture(tiny_run(model, tok, n), model, tok, dirs[-1])
    v = steering_vector(dirs[:2], dirs[2:], layer=1)
    acts = [load_activations(d)[0]["decision"][:, 1].float() for d in dirs]
    expected = (torch.cat(acts[:2]).mean(0) - acts[2].mean(0)).to(torch.bfloat16)
    assert v.shape == (64,) and v.dtype == torch.bfloat16 and torch.equal(v, expected)
    with pytest.raises(ValueError):
        steering_vector(dirs, [], layer=1)


@pytest.mark.skipif(os.environ.get("AGENTMRI_SLOW") != "1", reason="set AGENTMRI_SLOW=1")
def test_slow_collect_steer_branch_270m(tmp_path):
    import transformers

    from agentmri import Trace
    from agentmri.tasks import TASK_SETS
    from agentmri.collect import collect, summary

    name = "unsloth/gemma-3-270m-it"
    tok = transformers.AutoTokenizer.from_pretrained(name)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = transformers.AutoModelForCausalLM.from_pretrained(name, dtype="auto").to(device).eval()
    collect(model, tok, TASK_SETS["basic"][:4], tmp_path, max_new_tokens=64)
    print("\n", summary(tmp_path))
    dirs = sorted(p for p in tmp_path.iterdir() if (p / "activations.safetensors").exists())
    layer = load_activations(dirs[0])[1]["layers_full"][0]
    v = steering_vector(dirs[:2], dirs[2:], layer)
    trace = Trace.load(dirs[0])
    same, d0 = branch(trace, model, tok, at_step=0)
    print("steer=None reproduces:", same.messages == trace.messages, d0)
    assert same.messages == trace.messages
    steered, d1 = branch(trace, model, tok, at_step=0, steer=(layer, v, 8.0))
    print(f"steered (layer {layer}, alpha 8, |v|={v.float().norm():.1f}):", d1)
    first = next(i for i, m in enumerate(trace.messages) if m["role"] == "assistant")
    print("original:", repr(trace.messages[first]["raw"]), "\nsteered: ", repr(steered.messages[first]["raw"]))


def test_old_trace_without_max_steps_needs_it_explicitly(tok):
    model = tiny_gemma()
    trace = tiny_run(model, tok)
    trace.max_steps = None  # as in traces recorded before max_steps was stored
    with pytest.raises(ValueError, match="pass branch\\(..., max_steps=N\\)"):
        branch(trace, model, tok, at_step=0)
    new, diff = branch(trace, model, tok, at_step=0, max_steps=8)
    assert new.messages == trace.messages and diff.first_divergent_step is None
