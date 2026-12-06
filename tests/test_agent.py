import os

import pytest

from agentmri import RecordedTools, Trace, check_alignment, hf_generator, parse_tool_calls, run_agent


def block(src):
    return f"```tool_code\n{src}\n```"


# --- parser ---

def fn(name, **args):
    return {"type": "function", "function": {"name": name, "arguments": args}}


def test_parse_one_and_two_calls_with_literal_values():
    text = "Let me check.\n" + block('get_weather(city="Chennai", days=2)') + "\n" + block(
        'search(q="a", tags=["x", 1], opts={"k": None, "n": 1.5}, exact=True)')
    calls, errors = parse_tool_calls(text)
    assert errors == []
    assert calls == [fn("get_weather", city="Chennai", days=2),
                     fn("search", q="a", tags=["x", 1], opts={"k": None, "n": 1.5}, exact=True)]


@pytest.mark.parametrize("src, why", [
    ('get_weather("Chennai")', "keyword arguments only"),
    ("get_weather(**opts)", "keyword arguments only"),
    ("get_weather(city=CITY)", "not a literal"),
    ('get_weather(city=__import__("os").system("x"))', "not a literal"),
    ("get_weather(at=(1, 2))", "not JSON"),
    ("get_weather(temp=1e999)", "not JSON"),  # inf would make trace files invalid JSON
    ('get_weather(city="Chennai"', "syntax error"),
    ("os.system('x')", "exactly one call"),
    ("x = 1", "syntax error"),
])
def test_parse_reports_malformed_blocks(src, why):
    calls, errors = parse_tool_calls(block(src))
    assert calls == [] and len(errors) == 1 and why in errors[0]


@pytest.mark.parametrize("src", ['print(get_weather(city="Chennai"))', 'get_weather(city="Chennai")'])
def test_parse_print_wrapped_and_plain_calls(src):
    assert parse_tool_calls(block(src)) == ([fn("get_weather", city="Chennai")], [])


@pytest.mark.parametrize("src, why", [
    ('print(get_weather("Chennai"))', "keyword arguments only"),  # still keyword-only inside print
    ('print(get_weather(city=x))', "not a literal"),
    ('print(a(), b())', "keyword arguments only"),  # not unwrapped: seen as a call to print itself
    ('print("hi")', "keyword arguments only"),
])
def test_print_unwrap_stays_strict(src, why):
    calls, errors = parse_tool_calls(block(src))
    assert calls == [] and why in errors[0]


def test_parse_text_without_blocks():
    assert parse_tool_calls("It is 31 C in Chennai. ```python\nprint(1)\n```") == ([], [])


def test_unclosed_block_still_parses():
    assert parse_tool_calls('```tool_code\nget_weather(city="Chennai")')[0] == [fn("get_weather", city="Chennai")]


# --- loop ---

def scripted(*replies):
    replies = list(replies)
    seen = []

    def generate(messages, tool_schemas):
        seen.append([dict(m) for m in messages])
        return replies.pop(0)

    generate.seen = seen
    return generate


TOOLS = {"get_weather": lambda city: f"31 C sunny in {city}"}
START = [{"role": "user", "content": "weather in Chennai?"}]


def test_call_result_final_answer():
    gen = scripted("Checking.\n" + block('get_weather(city="Chennai")'), "It is 31 C.")
    t = run_agent(gen, TOOLS, START, None)
    assert t.stop_reason == "final_answer"
    assert t.messages == [
        START[0],
        {"role": "assistant", "content": "Checking.", "raw": "Checking.\n" + block('get_weather(city="Chennai")'),
         "tool_calls": [fn("get_weather", city="Chennai")]},
        {"role": "tool", "content": "31 C sunny in Chennai"},
        {"role": "assistant", "content": "It is 31 C.", "raw": "It is 31 C."},
    ]
    assert t.calls == [{"step": 0, "name": "get_weather", "arguments": {"city": "Chennai"},
                        "result": "31 C sunny in Chennai"}]
    assert gen.seen[1][-1]["role"] == "tool"  # the model saw the result
    assert START == [{"role": "user", "content": "weather in Chennai?"}]  # caller's list untouched


def test_max_steps():
    call = block('get_weather(city="Chennai")')
    t = run_agent(scripted(call, call, call), TOOLS, START, None, max_steps=2)
    assert t.stop_reason == "max_steps" and len(t.calls) == 2 and t.messages[-1]["role"] == "tool"


def boom(city):
    raise RuntimeError("API down")


def test_unknown_tool_tool_error_and_malformed_call_carry_on():
    gen = scripted(block('get_wether(city="X")') + block('boom(city="X")') + block("boom(X)"), "Sorry.")
    t = run_agent(gen, {**TOOLS, "boom": boom}, START, None)
    results = [m["content"] for m in t.messages if m["role"] == "tool"]
    assert "unknown tool 'get_wether'" in results[0]
    assert results[1] == "error: boom raised RuntimeError: API down"
    assert "malformed tool_code block" in results[2]
    assert block("boom(X)") in t.messages[1]["content"]  # malformed call stays visible to the model
    assert t.stop_reason == "final_answer"


# --- trace storage ---

def test_save_load_round_trip(tmp_path):
    gen = scripted("Hi ünïcode " + block('get_weather(city="Chennai")'), "Done.")
    gen.meta = {"model_id": "m", "template_hash": "abc", "sampling": {"do_sample": False}, "seed": 3}
    gen.prompt_ids = [[9, 9]]  # left over from an earlier run: must not leak into this trace
    t = run_agent(gen, TOOLS, START, [{"type": "function", "function": {"name": "get_weather"}}])
    t.save(tmp_path / "run")
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["meta.json", "trace.jsonl"]
    assert Trace.load(tmp_path / "run") == t and t.prompt_ids == [] and t.seed == 3


# --- replay ---

def test_replay_reproduces_and_detects_divergence():
    call = lambda c: block(f'get_weather(city="{c}")')  # noqa: E731
    live = {"get_weather": lambda city: f"LIVE {city}"}
    rec = run_agent(scripted(call("A"), call("B"), "done"), live, START, None)
    rec_tools = RecordedTools(rec)
    replay = run_agent(scripted(call("A"), call("B"), "done"), rec_tools, START, None)
    assert replay.messages == rec.messages and rec_tools.diverged_at is None

    rt = RecordedTools(rec, live_tools={"get_weather": lambda city: f"NEW {city}"})
    branch = run_agent(scripted(call("A"), call("C"), call("B"), "done"), rt, START, None)
    assert rt.diverged_at == 1
    assert [c["result"] for c in branch.calls] == ["LIVE A", "NEW C", "NEW B"]  # B no longer replayed
    assert "no live tools" in RecordedTools(rec)(1, "get_weather", {"city": "C"})


# --- alignment with the real Gemma tokenizer ---

@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it")
    except OSError as e:
        pytest.skip(f"Gemma 3 tokenizer unavailable: {e}")


class FakeModel:
    """Stands in for an HF model: .generate appends replies[k] at step k (counted from the prompt's
    model turns), so a branch that resumes mid-run gets the same reply for the same step."""

    def __init__(self, tok, replies):
        import torch
        self.torch, self.tok, self.replies = torch, tok, list(replies)
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.config = type("C", (), {"_name_or_path": "fake/gemma"})()

    def generate(self, x, attention_mask, **kw):
        step = self.tok.decode(x[0]).count("<start_of_turn>model") - 1
        reply = self.tok.encode(self.replies[step] + "<end_of_turn>", add_special_tokens=False)
        return self.torch.cat([x, self.torch.tensor([reply])], dim=1)


@pytest.mark.parametrize("first", ["Let me look.\n", ""], ids=["text_then_call", "call_only"])
def test_check_alignment_on_gemma_tokenizer(tok, first):
    # call_only: a reply that opens with the call once rendered "model\n\n", merging two newline tokens
    replies = [first + block("get_weather(city='Chennai')") + block('get_weather(city="Delhi")'),
               "It is 31 C in Chennai."]
    gen = hf_generator(FakeModel(tok, replies), tok)
    schemas = [{"type": "function", "function": {"name": "get_weather", "parameters": {"city": "string"}}}]
    t = run_agent(gen, TOOLS, [{"role": "system", "content": "Be brief."}, *START], schemas)
    assert t.model_id == "fake/gemma" and len(t.prompt_ids) == 2
    spans = check_alignment(t, tok)
    # step k's decision token (last prompt token) sits just before the assistant span it produced
    for k, i in enumerate(i for i, m in enumerate(t.messages) if m["role"] == "assistant"):
        assert len(t.prompt_ids[k]) - 1 < spans[i].end
        assert tok.decode(t.prompt_ids[k][-3:]) == "<start_of_turn>model\n"
    bad = Trace(**{**t.__dict__, "prompt_ids": [t.prompt_ids[0][:-1] + [0]]})
    with pytest.raises(ValueError, match="step 0"):
        check_alignment(bad, tok)


# --- slow smoke test on real weights ---

@pytest.mark.skipif(os.environ.get("AGENTMRI_SLOW") != "1", reason="set AGENTMRI_SLOW=1")
def test_smoke_gemma_270m():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "unsloth/gemma-3-270m-it"
    tok = AutoTokenizer.from_pretrained(name)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(name).to(device)
    gen = hf_generator(model, tok, max_new_tokens=96)
    schemas = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    t = run_agent(gen, TOOLS, [{"role": "user", "content": "What is the weather in Chennai right now?"}],
                  schemas, max_steps=3)
    for m in t.messages:
        print(f"--- {m['role']}: {m.get('raw', m['content'])!r}")
    print("stop:", t.stop_reason, "| calls:", t.calls)
    check_alignment(t, tok)
