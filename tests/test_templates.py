import pytest

from agentmri import GEMMA3_TOOLS, span_map

transformers = pytest.importorskip("transformers")


TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"city": "string"}}}]
CALL = {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Chennai", "days": 2}}}
RUN = [
    {"role": "system", "content": "you are helpful"},
    {"role": "user", "content": "weather in Chennai"},
    {"role": "assistant", "content": None, "tool_calls": [CALL, CALL]},
    {"role": "tool", "content": "31 C sunny"},
    {"role": "tool", "content": "29 C rain"},
    {"role": "assistant", "content": "It is 31 C"},
]


def render(tok, messages, **kw):
    return tok.apply_chat_template(messages, tokenize=False, **kw)


def test_plain_chat_matches_stock_template(tok):
    chat = [RUN[0], RUN[1], {"role": "assistant", "content": "Hi "}, {"role": "user", "content": "more"}]
    stock = render(tok, chat, add_generation_prompt=True)
    assert render(tok, chat, chat_template=GEMMA3_TOOLS, add_generation_prompt=True) == stock
    # without a generation prompt the last user turn stays open, by design (prefix stability)
    assert render(tok, chat, chat_template=GEMMA3_TOOLS) + "<end_of_turn>\n<start_of_turn>model\n" == stock


def test_tool_run_spans_hold_their_own_text(tok):
    spans = span_map(tok, RUN, tools=TOOLS, chat_template=GEMMA3_TOOLS)
    ids = tok.apply_chat_template(RUN, tools=TOOLS, chat_template=GEMMA3_TOOLS, tokenize=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    text = [tok.decode(ids[s.start : s.end]) for s in spans]
    assert [s.kind for s in spans] == ["system", "user", "tool_call", "tool_result", "tool_result", "assistant"]
    assert "you are helpful" in text[0] and '"name": "get_weather"' in text[0]
    assert "weather in Chennai" in text[1] and "helpful" not in text[1]
    assert text[2].count('```tool_code\nget_weather(city="Chennai", days=2)\n```') == 2
    # consecutive tool results share one user turn, so Gemma still sees user/model alternation
    assert text[3] == "<start_of_turn>user\n```tool_output\n31 C sunny\n```"
    assert text[4] == "\n\n```tool_output\n29 C rain\n```"
    assert text[5].startswith("<end_of_turn>\n<start_of_turn>model\nIt is 31 C")


def test_tools_without_system_open_the_first_user_turn(tok):
    out = render(tok, RUN[1:2], tools=TOOLS, chat_template=GEMMA3_TOOLS, add_generation_prompt=True)
    assert out.startswith("<bos><start_of_turn>user\nYou can call these functions.")
    assert out.endswith("\n\nweather in Chennai<end_of_turn>\n<start_of_turn>model\n")


def test_format_sketch_is_not_a_callable_example(tok):
    from agentmri import parse_tool_calls
    from agentmri.tasks import SCHEMAS

    # 1B copied every callable example (function_name, get_time), names and arguments alike
    out = render(tok, [{"role": "user", "content": "hi"}], tools=SCHEMAS, chat_template=GEMMA3_TOOLS)
    assert "```tool_code\n<tool_name>(<arg>=<value>)\n```" in out
    calls, errors = parse_tool_calls(out)
    assert calls == [] and len(errors) == 1  # the sketch parses as nothing a run could copy
    assert "get_time" not in out and "function_name" not in out and "timezone" not in out


def test_late_system_message_is_refused(tok):
    with pytest.raises(Exception, match="system message must come first"):
        render(tok, [RUN[1], RUN[0]], chat_template=GEMMA3_TOOLS)
