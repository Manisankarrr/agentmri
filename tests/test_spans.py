import pytest

from agentmri import Span, span_map


class WordTokenizer:
    """Renders "<role> words </role>" per message; one token id per distinct word."""

    def __init__(self, drop_old_assistant_text: bool = False):
        self.vocab: dict[str, int] = {}
        self.drop_old = drop_old_assistant_text

    def apply_chat_template(self, messages, tools=None, tokenize=True, **kwargs):
        words = []
        for i, m in enumerate(messages):
            text = m.get("content") or ""
            if self.drop_old and m["role"] == "assistant" and i < len(messages) - 1:
                text = ""  # like templates that strip earlier reasoning
            for call in m.get("tool_calls") or []:
                text += f" call {call['function']['name']}"
            words += [f"<{m['role']}>", *text.split(), f"</{m['role']}>"]
        return {"input_ids": [self.vocab.setdefault(w, len(self.vocab)) for w in words]}


RUN = [
    {"role": "system", "content": "you are helpful"},
    {"role": "user", "content": "weather in Chennai"},
    {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather"}}]},
    {"role": "tool", "content": "31 C sunny"},
    {"role": "assistant", "content": "It is 31 C"},
]


def test_spans_cover_every_token_in_order():
    tok = WordTokenizer()
    spans = span_map(tok, RUN)
    total = len(tok.apply_chat_template(RUN)["input_ids"])
    assert [s.kind for s in spans] == ["system", "user", "tool_call", "tool_result", "assistant"]
    assert spans[0].start == 0 and spans[-1].end == total
    assert all(a.end == b.start for a, b in zip(spans, spans[1:]))
    # "<tool> 31 C sunny </tool>" is 5 tokens
    assert spans[3] == Span(index=3, kind="tool_result", start=spans[2].end, end=spans[2].end + 5)


def test_plain_list_output_is_accepted():
    class ListTokenizer(WordTokenizer):
        def apply_chat_template(self, *a, **k):
            return super().apply_chat_template(*a, **k)["input_ids"]

    assert len(span_map(ListTokenizer(), RUN)) == len(RUN)


def test_template_that_rewrites_history_is_refused():
    with pytest.raises(ValueError, match="not prefix-stable at message 3"):
        span_map(WordTokenizer(drop_old_assistant_text=True), RUN[:2] + [
            {"role": "assistant", "content": "thinking hard"},
            {"role": "user", "content": "and tomorrow"},
        ])
