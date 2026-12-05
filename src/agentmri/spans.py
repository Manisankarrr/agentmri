"""Map every token of a chat-templated agent run to the message it came from."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Span:
    """Tokens [start, end) of the rendered run belong to messages[index]."""

    index: int
    kind: str  # "system" | "user" | "assistant" | "tool_call" | "tool_result"
    start: int
    end: int


def _kind(message: Mapping[str, Any]) -> str:
    role = message["role"]
    if role == "tool":
        return "tool_result"
    # shortcut: an assistant turn with both text and tool calls is one "tool_call" span;
    # split it by locating the call tokens once a demo needs the text part alone.
    if role == "assistant" and message.get("tool_calls"):
        return "tool_call"
    return role


def _ids(tokenizer: Any, messages: Sequence[Mapping[str, Any]], tools: Any, chat_template: str | None) -> list[int]:
    ids = tokenizer.apply_chat_template(list(messages), tools=tools, chat_template=chat_template, tokenize=True)
    # Newer transformers return a BatchEncoding (a Mapping) instead of a list.
    return list(ids["input_ids"] if isinstance(ids, Mapping) else ids)


def span_map(
    tokenizer: Any, messages: Sequence[Mapping[str, Any]], tools: Any = None, chat_template: str | None = None
) -> list[Span]:
    """Render the run one message at a time; each message's span is the tokens it added.

    chat_template overrides the tokenizer's own (e.g. agentmri.GEMMA3_TOOLS for Gemma 3).

    Raises ValueError when the chat template is not prefix-stable (adding a message
    rewrites earlier tokens, as templates that strip old reasoning do), because the
    spans would then point at the wrong tokens.
    """
    spans: list[Span] = []
    prev: list[int] = []
    for i, message in enumerate(messages):
        ids = _ids(tokenizer, messages[: i + 1], tools, chat_template)
        if ids[: len(prev)] != prev:
            raise ValueError(
                f"chat template is not prefix-stable at message {i}: "
                "adding it changed earlier tokens, so spans can't be aligned"
            )
        spans.append(Span(i, _kind(message), len(prev), len(ids)))
        prev = ids
    return spans
