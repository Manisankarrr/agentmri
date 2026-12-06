"""agentmri: interpretability for LLM agents, from capture to steering."""

from agentmri.agent import RecordedTools, Trace, check_alignment, hf_generator, parse_tool_calls, run_agent
from agentmri.branch import Diff, branch, compare, steering_vector
from agentmri.capture import capture, load_activations
from agentmri.probe import probe
from agentmri.spans import Span, span_map
from agentmri.templates import GEMMA3_TOOLS
from agentmri.view import view, view_diff

__all__ = [
    "Diff",
    "GEMMA3_TOOLS",
    "RecordedTools",
    "Span",
    "Trace",
    "branch",
    "capture",
    "check_alignment",
    "compare",
    "hf_generator",
    "load_activations",
    "parse_tool_calls",
    "probe",
    "run_agent",
    "span_map",
    "steering_vector",
    "view",
    "view_diff",
]
