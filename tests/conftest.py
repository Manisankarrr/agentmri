"""Shared fixtures (tok) and helpers (tiny_gemma, FakeModel, block, TOOLS, SCHEMAS, START).

Fixtures are injected by pytest; import helpers with `from conftest import ...`.
"""

import pytest
import torch

TOOLS = {"get_weather": lambda city: f"31 C sunny in {city}"}
SCHEMAS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"city": "string"}}}]
START = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "weather in Chennai?"}]


def block(src):
    return f"```tool_code\n{src}\n```"


@pytest.fixture(scope="session")
def tok():
    transformers = pytest.importorskip("transformers")
    try:  # ungated mirror of google/gemma-3-1b-it's tokenizer; no weights are downloaded
        return transformers.AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it")
    except OSError as e:
        pytest.skip(f"Gemma 3 tokenizer unavailable: {e}")


def tiny_gemma(dtype=torch.float32, n_layers=4):
    """A randomly initialised Gemma 3 text model small enough for fast tests."""
    import transformers

    cfg = transformers.Gemma3TextConfig(
        vocab_size=262208, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, sliding_window=8,
        layer_types=["sliding_attention"] * (n_layers - 1) + ["full_attention"])
    torch.manual_seed(0)
    return transformers.Gemma3ForCausalLM(cfg).to(dtype).eval()


class FakeModel:
    """Stands in for an HF model: .generate appends replies[k] at step k (counted from the prompt's
    model turns), so a branch that resumes mid-run gets the same reply for the same step."""

    def __init__(self, tok, replies):
        self.tok, self.replies = tok, list(replies)
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.config = type("C", (), {"_name_or_path": "fake/gemma"})()

    def generate(self, x, attention_mask, **kw):
        step = self.tok.decode(x[0]).count("<start_of_turn>model") - 1
        reply = self.tok.encode(self.replies[step] + "<end_of_turn>", add_special_tokens=False)
        return torch.cat([x, torch.tensor([reply])], dim=1)
