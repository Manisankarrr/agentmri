"""Load a Hugging Face causal LM the way the scripts and the Kaggle guide expect."""

import torch
from transformers import AutoModelForCausalLM


def load_model(name: str, device: str | None = None, dtype: str | None = None) -> torch.nn.Module:
    """device: cuda > mps > cpu unless given. dtype: float16 on CUDA (a T4 has no bf16), the model's
    own elsewhere, unless a name like "float32" is given (the fallback for fp16 overflow)."""
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch_dtype = getattr(torch, dtype) if dtype else torch.float16 if device == "cuda" else "auto"
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype).to(device).eval()
