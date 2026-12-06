import json
import os
import time

import pytest
import torch

from agentmri import GEMMA3_TOOLS, Trace, capture, check_alignment, hf_generator, load_activations, run_agent
from test_agent import TOOLS, FakeModel, block

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tok():
    try:  # ungated mirror of google/gemma-3-1b-it's tokenizer; no weights are downloaded
        return transformers.AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it")
    except OSError as e:
        pytest.skip(f"Gemma 3 tokenizer unavailable: {e}")


def tiny_gemma(dtype=torch.float32, n_layers=4):
    cfg = transformers.Gemma3TextConfig(
        vocab_size=262208, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, sliding_window=8,
        layer_types=["sliding_attention"] * (n_layers - 1) + ["full_attention"])
    torch.manual_seed(0)
    return transformers.Gemma3ForCausalLM(cfg).to(dtype).eval()


SCHEMAS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"city": "string"}}}]
START = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "weather in Chennai?"}]


def scripted_trace(tok):
    gen = hf_generator(FakeModel(tok, ["Checking.\n" + block('get_weather(city="Chennai")'), "It is 31 C."]), tok)
    return run_agent(gen, TOOLS, START, SCHEMAS)


def reference(model, tok, trace):
    """Per-layer residuals [n_layers, n_tokens, d] from plain HF: hidden_states[1:-1], plus a hook
    for the last layer, because HF's last hidden state has the final norm applied."""
    ids = tok.apply_chat_template(trace.messages, tools=SCHEMAS, chat_template=GEMMA3_TOOLS, tokenize=True)
    ids = torch.tensor([ids["input_ids"] if hasattr(ids, "keys") else ids])
    last = {}
    handle = model.model.layers[-1].register_forward_hook(lambda m, a, o: last.setdefault("h", o))
    with torch.no_grad():
        hs = model(ids, output_hidden_states=True).hidden_states
    handle.remove()
    return torch.stack([h[0] for h in hs[1:-1]] + [last["h"][0]])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=str)
def test_capture_matches_hf_exactly(tok, tmp_path, dtype):
    model, trace = tiny_gemma(dtype), scripted_trace(tok)
    capture(trace, model, tok, tmp_path)
    t, meta = load_activations(tmp_path)
    spans = check_alignment(trace, tok)
    n_tok, ref = meta["n_tokens"], reference(model, tok, trace)
    assert meta["layers_full"] == [2, 3] and meta["dtype"] == str(dtype).removeprefix("torch.") and meta["layers"] == 4
    assert {k: (tuple(v.shape), v.dtype) for k, v in t.items()} == {
        "decision": ((2, 4, 64), dtype), "span_mean": ((len(spans), 4, 64), dtype),
        "full_L2": ((n_tok, 64), dtype), "full_L3": ((n_tok, 64), dtype)}
    pos = [len(p) - 1 for p in trace.prompt_ids]
    assert meta["decision_positions"] == pos
    # NNsight reads exactly the numbers HF computes: bit-exact, not just close
    assert torch.equal(t["decision"], ref[:, pos].transpose(0, 1))
    assert torch.equal(t["full_L2"], ref[2]) and torch.equal(t["full_L3"], ref[3])
    means = torch.stack([ref[:, s.start:s.end].float().mean(1) for s in spans]).to(dtype)
    assert torch.equal(t["span_mean"], means)


def test_round_trip_and_run_dir_contents(tok, tmp_path):
    model, trace = tiny_gemma(), scripted_trace(tok)
    capture(trace, model, tok, tmp_path, layers_full=[0])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["activations.safetensors", "meta.json", "trace.jsonl"]
    assert Trace.load(tmp_path) == trace
    t1, meta = load_activations(tmp_path)
    capture(Trace.load(tmp_path), model, tok, tmp_path / "again", layers_full=[0])
    t2, meta2 = load_activations(tmp_path / "again")
    assert meta == meta2 and t1.keys() == t2.keys() and all(torch.equal(t1[k], t2[k]) for k in t1)
    assert meta["model_id"] == "fake/gemma"
    assert meta["spans"][0] == {"index": 0, "kind": "system", "start": 0, "end": meta["spans"][1]["start"]}


def test_capture_leaves_the_model_usable_and_in_place(tok, tmp_path):
    model, trace = tiny_gemma(), scripted_trace(tok)
    x = torch.tensor([trace.prompt_ids[0]])
    with torch.no_grad():
        before = model(x).logits
    capture(trace, model, tok, tmp_path)
    with torch.no_grad():
        assert torch.equal(model(x).logits, before)
    assert model.device.type == "cpu" and model.dtype == torch.float32


def test_misaligned_trace_is_refused(tok, tmp_path):
    trace = scripted_trace(tok)
    trace.prompt_ids[1] = trace.prompt_ids[1][:-1] + [0]
    with pytest.raises(ValueError, match="step 1"):
        capture(trace, tiny_gemma(), tok, tmp_path)
    assert not (tmp_path / "activations.safetensors").exists()


def test_injected_inf_names_layer_and_token(tok, tmp_path):
    model, trace = tiny_gemma(), scripted_trace(tok)

    def poison(module, args, out):
        out[:, 7] = float("inf")  # later layers spread it; the first bad layer is the one reported

    model.model.layers[1].register_forward_hook(poison)
    with pytest.raises(FloatingPointError, match="layer 1, token 7"):
        capture(trace, model, tok, tmp_path)
    assert not any(p.name.startswith("activations") for p in tmp_path.iterdir())


def test_old_trace_without_new_fields_loads(tmp_path):
    (tmp_path / "trace.jsonl").write_text(json.dumps({"role": "user", "content": "hi"}) + "\n")
    (tmp_path / "meta.json").write_text(json.dumps({"tool_schemas": None, "calls": [], "model_id": "m",
                                                    "template_hash": None, "sampling": {}, "seed": 0,
                                                    "stop_reason": "final_answer", "prompt_ids": []}))
    t = Trace.load(tmp_path)
    assert t.dtype is None and t.generated_ids == []


def test_same_device_greedy_replay_is_identical(tok):
    model = tiny_gemma()
    runs = [run_agent(hf_generator(model, tok, max_new_tokens=6), TOOLS, START, SCHEMAS, max_steps=1)
            for _ in range(2)]
    assert runs[0].messages == runs[1].messages and runs[0].generated_ids == runs[1].generated_ids
    assert len(runs[0].generated_ids[0]) > 0 and runs[0].dtype == "float32"


@pytest.mark.skipif(os.environ.get("AGENTMRI_SLOW") != "1", reason="set AGENTMRI_SLOW=1")
def test_slow_capture_gemma_270m(tmp_path):
    name = "unsloth/gemma-3-270m-it"
    tok = transformers.AutoTokenizer.from_pretrained(name)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = transformers.AutoModelForCausalLM.from_pretrained(name).to(device)
    gen = hf_generator(model, tok, max_new_tokens=64)
    trace = run_agent(gen, TOOLS, [{"role": "user", "content": "Use get_weather: what is the weather in Chennai?"}],
                      SCHEMAS, max_steps=3)
    t0 = time.perf_counter()
    path = capture(trace, model, tok, tmp_path)
    _, meta = load_activations(tmp_path)
    print(f"\n{device} {meta['dtype']}: {meta['n_tokens']} tokens, {len(trace.prompt_ids)} steps, "
          f"layers_full={meta['layers_full']}, shard {path.stat().st_size / 1e6:.2f} MB, "
          f"capture {time.perf_counter() - t0:.2f}s")
