"""Static, self-contained HTML pages for one run or two runs side by side (research.md §3.7).

Model output, tool results and every other string read from a run are untrusted: all of it goes
through html.escape, and the page has no JavaScript, so nothing in a run can execute.
"""

import json
from html import escape
from pathlib import Path

from agentmri.agent import Trace
from agentmri.branch import compare
from agentmri.capture import SHARD, load_activations
from agentmri.spans import _kind

STRIP_CAP = 2000  # tokens per layer strip (about 70 B each), so a page stays well under 1 MB
ROLES = {"system", "user", "assistant", "tool"}

CSS = """
body{font:14px/1.4 system-ui,sans-serif;margin:1.5em;color:#222;max-width:1400px}
h1{font-size:1.3em}h2{font-size:1.1em;margin-top:1.5em}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 8px;text-align:left;vertical-align:top}
pre{white-space:pre-wrap;word-break:break-word;margin:.3em 0;font:13px/1.35 ui-monospace,monospace}
.msg{border-left:4px solid #999;padding:.2em .6em;margin:.5em 0;background:#fafafa}
.system{border-color:#777}.user{border-color:#2a6fdb}.assistant{border-color:#1b9e5a}.tool{border-color:#c77d00}
.call{background:#fff4e0;padding:.2em .6em;margin:.2em 0 .2em 1em}
.dec{color:#b00;font-weight:600;margin-top:1em}.err{color:#b00;font-weight:600}
.strip{display:flex;flex-wrap:wrap;margin:.3em 0 1em}
.strip i{width:4px;height:18px;display:block}.strip i.d{outline:2px solid #b00;z-index:1}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:1.5em}
"""


def _e(x) -> str:
    return escape(str(x), quote=True)


def _json(x) -> str:
    return _e(json.dumps(x, ensure_ascii=False))


def _page(title: str, body: str) -> str:
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{_e(title)}</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")


def _table(rows: dict) -> str:
    return "<table>" + "".join(f"<tr><th>{_e(k)}</th><td>{v}</td></tr>" for k, v in rows.items()) + "</table>"


def _meta(t: Trace) -> str:
    rows = {k: _e(getattr(t, k)) for k in ("model_id", "dtype", "template_hash", "seed", "stop_reason", "max_steps")}
    rows["sampling"] = _json(t.sampling)
    if t.branched_at is not None:
        rows["branched at step"], rows["steer"] = _e(t.branched_at), _json(t.steer)
    return _table(rows)


def _transcript(t: Trace) -> str:
    """Every message in order with role and span kind; a marker before each step's reply names its
    decision token (the last prompt token, which capture stores at every layer)."""
    start, k, out = t.n_start_messages or 0, 0, []
    for i, m in enumerate(t.messages):
        step = None
        if m["role"] == "assistant" and i >= start and k < len(t.prompt_ids):
            step, p = k, t.prompt_ids[k]
            out.append(f'<div class="dec">▶ step {k} · decision token at position {len(p) - 1} (id {_e(p[-1])})</div>')
            k += 1
        role = m["role"] if m["role"] in ROLES else "other"
        out.append(f'<div class="msg {role}"><b>#{i} {_e(m["role"])} · {_e(_kind(m))}</b><pre>{_e(m["content"])}</pre>')
        if "raw" in m and m["raw"] != m["content"]:
            out.append(f"<details><summary>raw model text</summary><pre>{_e(m['raw'])}</pre></details>")
        out.append("</div>")
        for c in (c for c in t.calls if step is not None and c["step"] == step):
            out.append(f'<div class="call">call <b>{_e(c["name"])}</b>({_json(c["arguments"])}) '
                       f'→ <code>{_e(c.get("result"))}</code></div>')
    return "".join(out)


def _strips(run_dir: Path) -> str:
    """One strip per full_L{l} layer: a cell per token, shaded by residual norm."""
    tensors, meta = load_activations(run_dir)
    dec = set(meta["decision_positions"])
    out = ["<p>Shade = residual norm, scaled per layer between the min and max over tokens 1.. (token 0, "
           "the BOS, usually has an outsized norm and is clipped). Red outline = decision token. Hover for values."]
    if meta["n_tokens"] > STRIP_CAP:
        out.append(f" Showing the first {STRIP_CAP} of {_e(meta['n_tokens'])} tokens.")
    out.append("</p><p>Spans: " + ", ".join(
        f"#{_e(s['index'])} {_e(s['kind'])} [{_e(s['start'])}, {_e(s['end'])})" for s in meta["spans"]) + "</p>")
    for layer in meta["layers_full"]:
        norms = tensors[f"full_L{layer}"].float().norm(dim=-1)
        ref = norms[1:] if len(norms) > 1 else norms
        lo, hi = ref.min().item(), ref.max().item()
        cells = []
        for t, r in enumerate(norms[:STRIP_CAP].tolist()):
            v = min(max((r - lo) / (hi - lo or 1.0), 0.0), 1.0)
            cls = ' class="d"' if t in dec else ""
            cells.append(f'<i{cls} style="background:rgba(200,70,20,{v:.2f})" '
                         f'title="layer {_e(layer)}, token {t}: {r:.4g}"></i>')
        out.append(f'<div>layer {_e(layer)}</div><div class="strip">{"".join(cells)}</div>')
    return "".join(out)


def view(run_dir: str | Path, out: str | Path | None = None) -> Path:
    """Write one offline HTML page for a run dir (default run_dir/view.html) and return its path."""
    run_dir = Path(run_dir)
    t = Trace.load(run_dir)
    label = json.loads((run_dir / "label.json").read_text()) if (run_dir / "label.json").exists() else {}
    body = [f"<h1>agentmri run: {_e(label.get('task_id', run_dir.name))}</h1>"]
    if label:
        body.append("<h2>Task</h2>" + _table({
            "task_id": _e(label.get("task_id")), "family": _e(label.get("family")),
            "label": f"<b>{_e(label.get('label'))}</b>",
            "expected call": _json(label.get("expected")), "actual call": _json(label.get("actual"))}))
    body.append("<h2>Run</h2>" + _meta(t))
    body.append(f"<h2>Transcript ({len(t.prompt_ids)} steps)</h2>" + _transcript(t))
    body.append("<h2>Activations</h2>")
    if label.get("capture_error"):
        body.append(f'<p class="err">capture failed: {_e(label["capture_error"])}</p>')
    elif (run_dir / SHARD).exists():
        body.append(_strips(run_dir))
    else:
        body.append("<p>No activations captured for this run.</p>")
    path = Path(out) if out else run_dir / "view.html"
    path.write_text(_page(f"agentmri: {run_dir.name}", "".join(body)), encoding="utf-8")
    return path


def view_diff(run_a: str | Path, run_b: str | Path, out: str | Path | None = None) -> Path:
    """Write a side-by-side page for two runs of one task (e.g. original vs branch); default
    run_b/diff.html."""
    a, b = Trace.load(run_a), Trace.load(run_b)
    d = compare(a, b)
    body = [f"<h1>agentmri diff: {_e(Path(run_a).name)} vs {_e(Path(run_b).name)}</h1>", _table({
        "first divergent step": _e("none (identical replies)" if d.first_divergent_step is None
                                   else d.first_divergent_step),
        "steps": _e(f"{d.steps[0]} vs {d.steps[1]}"), "stop reason": _e(f"{d.stop_reason[0]} vs {d.stop_reason[1]}"),
        "generated tokens": _e(f"{d.generated_tokens[0]} vs {d.generated_tokens[1]}"),
        "branched at step (B)": _e(b.branched_at), "steer (B)": _json(b.steer)})]
    body.append("<h2>Changed calls</h2>")
    rows = [(c, k, x, y) for c in d.calls_changed for k, (x, y) in (c["arguments"] or {"(none)": (None, None)}).items()]
    if rows:
        body.append("<table><tr><th>step</th><th>name A → B</th><th>argument</th><th>A</th><th>B</th></tr>" + "".join(
            f"<tr><td>{_e(c['step'])}</td><td>{_e(c['name'][0])} → {_e(c['name'][1])}</td>"
            f"<td>{_e(k)}</td><td>{_json(x)}</td><td>{_json(y)}</td></tr>" for c, k, x, y in rows) + "</table>")
    else:
        body.append("<p>none</p>")
    for name, calls in (("Calls only in A", d.calls_removed), ("Calls only in B", d.calls_added)):
        if calls:
            body.append(f"<h2>{name}</h2>" + "".join(
                f'<div class="call">step {_e(c["step"])}: {_e(c["name"])}({_json(c["arguments"])})</div>' for c in calls))
    body.append('<div class="cols">' + "".join(
        f"<div><h2>{side}: {_e(Path(r).name)}</h2>{_meta(t)}{_transcript(t)}</div>"
        for side, r, t in (("A", run_a, a), ("B", run_b, b))) + "</div>")
    path = Path(out) if out else Path(run_b) / "diff.html"
    path.write_text(_page(f"agentmri diff: {Path(run_a).name} vs {Path(run_b).name}", "".join(body)), encoding="utf-8")
    return path
