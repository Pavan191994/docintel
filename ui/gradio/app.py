"""Throwaway UI for the demo. Replaced by a proper frontend later — do not polish.

Streaming matters here more than it looks. The LLM call is ~83% of end-to-end
latency (3.8s of 4.5s on a 4,500-token prompt, worse at p95), so a buffered
response leaves a spinner on screen for the better part of ten seconds. Streaming
does not make the answer arrive sooner overall, but citations appear in about a
second and text starts flowing immediately after. For a demo someone opens from
a link, that difference is the whole impression.
"""

import json
import os

import gradio as gr
import httpx

API = os.getenv("API_URL", "http://localhost:8000")
# API is used server-side (httpx calls from this process, e.g. inside the ui
# container it's http://api:8000). The eval iframe renders in the visitor's
# own browser, which cannot resolve that hostname — it needs whatever the API
# is actually reachable at from outside the compose network.
PUBLIC_API = os.getenv("PUBLIC_API_URL", "http://localhost:8000")


def _parse_sse(lines):
    """Yield (event, data) pairs from a server-sent event stream.

    SSE frames are 'event: name' then 'data: json' then a blank line. httpx
    gives us lines, so we accumulate until the blank line closes the frame.
    """
    event = None
    for line in lines:
        if not line:
            event = None
            continue
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:") and event:
            yield event, json.loads(line[5:].strip())


def _format_sources(citations):
    if not citations:
        return ""
    parts = []
    for c in citations:
        head = f"**[chunk {c['chunk_id']}]** {c['product']} {c['version']}"
        if c.get("page_number"):
            head += f", p{c['page_number']}"
        parts.append(f"{head}\n\n{c['snippet']}...")
    return "\n\n".join(parts)


def ask(question, pipeline, product, version, top_k):
    """Generator: yields (answer, sources, meta) as the stream arrives.

    Gradio treats a generator function as a streaming output, re-rendering the
    bound components on each yield.
    """
    if not question or not question.strip():
        yield "", "", ""
        return

    payload = {
        "question": question,
        "tenant_slug": "demo",
        "pipeline": pipeline,
        "top_k": int(top_k),
    }
    if product != "any":
        payload["product"] = product
    if version != "any":
        payload["version"] = version

    answer = ""
    sources = ""
    yield "", "", "_retrieving..._"

    try:
        with httpx.stream("POST", f"{API}/query/stream", json=payload, timeout=180) as response:
            response.raise_for_status()
            for event, data in _parse_sse(response.iter_lines()):
                if event == "citations":
                    # Sources land before the LLM call finishes, so they render
                    # while the answer is still being written.
                    sources = _format_sources(data["citations"])
                    yield answer, sources, "_generating..._"
                elif event == "sql":
                    # The sql route has no chunks — the query it ran is the
                    # citation, so it takes the sources panel instead.
                    sources = f"**SQL**\n\n```sql\n{data['sql']}\n```"
                    yield answer, sources, "_generating..._"
                elif event == "token":
                    answer += data["text"]
                    yield answer, sources, "_generating..._"
                elif event == "error":
                    yield data["message"], sources, ""
                    return
                elif event == "done":
                    meta = f"pipeline: {data['pipeline']}"
                    if data.get("cached"):
                        # A cache hit skipped routing and retrieval entirely —
                        # showing "route: simple · top_k 5" would describe work
                        # that never happened. Same move as surfacing the route
                        # itself: a cache nobody sees isn't a demo feature.
                        meta += " · cached"
                        if data.get("cache_similarity") is not None:
                            meta += f" ({data['cache_similarity']:.3f} sim)"
                    else:
                        if data.get("route"):
                            meta += f" · route: {data['route']}"
                        if data.get("top_k") is not None:
                            meta += f" · top_k {data['top_k']}"
                    meta += f" · {data['latency_ms']}ms"
                    yield answer, sources, meta
                    return
    except httpx.HTTPStatusError as exc:
        yield f"Request failed: {exc.response.status_code}", "", ""
    except httpx.RequestError as exc:
        yield f"Could not reach the API: {exc}", "", ""


def fetch_stats(days):
    try:
        r = httpx.get(f"{API}/stats", params={"days": int(days)}, timeout=30)
        r.raise_for_status()
        d = r.json()
    except Exception as exc:
        return f"Could not load stats: {exc}"

    lat = d.get("latency", {})
    lines = [
        f"### Last {d['window_days']} days",
        "",
        f"**Queries** {d['queries']}  ·  **Cache hit rate** {d['cache_hit_rate']:.0%}",
        "",
        f"**Cost per query** ₹{d['cost_per_query_inr']:.4f}  "
        f"(₹{d['cost_per_uncached_query_inr']:.4f} uncached)",
        "",
        f"**Total** ₹{d['total_cost_inr']:.2f} / ${d['total_cost_usd']:.4f}  ·  "
        f"{d['prompt_tokens']:,} in / {d['completion_tokens']:,} out",
    ]

    if lat:
        lines += ["", "**Latency**", "", "| | n | p50 | p95 |", "|---|---|---|---|"]
        for k in ("cached", "uncached"):
            v = lat.get(k)
            if v:
                lines.append(f"| {k} | {v['n']} | {v['p50_ms']}ms | {v['p95_ms']}ms |")

    if d.get("by_route"):
        lines += [
            "",
            "**By route**",
            "",
            "| route | queries | tokens | ₹/query |",
            "|---|---|---|---|",
        ]
        for route, v in sorted(d["by_route"].items(), key=lambda x: -x[1]["queries"]):
            lines.append(
                f"| {route} | {v['queries']} | {v['tokens']:,} | ₹{v['cost_per_query_inr']:.4f} |"
            )

    if d.get("by_model"):
        lines += [
            "",
            "**By model**",
            "",
            "| model | queries | tokens | ₹ total |",
            "|---|---|---|---|",
        ]
        for model, v in sorted(d["by_model"].items(), key=lambda x: -x[1]["queries"]):
            lines.append(f"| {model} | {v['queries']} | {v['tokens']:,} | ₹{v['cost_inr']:.4f} |")

    return "\n".join(lines)


with gr.Blocks(title="DocIntel") as demo:
    gr.Markdown("## DocIntel — PostgreSQL & Kubernetes docs")

    with gr.Tab("Ask"):
        q = gr.Textbox(label="Question", lines=2)
        with gr.Row():
            pipeline = gr.Radio(["v0", "v1"], value="v1", label="Pipeline")
            product = gr.Dropdown(["any", "postgresql", "kubernetes"], value="any", label="Product")
            version = gr.Dropdown(["any", "13", "16", "1.24", "1.31"], value="any", label="Version")
            top_k = gr.Slider(1, 20, value=15, step=1, label="Top K")
        btn = gr.Button("Ask", variant="primary")
        answer = gr.Markdown(label="Answer")
        meta = gr.Markdown()
        sources = gr.Markdown(label="Retrieved chunks")

        btn.click(ask, [q, pipeline, product, version, top_k], [answer, sources, meta])
        q.submit(ask, [q, pipeline, product, version, top_k], [answer, sources, meta])

    with gr.Tab("Stats"):
        gr.Markdown("Token cost and cache performance, computed from the usage log.")
        days = gr.Radio([1, 7, 30], value=7, label="Window (days)")
        refresh = gr.Button("Refresh")
        out = gr.Markdown()
        refresh.click(fetch_stats, [days], [out])
        days.change(fetch_stats, [days], [out])
        demo.load(fetch_stats, [days], [out])

    with gr.Tab("Eval report"):
        gr.HTML(
            f'<iframe src="{PUBLIC_API}/eval" style="width:100%;height:85vh;'
            'border:none;border-radius:10px;background:#0b0b0c"></iframe>'
        )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
