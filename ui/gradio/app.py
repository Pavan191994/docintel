"""Throwaway UI for v0. Replaced by Next.js in week 6 — do not polish."""
import gradio as gr
import requests


API = "http://localhost:8000"

import os
API = os.getenv("API_URL", "http://localhost:8000")


def ask(question, pipeline, product, version, top_k):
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

    r = requests.post(f"{API}/query", json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()

    sources = "\n\n".join(
        f"**[chunk {c['chunk_id']}]** {c['product']} {c['version']}"
        + (f", p{c['page_number']}" if c["page_number"] else "")
        + f"\n\n{c['snippet']}..."
        for c in data["citations"]
    )
    meta = f"pipeline: {data['pipeline']} · {data['latency_ms']}ms"
    return data["answer"], sources, meta


with gr.Blocks(title="DocIntel") as demo:
    gr.Markdown("## DocIntel — PostgreSQL & Kubernetes docs")
    q = gr.Textbox(label="Question", lines=2)
    with gr.Row():
        pipeline = gr.Radio(["v0", "v1"], value="v0", label="Pipeline")
        product = gr.Dropdown(["any", "postgresql", "kubernetes"], value="any", label="Product")
        version = gr.Dropdown(["any", "13", "16", "1.24", "1.31"], value="any", label="Version")
        top_k = gr.Slider(1, 20, value=5, step=1, label="Top K")
    btn = gr.Button("Ask", variant="primary")
    answer = gr.Markdown(label="Answer")
    meta = gr.Markdown()
    sources = gr.Markdown(label="Retrieved chunks")

    btn.click(ask, [q, pipeline, product, version, top_k], [answer, sources, meta])

if __name__ == "__main__":
    #demo.launch(server_port=7860)
    demo.launch(server_name="0.0.0.0", server_port=7860)