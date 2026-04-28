"""
AutoFlow AI v2 — Main Application
====================================
Gradio dashboard that runs the LangGraph agent with real-time
execution streaming. Deployable on Hugging Face Spaces.
"""

import gradio as gr
import os
import time
from PyPDF2 import PdfReader
from graph_agent import workflow, AgentState
from tools import TOOL_REGISTRY

# ══════════════════════════════════════════════════════════════════════════
# FILE PROCESSING
# ══════════════════════════════════════════════════════════════════════════


def extract_text(file_path: str) -> str:
    if file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    for enc in ["utf-8", "latin-1", "cp1252"]:
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue
    return ""


# ══════════════════════════════════════════════════════════════════════════
# AGENT RUNNER (streams LangGraph execution to Gradio)
# ══════════════════════════════════════════════════════════════════════════


def run_agent_pipeline(file, instruction: str):
    """Run the LangGraph agent and yield real-time updates."""

    if file is None:
        yield "⚠️ Upload a document first.", "", "", ""
        return
    if not instruction.strip():
        yield "⚠️ Enter an instruction.", "", "", ""
        return

    file_path = file.name if hasattr(file, "name") else str(file)
    filename = os.path.basename(file_path)

    yield f"📄 Reading **{filename}**...", "", "", ""
    text = extract_text(file_path)
    if len(text.strip()) < 20:
        yield f"⚠️ Could not extract text from **{filename}**.", "", "", ""
        return

    word_count = len(text.split())

    # Prepare initial state for LangGraph
    initial_state: AgentState = {
        "document_text": text,
        "instruction": instruction,
        "filename": filename,
        "planned_tools": [],
        "current_step": 0,
        "trace": [],
        "results": {},
        "final_report": "",
        "status": "planning",
    }

    # Run the graph — LangGraph returns the final state
    yield f"🧠 Planning workflow for **{filename}** ({word_count:,} words)...", "", "", ""

    start_time = time.time()

    # We use stream mode to get state updates after each node
    plan_md = ""
    trace_md = ""
    report_md = ""
    metrics_md = ""

    try:
        for event in workflow.stream(initial_state, stream_mode="updates"):
            for node_name, node_output in event.items():

                if node_name == "planner":
                    # Show plan
                    trace_entries = node_output.get("trace", [])
                    if trace_entries:
                        plan_md = (
                            f"## 🗺️ Execution Plan\n\n"
                            f"**Goal:** {instruction}\n\n"
                            f"**Document:** {filename} ({word_count:,} words)\n\n"
                            f"{trace_entries[0].get('output', '')}"
                        )
                    yield plan_md, "", "", ""

                elif node_name == "executor":
                    trace_entries = node_output.get("trace", [])
                    for entry in trace_entries:
                        tool_name = entry.get("tool", "")
                        thought = entry.get("thought", "")
                        output = entry.get("output", "")
                        icon_line = entry.get("icon", "")
                        dur = entry.get("duration", 0)

                        trace_md += (
                            f"\n### {icon_line}\n"
                            f"*{thought}*\n\n"
                            f"<details><summary>View output ({dur:.1f}s)</summary>\n\n"
                            f"{output}\n\n</details>\n\n---\n"
                        )
                    yield plan_md, trace_md, "", ""

                elif node_name == "synthesizer":
                    report_md = node_output.get("final_report", "")
                    total = time.time() - start_time
                    step_count = len(node_output.get("trace", [])) + len(initial_state.get("planned_tools", []))

                    metrics_md = (
                        f"⏱️ **{total:.1f}s** total  |  "
                        f"🔧 **{node_output.get('trace', [{}])[0].get('duration', step_count)}** tools  |  "
                        f"📄 **{word_count:,}** words  |  "
                        f"🏗️ LangGraph StateGraph"
                    )

    except Exception as e:
        trace_md += f"\n\n❌ **Agent error:** {str(e)}"

    total = time.time() - start_time
    final_state = workflow.invoke(initial_state) if not report_md else None
    if final_state and not report_md:
        report_md = final_state.get("final_report", "No report generated.")

    if not metrics_md:
        metrics_md = f"⏱️ **{total:.1f}s** total  |  📄 **{word_count:,}** words"

    yield plan_md, trace_md, report_md, metrics_md


# ══════════════════════════════════════════════════════════════════════════
# GRADIO UI
# ══════════════════════════════════════════════════════════════════════════

css = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=IBM+Plex+Mono:wght@400;500&display=swap');

* { font-family: 'Outfit', sans-serif !important; }
code, pre, .code { font-family: 'IBM Plex Mono', monospace !important; }

.gradio-container {
    max-width: 1150px !important;
    margin: auto !important;
    background: #050508 !important;
}

.hero {
    text-align: center;
    padding: 2.8rem 1.5rem 1.5rem;
    position: relative;
    background:
        radial-gradient(ellipse at 30% 40%, rgba(251, 146, 60, 0.05) 0%, transparent 55%),
        radial-gradient(ellipse at 70% 60%, rgba(56, 189, 248, 0.04) 0%, transparent 55%);
    border: 1px solid rgba(255,255,255,0.04);
    border-radius: 20px;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(251,146,60,0.6), rgba(56,189,248,0.6), transparent);
}
.hero h1 {
    font-size: 2.6rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.04em !important;
    background: linear-gradient(135deg, #fb923c 0%, #38bdf8 50%, #a78bfa 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    margin: 0 !important;
}
.hero p {
    color: #6b7280 !important;
    font-size: 0.88rem !important;
    font-weight: 300 !important;
    letter-spacing: 0.06em !important;
    margin-top: 0.25rem !important;
}
.hero .badges {
    margin-top: 0.8rem;
    display: flex;
    justify-content: center;
    gap: 0.6rem;
    flex-wrap: wrap;
}
.hero .badge {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    border: 1px solid rgba(255,255,255,0.08);
    color: #9ca3af;
}

.metrics-bar {
    background: rgba(251, 146, 60, 0.05) !important;
    border: 1px solid rgba(251, 146, 60, 0.12) !important;
    border-radius: 10px !important;
    padding: 0.6rem 1rem !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.8rem !important;
    color: #fb923c !important;
}

.gr-button-primary {
    background: linear-gradient(135deg, #fb923c, #f97316) !important;
    border: none !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
    font-size: 0.82rem !important;
}
.gr-button-primary:hover {
    filter: brightness(1.15) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 24px rgba(251,146,60,0.3) !important;
    transition: all 0.25s ease !important;
}
.gr-button-secondary {
    border-color: rgba(255,255,255,0.08) !important;
    color: #9ca3af !important;
    font-weight: 500 !important;
}

.tab-nav button { font-weight: 600 !important; letter-spacing: 0.02em !important; }
.tab-nav button.selected { border-color: #fb923c !important; color: #fb923c !important; }

footer { display: none !important; }
"""

# Preset workflows
PRESETS = {
    "📋 Full Analysis": "Perform a full analysis: extract sections, summarize, extract entities, classify risks, and generate a checklist",
    "⚖️ Contract Review": "Review this contract: extract sections, summarize key terms, identify parties and dates, flag risky clauses, create a checklist, and draft a summary email",
    "📊 Data Report": "Analyze this data: compute statistics, summarize findings, and draft a report email",
    "🔬 Research Paper": "Analyze this research: map sections, summarize findings, and extract researchers and institutions",
    "⚡ Quick Summary": "Give me a quick summary and extract the key entities",
}


with gr.Blocks(css=css, theme=gr.themes.Base(primary_hue="orange")) as demo:

    # Hero
    gr.HTML("""
    <div class="hero">
        <h1>⚡ AutoFlow AI</h1>
        <p>AGENTIC WORKFLOW ENGINE · LANGGRAPH + MCP</p>
        <div class="badges">
            <span class="badge">🏗️ LangGraph StateGraph</span>
            <span class="badge">🔌 MCP Server</span>
            <span class="badge">🤖 4 AI Models</span>
            <span class="badge">🔧 8 Tools</span>
        </div>
    </div>
    """)

    # Input
    with gr.Row():
        with gr.Column(scale=2):
            file_input = gr.File(
                label="📂 Upload Document",
                file_types=[".pdf", ".txt", ".md", ".csv"],
                type="filepath",
            )
        with gr.Column(scale=3):
            instruction_input = gr.Textbox(
                label="🎯 What should I do with this document?",
                placeholder="e.g., Summarize this contract, flag risky clauses, extract all deadlines, and draft a summary email...",
                lines=3, max_lines=5,
            )

    # Presets
    gr.Markdown("**Quick Workflows:**")
    with gr.Row():
        preset_btns = []
        for name in PRESETS:
            btn = gr.Button(name, variant="secondary", size="sm")
            preset_btns.append((name, btn))

    run_btn = gr.Button("🚀 Run Agent", variant="primary", size="lg")

    # Metrics bar
    metrics_display = gr.Markdown(elem_classes=["metrics-bar"])

    # Tabbed output
    with gr.Tabs():
        with gr.Tab("🗺️ Plan"):
            plan_output = gr.Markdown(value="*Upload a document and describe what you need.*")
        with gr.Tab("⚙️ Execution Trace"):
            trace_output = gr.Markdown(value="*LangGraph execution trace will stream here...*")
        with gr.Tab("📊 Final Report"):
            report_output = gr.Markdown(value="*Consolidated analysis report appears after execution.*")

    # Tools reference
    with gr.Accordion("🔧 Available Tools & Architecture", open=False):
        tool_md = "### Tool Registry\n\n"
        for name, info in TOOL_REGISTRY.items():
            tool_md += f"- {info['icon']} **{info['name']}** (`{name}`) — {info['desc']}\n"
        tool_md += "\n### Architecture\n\n"
        tool_md += "```\n"
        tool_md += "START → [Planner] → [Executor] ⟲ loop → [Synthesizer] → END\n"
        tool_md += "            │              │                    │\n"
        tool_md += "     Parse instruction   Run tool,        Merge all results\n"
        tool_md += "     into tool plan      pass context     into final report\n"
        tool_md += "```\n"
        tool_md += "\n**Graph type:** LangGraph `StateGraph` with conditional edges\n"
        tool_md += "**MCP Server:** Exposes all tools via Model Context Protocol (FastMCP)\n"
        tool_md += "**Models:** BART-CNN · RoBERTa-squad2 · BART-MNLI · spaCy NER\n"
        gr.Markdown(tool_md)

    # Footer
    gr.Markdown(
        """
        ---
        <center style="color:#4b5563; font-size:0.75rem; letter-spacing:0.04em;">
        <b>AutoFlow AI v2</b> · LangGraph StateGraph + MCP Server
        · Models: BART-CNN · RoBERTa-squad2 · BART-MNLI · spaCy
        · Zero API keys · Fully open-source
        </center>
        """
    )

    # ── Wiring ────────────────────────────────────────────────────────────

    for name, btn in preset_btns:
        btn.click(fn=lambda n=name: PRESETS[n], inputs=[], outputs=[instruction_input])

    run_btn.click(
        fn=run_agent_pipeline,
        inputs=[file_input, instruction_input],
        outputs=[plan_output, trace_output, report_output, metrics_display],
    )


if __name__ == "__main__":
    demo.queue().launch(share=False)
