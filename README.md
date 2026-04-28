# ⚡ AutoFlow AI v2 — Agentic Workflow Engine

An autonomous AI agent built with **LangGraph** and exposed via **MCP (Model Context Protocol)**. Upload any document, describe what you need in plain English, and the agent plans, reasons, and executes a multi-step analysis workflow — all visible in a real-time execution dashboard.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-red)
![MCP](https://img.shields.io/badge/MCP-FastMCP-purple)
![HuggingFace](https://img.shields.io/badge/🤗-Spaces-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ What Makes This Advanced

| Feature | Technology | Why It Matters |
|---|---|---|
| **Stateful Agent Graph** | LangGraph `StateGraph` | Not a linear chain — the agent has conditional routing, loop edges, and typed state flowing between nodes |
| **MCP Server** | FastMCP | Tools are exposed over the Model Context Protocol — Claude Desktop, Cursor, and VS Code Copilot can all connect and use them directly |
| **Multi-Model Orchestration** | 4 transformer models | BART-CNN (summarization), RoBERTa (QA), BART-MNLI (zero-shot classification), spaCy (NER) — each specialized for its task |
| **ReAct Pattern** | Plan → Execute ⟲ → Synthesize | The graph loops through the executor node, running one tool per iteration with full context passing |
| **Observable Execution** | Streaming trace | Every thought, action, and observation is streamed to the UI in real-time |
| **Dual Interface** | Gradio + MCP | Use the web dashboard OR connect via MCP from any compatible AI client |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│    ┌──────────────────────────────┐     ┌──────────────────────────────┐    │
│    │      GRADIO WEB UI           │     │      MCP SERVER              │    │
│    │   (Hugging Face Spaces)      │     │   (Claude / Cursor / VSCode) │    │
│    │                              │     │                              │    │
│    │  Upload → Instruct → Stream  │     │  stdio / SSE transport      │    │
│    └──────────────┬───────────────┘     └──────────────┬───────────────┘    │
│                   │                                    │                    │
│                   └────────────┬───────────────────────┘                    │
│                                │                                            │
│                                ▼                                            │
│    ┌───────────────────────────────────────────────────────────────────┐    │
│    │                 LANGGRAPH STATE GRAPH                              │    │
│    │                                                                   │    │
│    │   ┌──────────┐    ┌──────────┐         ┌──────────────┐          │    │
│    │   │  START    │───▶│ PLANNER  │────────▶│  EXECUTOR    │          │    │
│    │   └──────────┘    │          │         │              │          │    │
│    │                   │ Parse NL │         │ Run tool N   │◀──┐     │    │
│    │                   │ into     │         │ Update state  │   │     │    │
│    │                   │ tool plan│         │ Append trace  │   │     │    │
│    │                   └──────────┘         └──────┬───────┘   │     │    │
│    │                                               │           │     │    │
│    │                                      ┌────────▼────────┐  │     │    │
│    │                                      │ should_continue  │  │     │    │
│    │                                      │ (conditional     │  │     │    │
│    │                                      │  edge router)    │  │     │    │
│    │                                      └───┬─────────┬───┘  │     │    │
│    │                                          │         │      │     │    │
│    │                                steps     │         │  more│     │    │
│    │                              remaining?  │         │ steps│     │    │
│    │                                          │         └──────┘     │    │
│    │                                    ┌─────▼─────┐               │    │
│    │                                    │SYNTHESIZER │               │    │
│    │                                    │            │               │    │
│    │                                    │ Merge all  │               │    │
│    │                                    │ results    │               │    │
│    │                                    └─────┬─────┘               │    │
│    │                                          │                      │    │
│    │                                    ┌─────▼─────┐               │    │
│    │                                    │    END     │               │    │
│    │                                    └───────────┘               │    │
│    └───────────────────────────────────────────────────────────────────┘    │
│                                │                                            │
│                                ▼                                            │
│    ┌───────────────────────────────────────────────────────────────────┐    │
│    │                      TOOL REGISTRY (8 tools)                      │    │
│    │                                                                   │    │
│    │  📋 Summarize        ❓ Q&A              ✉️ Email Draft           │    │
│    │  (BART-CNN)          (RoBERTa-squad2)    (Template Engine)       │    │
│    │                                                                   │    │
│    │  🔍 Entities          ⚠️ Risk Classify    ✅ Checklist            │    │
│    │  (spaCy NER)          (BART-MNLI)         (spaCy + heuristics)   │    │
│    │                                                                   │    │
│    │  📊 Data Analysis     📑 Sections                                 │    │
│    │  (CSV parser)         (Regex + heuristics)                       │    │
│    └───────────────────────────────────────────────────────────────────┘    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### LangGraph Concepts Used

| Concept | Implementation |
|---|---|
| `StateGraph` | Typed `AgentState` with document text, plan, results, trace |
| `add_node` | 3 nodes: planner, executor, synthesizer |
| `add_edge` | START→planner, planner→executor, synthesizer→END |
| `add_conditional_edges` | executor → (more steps? → executor) OR (done? → synthesizer) |
| Annotated reducer | `trace` field uses append reducer to accumulate across nodes |
| `stream(mode="updates")` | Real-time streaming of node outputs to Gradio UI |

### MCP Concepts Used

| Concept | Implementation |
|---|---|
| `@mcp.tool()` | 8 tools registered with full docstrings (auto-schema) |
| `@mcp.resource()` | `autoflow://capabilities` — lists all tools and workflows |
| `@mcp.prompt()` | `full_analysis`, `contract_review` — reusable workflow templates |
| Transport | stdio (Claude Desktop/Cursor) or SSE (remote clients) |

---

## 📁 Project Structure

```
autoflow-ai/
├── app.py              # Gradio UI + LangGraph streaming runner
├── graph_agent.py      # LangGraph StateGraph (planner → executor ⟲ → synthesizer)
├── tools.py            # 8 AI tools with lazy-loaded models
├── mcp_server.py       # MCP server exposing tools via FastMCP
├── requirements.txt    # Dependencies
└── README.md           # This file
```

---

## 🚀 Setup (Local with Cursor)

### 1. Clone & Open

```bash
git clone https://github.com/YOUR_USERNAME/autoflow-ai.git
cd autoflow-ai
```

### 2. Create Environment (Python 3.11 required!)

```bash
# macOS
brew install python@3.11
/opt/homebrew/opt/python@3.11/bin/python3.11 -m venv venv
source venv/bin/activate

# Windows
py -3.11 -m venv venv
venv\Scripts\activate
```

### 3. Install

```bash
pip install -r requirements.txt
```

### 4. Run the Web App

```bash
python app.py
# → http://localhost:7860
```

### 5. Run the MCP Server (separate terminal)

```bash
# For Claude Desktop / Cursor (stdio transport)
python mcp_server.py

# For remote / web clients (SSE transport)
python mcp_server.py --transport sse
```

---

## 🔌 Connect MCP to Claude Desktop

Add this to your `claude_desktop_config.json`:

**macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
**Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "autoflow-ai": {
      "command": "python",
      "args": ["/full/path/to/autoflow-ai/mcp_server.py"]
    }
  }
}
```

Restart Claude Desktop. You'll see the AutoFlow AI tools available in the tool picker.

---

## 🔌 Connect MCP to Cursor

In Cursor, go to **Settings → MCP Servers → Add Server**:

```json
{
  "name": "autoflow-ai",
  "command": "python",
  "args": ["/full/path/to/autoflow-ai/mcp_server.py"]
}
```

---

## ☁️ Deploy to Hugging Face Spaces

1. Go to [huggingface.co/spaces](https://huggingface.co/spaces) → **Create new Space**
2. Select **Gradio** SDK, **CPU Basic (Free)** hardware
3. Upload: `app.py`, `graph_agent.py`, `tools.py`, `mcp_server.py`, `requirements.txt`
4. Auto-builds in ~5 minutes (first launch downloads 3 models)

> **Note:** The MCP server runs separately from the Gradio app. On HF Spaces, only the Gradio dashboard deploys. Run the MCP server locally for Claude Desktop / Cursor integration.

---

## 📌 Resume Bullet Points

- **Architected an autonomous AI agent** using LangGraph `StateGraph` with conditional edge routing, implementing the ReAct (Reason + Act) pattern with typed state, append reducers, and a planner → executor ⟲ → synthesizer graph topology
- **Built a Model Context Protocol (MCP) server** using FastMCP that exposes 8 NLP tools, resources, and prompt templates over stdio/SSE transport, enabling integration with Claude Desktop, Cursor, and any MCP-compatible client
- **Orchestrated multi-model inference pipelines** chaining BART-CNN (summarization), RoBERTa-squad2 (extractive QA), BART-MNLI (zero-shot risk classification), and spaCy NER with inter-step context passing and lazy-loaded model singletons
- **Engineered a real-time execution dashboard** using Gradio with LangGraph's streaming API (`stream_mode="updates"`), rendering the agent's planning, reasoning chain, and tool outputs as they execute
- **Deployed a dual-interface system** — web dashboard on Hugging Face Spaces for end users + MCP server for AI-native integration — with zero API keys using fully open-source models

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Agent Framework | LangGraph (StateGraph, conditional edges, streaming) |
| Tool Protocol | MCP via FastMCP (tools, resources, prompts) |
| Summarization | facebook/bart-large-cnn |
| Question Answering | deepset/roberta-base-squad2 |
| Zero-shot Classification | facebook/bart-large-mnli |
| Named Entity Recognition | spaCy en_core_web_sm |
| Web UI | Gradio 4.x |
| Document Processing | PyPDF2 |
| Runtime | Python 3.11, PyTorch |

---

## 📄 License

MIT License — free for personal and commercial use.
