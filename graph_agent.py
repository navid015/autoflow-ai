"""
AutoFlow AI v2 — LangGraph Agent
==================================
Implements the agentic workflow as a LangGraph StateGraph with:
  - Typed state flowing between nodes
  - Conditional edge routing based on the plan
  - Step-by-step execution with observable trace
  - Error handling with retry edges
"""

from __future__ import annotations

import re
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import StateGraph, START, END

from tools import TOOL_REGISTRY

# ══════════════════════════════════════════════════════════════════════════
# STATE SCHEMA
# ══════════════════════════════════════════════════════════════════════════


def _append_reducer(existing: list, new: list) -> list:
    """Reducer: append new items to the existing list."""
    return existing + new


class AgentState(TypedDict):
    """Shared state passed through every node in the graph."""
    # Inputs
    document_text: str
    instruction: str
    filename: str

    # Plan
    planned_tools: list[str]
    current_step: int

    # Accumulator (uses append reducer)
    trace: Annotated[list[dict], _append_reducer]

    # Results from each tool (keyed by tool name)
    results: dict[str, str]

    # Final output
    final_report: str
    status: str  # planning | executing | synthesizing | done | error


# ══════════════════════════════════════════════════════════════════════════
# PLANNER NODE
# ══════════════════════════════════════════════════════════════════════════

# Keyword → tool mapping
_INTENTS: dict[str, list[str]] = {
    "summarize": ["summarize"], "summary": ["summarize"], "tldr": ["summarize"],
    "overview": ["summarize"], "brief": ["summarize"],
    "entities": ["extract_entities"], "people": ["extract_entities"],
    "names": ["extract_entities"], "organizations": ["extract_entities"],
    "data": ["analyze_data"], "csv": ["analyze_data"], "statistics": ["analyze_data"],
    "top": ["analyze_data"], "revenue": ["analyze_data"], "numbers": ["analyze_data"],
    "risk": ["classify_risk"], "risky": ["classify_risk"], "compliance": ["classify_risk"],
    "flag": ["classify_risk"], "dangerous": ["classify_risk"],
    "email": ["draft_email"], "draft": ["draft_email"], "mail": ["draft_email"],
    "checklist": ["generate_checklist"], "action": ["generate_checklist"],
    "deadline": ["generate_checklist"], "todo": ["generate_checklist"],
    "obligation": ["generate_checklist"],
    "section": ["extract_sections"], "structure": ["extract_sections"],
    "outline": ["extract_sections"], "heading": ["extract_sections"],
    "question": ["answer_question"], "what": ["answer_question"],
    "how": ["answer_question"], "why": ["answer_question"],
}

_TEMPLATES: dict[str, list[str]] = {
    "full analysis": ["extract_sections", "summarize", "extract_entities", "classify_risk", "generate_checklist"],
    "complete analysis": ["extract_sections", "summarize", "extract_entities", "classify_risk", "generate_checklist"],
    "analyze everything": ["extract_sections", "summarize", "extract_entities", "classify_risk", "generate_checklist"],
    "contract review": ["extract_sections", "summarize", "extract_entities", "classify_risk", "generate_checklist", "draft_email"],
    "review this contract": ["extract_sections", "summarize", "extract_entities", "classify_risk", "generate_checklist", "draft_email"],
    "legal review": ["extract_sections", "summarize", "extract_entities", "classify_risk", "generate_checklist", "draft_email"],
    "data report": ["analyze_data", "summarize", "draft_email"],
    "research": ["extract_sections", "summarize", "extract_entities"],
    "quick summary": ["summarize", "extract_entities"],
}


def planner_node(state: AgentState) -> dict:
    """Parse the instruction into an ordered list of tools."""
    instruction = state["instruction"].lower()
    filename = state.get("filename", "").lower()
    is_csv = filename.endswith(".csv") or filename.endswith(".tsv")
    tools: list[str] = []

    # ── CSV files: override templates with data-appropriate tools ──
    if is_csv:
        # For CSV files, text-based tools (summarize, extract_sections,
        # classify_risk, generate_checklist) produce garbage output.
        # Only use tools that work with structured data.
        csv_safe_tools = {"analyze_data", "draft_email", "answer_question"}

        # Check if user asked for specific things
        for key, template in _TEMPLATES.items():
            if key in instruction:
                tools = [t for t in template if t in csv_safe_tools]
                break

        if not tools:
            seen = set()
            for kw, tool_list in _INTENTS.items():
                if kw in instruction:
                    for t in tool_list:
                        if t in csv_safe_tools and t not in seen:
                            seen.add(t)
                            tools.append(t)

        # Always include analyze_data for CSV
        if "analyze_data" not in tools:
            tools.insert(0, "analyze_data")

        # Default for CSV: just analyze the data
        if tools == ["analyze_data"] and ("email" in instruction or "report" in instruction):
            tools.append("draft_email")

    else:
        # ── Text documents: use templates and keyword matching ──
        # Check templates first
        for key, template in _TEMPLATES.items():
            if key in instruction:
                tools = template.copy()
                break

        # Fallback: keyword matching
        if not tools:
            seen = set()
            for kw, tool_list in _INTENTS.items():
                if kw in instruction:
                    for t in tool_list:
                        if t not in seen:
                            seen.add(t)
                            tools.append(t)

        # Default
        if not tools:
            tools = ["summarize", "extract_entities"]

    # Email always last
    if "draft_email" in tools:
        tools.remove("draft_email")
        tools.append("draft_email")

    # Build trace entry
    plan_desc = []
    for i, t in enumerate(tools, 1):
        info = TOOL_REGISTRY.get(t, {})
        plan_desc.append(f"{i}. {info.get('icon', '🔧')} {info.get('name', t)}: {info.get('desc', '')}")

    return {
        "planned_tools": tools,
        "current_step": 0,
        "results": {},
        "status": "executing",
        "trace": [{
            "node": "planner",
            "output": f"**Plan ({len(tools)} steps):**\n" + "\n".join(plan_desc),
            "duration": 0.0,
        }],
    }


# ══════════════════════════════════════════════════════════════════════════
# EXECUTOR NODE
# ══════════════════════════════════════════════════════════════════════════

# Reasoning templates for each tool
_THOUGHTS: dict[str, str] = {
    "summarize": "Condensing document into key points using BART-large-CNN abstractive summarization with chunked inference...",
    "extract_entities": "Running spaCy NER pipeline to identify people, organizations, dates, and locations...",
    "classify_risk": "Scanning paragraphs with BART-MNLI zero-shot classifier for risk levels (high/medium/low)...",
    "answer_question": "Searching document chunks with RoBERTa-squad2 extractive QA to find the best answer span...",
    "analyze_data": "Parsing CSV structure, identifying numeric columns, computing statistics and ranking top items...",
    "generate_checklist": "Scanning for action-oriented language (must, shall, deadline, required) via spaCy...",
    "draft_email": "Compiling all prior analysis results into a professional email template...",
    "extract_sections": "Detecting headings and section boundaries to map document structure...",
}


def executor_node(state: AgentState) -> dict:
    """Execute the current tool in the plan."""
    step = state["current_step"]
    tools = state["planned_tools"]
    text = state["document_text"]
    results = dict(state.get("results", {}))

    if step >= len(tools):
        return {"status": "synthesizing", "trace": []}

    tool_name = tools[step]
    tool_info = TOOL_REGISTRY.get(tool_name, {})
    thought = _THOUGHTS.get(tool_name, f"Executing {tool_name}...")

    start = time.time()
    try:
        # Build kwargs from accumulated results
        kwargs = {
            "text": text,
            "summary": results.get("summarize", ""),
            "entities": results.get("extract_entities", ""),
            "risk": results.get("classify_risk", ""),
            "data": results.get("analyze_data", ""),
            "question": state["instruction"],
        }
        output = tool_info["fn"](**kwargs)
        status_icon = "✅"
    except Exception as e:
        output = f"Error: {str(e)}"
        status_icon = "❌"

    duration = time.time() - start
    results[tool_name] = output

    # Truncate for trace display
    preview = output if len(output) <= 500 else output[:500] + "\n\n*...truncated...*"

    return {
        "current_step": step + 1,
        "results": results,
        "trace": [{
            "node": "executor",
            "tool": tool_name,
            "thought": thought,
            "output": preview,
            "full_output": output,
            "duration": duration,
            "icon": f"{status_icon} {tool_info.get('icon', '🔧')} {tool_info.get('name', tool_name)}",
        }],
    }


# ══════════════════════════════════════════════════════════════════════════
# SYNTHESIZER NODE
# ══════════════════════════════════════════════════════════════════════════

def synthesizer_node(state: AgentState) -> dict:
    """Merge all tool outputs into a final report."""
    results = state.get("results", {})
    parts = [f"# 🧠 AutoFlow AI — Analysis Report\n"]
    parts.append(f"**Goal:** {state['instruction']}")
    parts.append(f"**Document:** {state.get('filename', 'document')}\n")
    parts.append("---\n")

    for tool_name in state["planned_tools"]:
        info = TOOL_REGISTRY.get(tool_name, {})
        output = results.get(tool_name, "No output")
        parts.append(f"## {info.get('icon', '🔧')} {info.get('name', tool_name)}")
        parts.append(output)
        parts.append("\n---\n")

    return {
        "final_report": "\n\n".join(parts),
        "status": "done",
        "trace": [{"node": "synthesizer", "output": "Report compiled.", "duration": 0.0}],
    }


# ══════════════════════════════════════════════════════════════════════════
# ROUTING FUNCTION (conditional edge)
# ══════════════════════════════════════════════════════════════════════════

def should_continue(state: AgentState) -> str:
    """Conditional edge: decide whether to execute another tool or synthesize."""
    if state["current_step"] < len(state["planned_tools"]):
        return "executor"
    return "synthesizer"


# ══════════════════════════════════════════════════════════════════════════
# BUILD THE GRAPH
# ══════════════════════════════════════════════════════════════════════════

def build_graph() -> Any:
    """
    Construct and compile the LangGraph StateGraph.

    Graph topology:
        START → planner → executor ⟲ (loop while steps remain)
                              ↓ (when done)
                         synthesizer → END
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("synthesizer", synthesizer_node)

    # Edges
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")

    # Conditional: loop back to executor or move to synthesizer
    graph.add_conditional_edges(
        "executor",
        should_continue,
        {
            "executor": "executor",
            "synthesizer": "synthesizer",
        },
    )

    graph.add_edge("synthesizer", END)

    return graph.compile()


# Pre-compiled graph singleton
workflow = build_graph()