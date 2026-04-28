"""
AutoFlow AI v2 — MCP Server
==============================
Exposes all document analysis tools via the Model Context Protocol.
Any MCP-compatible client (Claude Desktop, Cursor, VS Code Copilot)
can discover and invoke these tools.

Run with:
    python mcp_server.py                    # stdio (for Claude Desktop / Cursor)
    python mcp_server.py --transport sse    # SSE (for remote / web clients)

Connect from Claude Desktop by adding to claude_desktop_config.json:
    {
      "mcpServers": {
        "autoflow-ai": {
          "command": "python",
          "args": ["/path/to/mcp_server.py"]
        }
      }
    }
"""

import sys
from mcp.server.fastmcp import FastMCP

from tools import (
    summarize_document,
    extract_entities,
    classify_risk,
    answer_question,
    analyze_data,
    generate_checklist,
    draft_email,
    extract_sections,
)

# ── Create the MCP server ────────────────────────────────────────────────

mcp = FastMCP(
    name="AutoFlow AI",
    instructions=(
        "AutoFlow AI is an intelligent document analysis server. "
        "Upload or paste document text, then use the tools below to "
        "summarize, extract entities, classify risk, answer questions, "
        "analyze data, generate checklists, draft emails, or map "
        "document structure. Tools can be chained: run summarize first, "
        "then pass the summary to draft_email for a complete workflow."
    ),
)


# ── Register tools ───────────────────────────────────────────────────────

@mcp.tool()
def summarize(document_text: str) -> str:
    """
    Summarize a document using BART-large-CNN abstractive summarization.
    Handles long documents via chunked inference with a consolidation pass.

    Args:
        document_text: The full text of the document to summarize.

    Returns:
        A concise abstractive summary of the document.
    """
    return summarize_document(document_text)


@mcp.tool()
def entities(document_text: str) -> str:
    """
    Extract named entities from a document using spaCy NER.
    Identifies people, organizations, locations, dates, financial
    amounts, products, events, and legal references.

    Args:
        document_text: The text to extract entities from.

    Returns:
        A formatted report of entities grouped by category.
    """
    return extract_entities(document_text)


@mcp.tool()
def risk_classify(document_text: str) -> str:
    """
    Classify document paragraphs by risk level (high/medium/low)
    using zero-shot classification with BART-MNLI.
    No fine-tuning required — works on any domain.

    Args:
        document_text: The document text to scan for risky clauses.

    Returns:
        A report of flagged paragraphs with risk level and confidence.
    """
    return classify_risk(document_text)


@mcp.tool()
def question_answer(document_text: str, question: str) -> str:
    """
    Answer a natural language question about a document using
    RoBERTa-squad2 extractive QA. Returns the answer span
    with a confidence score.

    Args:
        document_text: The document to search for answers.
        question: The question to answer.

    Returns:
        The answer with confidence level (High/Medium/Low).
    """
    return answer_question(document_text, question)


@mcp.tool()
def data_analyze(csv_text: str) -> str:
    """
    Analyze CSV/tabular data — parse columns, compute statistics
    (min, max, mean, total), and identify top items.

    Args:
        csv_text: Raw CSV text with headers.

    Returns:
        A statistical analysis report with top-5 rankings.
    """
    return analyze_data(csv_text)


@mcp.tool()
def checklist(document_text: str) -> str:
    """
    Extract actionable items and deadlines from a document.
    Scans for obligation-indicating language (must, shall, required,
    deadline, due) and creates a structured checklist.

    Args:
        document_text: The document to scan for action items.

    Returns:
        A formatted checklist of obligations and deadlines.
    """
    return generate_checklist(document_text)


@mcp.tool()
def email_draft(
    summary: str,
    entities_text: str = "",
    risk_text: str = "",
    data_text: str = "",
) -> str:
    """
    Draft a professional email compiling analysis results.
    Best used after running summarize, entities, and risk_classify.

    Args:
        summary: The document summary (from the summarize tool).
        entities_text: Entity extraction output (optional).
        risk_text: Risk classification output (optional).
        data_text: Data analysis output (optional).

    Returns:
        A ready-to-send professional email.
    """
    return draft_email(summary, entities_text, risk_text, data_text)


@mcp.tool()
def sections(document_text: str) -> str:
    """
    Map a document's section structure by detecting headings,
    numbered sections, and chapter markers.

    Args:
        document_text: The document text to analyze.

    Returns:
        An ordered list of sections with word counts.
    """
    return extract_sections(document_text)


# ── MCP Resources (read-only data for LLM context) ──────────────────────

@mcp.resource("autoflow://capabilities")
def get_capabilities() -> str:
    """List all available AutoFlow AI tools and their descriptions."""
    lines = ["# AutoFlow AI — Available Tools\n"]
    from tools import TOOL_REGISTRY
    for name, info in TOOL_REGISTRY.items():
        lines.append(f"- **{info['icon']} {info['name']}** (`{name}`): {info['desc']}")
    lines.append("\n## Recommended Workflows")
    lines.append("- **Full Analysis**: sections → summarize → entities → risk → checklist")
    lines.append("- **Contract Review**: sections → summarize → entities → risk → checklist → email")
    lines.append("- **Data Report**: data_analyze → summarize → email")
    lines.append("- **Quick Summary**: summarize → entities")
    return "\n".join(lines)


# ── MCP Prompts (reusable templates) ─────────────────────────────────────

@mcp.prompt()
def full_analysis(document_text: str) -> str:
    """Run a full analysis workflow on a document."""
    return (
        f"Please analyze this document step by step:\n\n"
        f"1. Use the `sections` tool to map the structure\n"
        f"2. Use `summarize` to get a summary\n"
        f"3. Use `entities` to extract named entities\n"
        f"4. Use `risk_classify` to flag risky clauses\n"
        f"5. Use `checklist` to extract action items\n\n"
        f"Document:\n{document_text[:3000]}"
    )


@mcp.prompt()
def contract_review(document_text: str) -> str:
    """Review a contract end-to-end and draft a summary email."""
    return (
        f"Please review this contract:\n\n"
        f"1. Map sections with `sections`\n"
        f"2. Summarize key terms with `summarize`\n"
        f"3. Extract parties and dates with `entities`\n"
        f"4. Flag risky clauses with `risk_classify`\n"
        f"5. Extract obligations with `checklist`\n"
        f"6. Draft a summary email with `email_draft`\n\n"
        f"Contract:\n{document_text[:3000]}"
    )


# ══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    transport = "stdio"
    if "--transport" in sys.argv:
        idx = sys.argv.index("--transport")
        if idx + 1 < len(sys.argv):
            transport = sys.argv[idx + 1]

    print(f"🚀 AutoFlow AI MCP Server starting ({transport} transport)...")
    mcp.run(transport=transport)
