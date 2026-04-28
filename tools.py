"""
AutoFlow AI v2 — Tool Registry
================================
Each tool is a standalone function the LangGraph agent and MCP server
can both invoke. Models are lazy-loaded singletons for performance.
"""

import re
import csv
import io
from collections import Counter
from typing import Any

# ── Lazy-loaded model singletons ──────────────────────────────────────────

_cache: dict[str, Any] = {}


def _summarizer():
    if "s" not in _cache:
        from transformers import BartTokenizer, BartForConditionalGeneration

        model_name = "sshleifer/distilbart-cnn-12-6"
        _cache["s_tok"] = BartTokenizer.from_pretrained(model_name)
        _cache["s_mod"] = BartForConditionalGeneration.from_pretrained(model_name)
        _cache["s"] = True
    return _cache["s_tok"], _cache["s_mod"]


def _qa():
    if "q" not in _cache:
        from transformers import pipeline
        # MiniLM is 6x smaller than RoBERTa-base, still accurate
        _cache["q"] = pipeline(
            "question-answering",
            model="deepset/minilm-uncased-squad2",
            device=-1,
        )
    return _cache["q"]


def _classifier():
    if "c" not in _cache:
        from transformers import pipeline
        # distilbart-mnli — half the size of bart-large-mnli
        _cache["c"] = pipeline(
            "zero-shot-classification",
            model="valhalla/distilbart-mnli-12-6",
            device=-1,
        )
    return _cache["c"]


def _nlp():
    if "n" not in _cache:
        import spacy
        try:
            _cache["n"] = spacy.load("en_core_web_sm")
        except OSError:
            from spacy.cli import download
            download("en_core_web_sm")
            _cache["n"] = spacy.load("en_core_web_sm")
    return _cache["n"]


# ── Helper ────────────────────────────────────────────────────────────────

def _chunk(text: str, max_words: int = 600) -> list[str]:
    words = text.split()
    return [
        " ".join(words[i : i + max_words])
        for i in range(0, len(words), max_words)
        if len(" ".join(words[i : i + max_words]).strip()) > 40
    ] or [text]


# ── Tool implementations ─────────────────────────────────────────────────

def summarize_document(text: str) -> str:
    """Generate an abstractive summary of the document text."""
    if len(text.strip()) < 50:
        return "Document too short to summarize."

    import torch

    tokenizer, model = _summarizer()
    chunks = _chunk(text)
    parts = []

    for c in chunks[:8]:
        try:
            inputs = tokenizer(c, return_tensors="pt", max_length=1024, truncation=True)
            with torch.no_grad():
                summary_ids = model.generate(
                    inputs["input_ids"],
                    max_length=150,
                    min_length=40,
                    num_beams=4,
                    length_penalty=2.0,
                )
            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            parts.append(summary)
        except Exception as e:
            parts.append(f"[chunk error: {e}]")

    combined = " ".join(parts)

    # Consolidation pass for multi-chunk docs
    if len(chunks) > 1 and len(combined.split()) > 200:
        try:
            inputs = tokenizer(combined, return_tensors="pt", max_length=1024, truncation=True)
            with torch.no_grad():
                summary_ids = model.generate(
                    inputs["input_ids"],
                    max_length=200,
                    min_length=60,
                    num_beams=4,
                    length_penalty=2.0,
                )
            combined = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        except Exception:
            pass

    return combined


def extract_entities(text: str) -> str:
    """Extract named entities (people, orgs, dates, locations) using spaCy NER."""
    doc = _nlp()(text[:80000])
    emap: dict[str, list[str]] = {}
    for ent in doc.ents:
        emap.setdefault(ent.label_, []).append(ent.text.strip())

    if not emap:
        return "No named entities found."

    icons = {
        "PERSON": "👤", "ORG": "🏢", "GPE": "🌍", "DATE": "📅",
        "MONEY": "💰", "PRODUCT": "📦", "EVENT": "🎯", "LAW": "⚖️",
    }
    lines = []
    for label, ents in sorted(emap.items()):
        top = Counter(ents).most_common(8)
        icon = icons.get(label, "🏷️")
        items = ", ".join(f"{n} ({c})" for n, c in top)
        lines.append(f"{icon} **{label}**: {items}")
    return "\n".join(lines)


def classify_risk(text: str) -> str:
    """Classify document paragraphs by risk level using zero-shot classification."""
    clf = _classifier()
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 60][:15]
    labels = ["high risk", "medium risk", "low risk", "no risk"]
    flagged = []

    for para in paragraphs:
        try:
            r = clf(para[:500], labels)
            if r["labels"][0] in ("high risk", "medium risk") and r["scores"][0] > 0.4:
                flagged.append({
                    "text": para[:200] + ("..." if len(para) > 200 else ""),
                    "risk": r["labels"][0],
                    "score": f"{r['scores'][0]:.0%}",
                })
        except Exception:
            continue

    if not flagged:
        return "✅ No high-risk or medium-risk clauses detected."
    lines = [f"⚠️ **{len(flagged)} risky section(s) found:**\n"]
    for i, f in enumerate(flagged, 1):
        lines.append(f"**{i}. [{f['risk'].upper()}]** ({f['score']})\n> {f['text']}\n")
    return "\n".join(lines)


def answer_question(text: str, question: str) -> str:
    """Answer a specific question about the document using extractive QA."""
    if not text or not question:
        return "Provide both document text and a question."
    qa = _qa()
    chunks = _chunk(text, max_words=400)
    best, score = "", 0.0
    for c in chunks[:10]:
        try:
            r = qa(question=question, context=c)
            if r["score"] > score:
                score = r["score"]
                best = r["answer"]
        except Exception:
            continue
    if score < 0.01:
        return "Could not find a confident answer in the document."
    conf = "High" if score > 0.7 else "Medium" if score > 0.3 else "Low"
    return f"{best}  (Confidence: {conf}, {score:.0%})"


def analyze_data(text: str) -> str:
    """Parse CSV data and compute statistics, top items, and trends."""
    try:
        rows = list(csv.DictReader(io.StringIO(text)))
    except Exception:
        return "Could not parse as CSV."
    if not rows:
        return "No data rows found."

    headers = list(rows[0].keys())

    # Identify numeric vs categorical columns
    num_cols = []
    cat_cols = []
    for h in headers:
        sample_vals = [r.get(h, "").strip() for r in rows[:50] if r.get(h, "").strip()]
        if not sample_vals:
            continue
        numeric_count = 0
        for v in sample_vals:
            try:
                float(v.replace(",", "").replace("$", ""))
                numeric_count += 1
            except (ValueError, AttributeError):
                pass
        if numeric_count > len(sample_vals) * 0.8:
            num_cols.append(h)
        else:
            cat_cols.append(h)

    lines = [
        f"## 📊 Dataset Overview\n",
        f"**Rows:** {len(rows):,}  |  **Columns:** {len(headers)}",
        f"**Numeric columns:** {', '.join(num_cols) if num_cols else 'None'}",
        f"**Categorical columns:** {', '.join(cat_cols) if cat_cols else 'None'}",
        "",
    ]

    # ── Numeric column statistics ──
    if num_cols:
        lines.append("## 📈 Numeric Column Statistics\n")
        for col in num_cols[:6]:
            vals = []
            for r in rows:
                try:
                    vals.append(float(r[col].replace(",", "").replace("$", "")))
                except (ValueError, AttributeError):
                    pass
            if vals:
                vals_sorted = sorted(vals)
                n = len(vals)
                median = vals_sorted[n // 2] if n % 2 else (vals_sorted[n//2 - 1] + vals_sorted[n//2]) / 2
                lines.append(f"**{col}:**")
                lines.append(
                    f"  Min: {min(vals):,.2f}  |  Max: {max(vals):,.2f}  |  "
                    f"Mean: {sum(vals)/n:,.2f}  |  Median: {median:,.2f}  |  "
                    f"Total: {sum(vals):,.2f}"
                )
                lines.append("")

    # ── Categorical column breakdowns ──
    if cat_cols:
        lines.append("## 🏷️ Categorical Column Breakdown\n")
        for col in cat_cols[:5]:
            vals = [r.get(col, "").strip() for r in rows if r.get(col, "").strip()]
            if vals:
                counter = Counter(vals)
                total = len(vals)
                top_items = counter.most_common(8)
                lines.append(f"**{col}** ({len(counter)} unique values):")
                for val, count in top_items:
                    pct = count / total * 100
                    lines.append(f"  {val}: {count:,} ({pct:.1f}%)")
                if len(counter) > 8:
                    lines.append(f"  ...and {len(counter) - 8} more")
                lines.append("")

    # ── Top 5 by first numeric column ──
    if num_cols:
        sort_col = num_cols[-1] if "price" in [c.lower() for c in num_cols] else num_cols[0]
        # Prefer 'price' column if it exists
        for c in num_cols:
            if "price" in c.lower():
                sort_col = c
                break

        lines.append(f"## 🏆 Top 5 by {sort_col}\n")
        try:
            sorted_rows = sorted(
                rows,
                key=lambda r: float(r.get(sort_col, "0").replace(",", "").replace("$", "")),
                reverse=True,
            )
            display_cols = [h for h in headers if h in cat_cols[:2] + [sort_col]][:4]
            if sort_col not in display_cols:
                display_cols.append(sort_col)
            for i, r in enumerate(sorted_rows[:5], 1):
                preview = " | ".join(f"{h}: {r.get(h, 'N/A')}" for h in display_cols)
                lines.append(f"  {i}. {preview}")
        except Exception:
            pass
        lines.append("")

    # ── Bottom 5 ──
    if num_cols:
        lines.append(f"## 📉 Bottom 5 by {sort_col}\n")
        try:
            sorted_rows_asc = sorted(
                rows,
                key=lambda r: float(r.get(sort_col, "0").replace(",", "").replace("$", "")),
            )
            for i, r in enumerate(sorted_rows_asc[:5], 1):
                preview = " | ".join(f"{h}: {r.get(h, 'N/A')}" for h in display_cols)
                lines.append(f"  {i}. {preview}")
        except Exception:
            pass

    return "\n".join(lines)


def generate_checklist(text: str) -> str:
    """Extract action items and deadlines into a checklist."""
    doc = _nlp()(text[:50000])
    verbs = {"must", "shall", "should", "required", "need", "ensure", "complete",
             "submit", "review", "approve", "deliver", "provide", "deadline", "due"}
    items, seen = [], set()
    for sent in doc.sents:
        if any(v in sent.text.lower() for v in verbs):
            clean = sent.text.strip().replace("\n", " ")
            if 15 < len(clean) < 300:
                key = clean[:50].lower()
                if key not in seen:
                    seen.add(key)
                    items.append(clean)
    if not items:
        return "No actionable items detected."
    lines = [f"**✅ Action Checklist ({len(items[:20])} items)**\n"]
    for item in items[:20]:
        lines.append(f"- [ ] {item}")
    return "\n".join(lines)


def draft_email(summary: str, entities: str = "", risk: str = "", data: str = "") -> str:
    """Draft a professional email compiling analysis results."""
    parts = ["Hi,\n", "Please find below the automated analysis:\n", f"**Summary:**\n{summary}\n"]
    if entities:
        parts.append(f"**Key Entities:**\n{entities}\n")
    if data:
        parts.append(f"**Data Analysis:**\n{data}\n")
    if risk:
        parts.append(f"**Risk Assessment:**\n{risk}\n")
    parts.append("Please review and let me know if you need further analysis.\n\nBest regards")
    return "\n".join(parts)


def extract_sections(text: str) -> str:
    """Identify headings and map the document's section structure."""
    lines = text.split("\n")
    sections = []
    current, content = None, []
    for line in lines:
        s = line.strip()
        heading = (
            (len(s) < 80 and s.isupper() and len(s) > 3)
            or bool(re.match(r"^#{1,4}\s+", s))
            or bool(re.match(r"^\d+\.\s+[A-Z]", s))
            or bool(re.match(r"^(Section|Article|Chapter|Part)\s+\d+", s, re.I))
        )
        if heading:
            if current:
                sections.append({"heading": current, "words": len(" ".join(content).split())})
            current, content = s, []
        else:
            content.append(s)
    if current:
        sections.append({"heading": current, "words": len(" ".join(content).split())})
    if not sections:
        return "No distinct sections detected."
    lines_out = [f"**📑 Document Structure ({len(sections)} sections)**\n"]
    for i, sec in enumerate(sections, 1):
        lines_out.append(f"**{i}.** {sec['heading']} — _{sec['words']} words_")
    return "\n".join(lines_out)


# ── Registry (used by both LangGraph and MCP) ────────────────────────────

TOOL_REGISTRY = {
    "summarize": {
        "fn": lambda text, **kw: summarize_document(text),
        "name": "Summarize Document",
        "desc": "Generate an abstractive summary",
        "icon": "📋",
    },
    "extract_entities": {
        "fn": lambda text, **kw: extract_entities(text),
        "name": "Extract Entities",
        "desc": "Extract people, orgs, dates, locations via NER",
        "icon": "🔍",
    },
    "classify_risk": {
        "fn": lambda text, **kw: classify_risk(text),
        "name": "Classify Risk",
        "desc": "Zero-shot risk classification per paragraph",
        "icon": "⚠️",
    },
    "answer_question": {
        "fn": lambda text, question="", **kw: answer_question(text, question),
        "name": "Answer Question",
        "desc": "Extractive Q&A with confidence scores",
        "icon": "❓",
    },
    "analyze_data": {
        "fn": lambda text, **kw: analyze_data(text),
        "name": "Analyze Data",
        "desc": "Parse CSV and compute statistics",
        "icon": "📊",
    },
    "generate_checklist": {
        "fn": lambda text, **kw: generate_checklist(text),
        "name": "Generate Checklist",
        "desc": "Extract action items and deadlines",
        "icon": "✅",
    },
    "draft_email": {
        "fn": lambda text, summary="", entities="", risk="", data="", **kw: draft_email(
            summary or text, entities, risk, data
        ),
        "name": "Draft Email",
        "desc": "Compile analysis into a professional email",
        "icon": "✉️",
    },
    "extract_sections": {
        "fn": lambda text, **kw: extract_sections(text),
        "name": "Extract Sections",
        "desc": "Map document headings and structure",
        "icon": "📑",
    },
}