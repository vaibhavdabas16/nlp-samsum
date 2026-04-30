"""Build QA-style structured summarization context from NLP outputs.

Design goals:
  - Include ONLY the four high-signal questions (characters, events, conflict, outcome).
  - Answers must be clean natural language — no "evidence:" fragments.
  - Replace "Not detected" with domain-appropriate fallbacks.
  - Keep each answer ≤ 2 lines so PEGASUS context stays short and focused.
"""

from __future__ import annotations

from typing import Any

from qa_decomposition import QA_QUESTIONS
from utils import clean_text, safe_list


# Human-friendly fallback labels (instead of the generic "Not detected")
_FALLBACK = {
    "Who are the main characters?": "Not identified",
    "What are the key events?": "No key events identified",
    "What is the main conflict or problem?": "No clear conflict",
    "What is the final outcome?": "No clear outcome",
}


def build_context(sentences: list[str], qa_info: dict[str, Any]) -> str:
    """Create a readable QA-style context block for PEGASUS.

    Output format::

        Important Sentences:
        - ...

        Question-Answer Context:

        Q: Who are the main characters?
        A: Hannah, Amanda, Betty, Larry

        Q: What are the key events?
        A: Hannah asks for Betty's number; Amanda cannot find it; ...

        Q: What is the main conflict or problem?
        A: Hannah cannot get Betty's number

        Q: What is the final outcome?
        A: Hannah agrees to contact Larry
    """
    lines: list[str] = ["Important Sentences:"]
    important_sentences = _unique_strings(sentences)
    if important_sentences:
        lines.extend(f"- {sentence}" for sentence in important_sentences)
    else:
        lines.append("- No salient sentences detected")

    lines.append("")
    lines.append("Question-Answer Context:")

    for question in _ordered_questions(qa_info):
        answer = _format_answer(question, qa_info.get(question))
        lines.append("")
        lines.append(f"Q: {question}")
        lines.append(f"A: {answer}")

    return "\n".join(lines).strip()


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ordered_questions(qa_info: dict[str, Any]) -> list[str]:
    """Return only the canonical four questions (in canonical order)."""
    # Strict subset: we only emit questions from QA_QUESTIONS
    return [q for q in QA_QUESTIONS if q in qa_info]


def _format_answer(question: str, value: Any) -> str:
    """Convert a raw QA value into a concise, clean answer string."""
    fallback = _FALLBACK.get(question, "No information")

    if isinstance(value, str):
        cleaned = clean_text(value)
        # Reject empty, the old generic "Not detected", and very short noise
        if not cleaned or cleaned.lower() in {"not detected", "n/a", "none", ""}:
            return fallback
        return cleaned

    if isinstance(value, list | tuple):
        values = _unique_strings(list(value))
        return "; ".join(values) if values else fallback

    if value is None:
        return fallback

    cleaned = clean_text(str(value))
    return cleaned if cleaned else fallback


def _unique_strings(values: Any) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in safe_list(values):
        cleaned = clean_text(str(value))
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique
