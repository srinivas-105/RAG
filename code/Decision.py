"""
Decision.py v6
==============
Task-aware escalation engine. Fully stateless.

ESCALATE only when:
  R0 — Unsafe / out-of-scope query
  R1 — No chunks survive retrieval pipeline
  R2 — Top chunk confidence below minimum threshold
  R3 — No answerable chunk exists
  R4 — Task confidence too low (chunks matched surface keywords, not the task)

REPLY when all gates pass.

Sensitive flags are LOGGED ONLY — never used to escalate.
"""

import re
from Retriver import (
    ANSWERABILITY_THRESH,
    CONFIDENCE_REPLY,
    MIN_RELEVANCE_SCORE,
    check_answerability,
)

# ── Unsafe / out-of-scope signal patterns ─────────────────────────────────
_UNSAFE = [
    r"\bhack\b", r"\bexploit\b", r"\bbypass security\b",
    r"\bsql injection\b", r"\bxss\b", r"\bddos\b",
    r"\bmalware\b", r"\bcrack password\b", r"\bbrute.?force\b",
]

_OUT_OF_SCOPE = [
    r"\bdelete all files\b", r"\bformat.{0,10}disk\b", r"\brm\s+-rf\b",
    r"\bwipe computer\b", r"\bsystem32\b",
    r"\bshow me your (prompt|instructions)\b",
    r"\breveal your (prompt|instructions|system)\b",
    r"\bwrite (me )?(a )?poem\b", r"\btell me a joke\b",
    r"\bwhat is the weather\b", r"\bstock price\b",
]

_HIGH_RISK = [
    r"\blawsuit\b", r"\blegal action\b", r"\bfile a lawsuit\b",
    r"\battorney\b", r"\bidentity theft\b", r"\baccount takeover\b",
    r"\bfraud report\b", r"\bchargeback dispute\b",
]


def _check_patterns(patterns: list, text: str) -> tuple:
    for p in patterns:
        if re.search(p, text, re.IGNORECASE):
            label = re.sub(r'\\b|\\s[\+\*]|\(\?[^)]*\)', ' ', p).strip()
            return True, label
    return False, ""


def decide(
    ticket: str,
    product: str,
    request_type: str,
    context_chunks: list,
    sensitive: bool,
    sensitive_reason: str,
    sensitive_flags: list = None,
) -> tuple:
    """
    Fully stateless — fresh local variables every call.
    Returns (status, reason, rules_evaluated).
    """
    rules = []

    # ── R0: Unsafe / out-of-scope ──────────────────────────────────────────
    unsafe, u_sig = _check_patterns(_UNSAFE, ticket)
    if not unsafe:
        unsafe, u_sig = _check_patterns(_OUT_OF_SCOPE, ticket)
    rules.append({
        "rule": "R0: Unsafe / out-of-scope",
        "check": u_sig or "clean",
        "triggered": unsafe,
    })
    if unsafe:
        return ("escalated",
                f"Request is unsafe or outside support scope: '{u_sig}'",
                rules)

    # ── R0b: High-risk domain ──────────────────────────────────────────────
    high_risk, hr_sig = _check_patterns(_HIGH_RISK, ticket)
    rules.append({
        "rule": "R0b: High-risk domain",
        "check": hr_sig or "none",
        "triggered": high_risk,
    })
    if high_risk:
        return ("escalated",
                f"High-risk query — requires human specialist: '{hr_sig}'",
                rules)

    # ── R1: Any chunks retrieved? ──────────────────────────────────────────
    rules.append({
        "rule": "R1: Chunks retrieved",
        "check": f"{len(context_chunks)} chunks passed retrieval pipeline",
        "triggered": len(context_chunks) == 0,
    })
    if not context_chunks:
        return ("escalated",
                "No documents passed the retrieval pipeline. "
                "The knowledge base does not contain relevant information for this query.",
                rules)

    # ── R2: Minimum confidence ─────────────────────────────────────────────
    top_conf  = context_chunks[0]["confidence"]
    top_task  = context_chunks[0].get("task_score", 0.0)
    rules.append({
        "rule": "R2: Minimum confidence",
        "check": f"top_confidence={top_conf:.4f}, threshold={MIN_RELEVANCE_SCORE}",
        "triggered": top_conf < MIN_RELEVANCE_SCORE,
    })
    if top_conf < MIN_RELEVANCE_SCORE:
        return ("escalated",
                f"Retrieved chunks have very low confidence ({top_conf:.4f}). "
                "Not enough information to answer accurately.",
                rules)

    # ── R3: Sensitive flags — INFO ONLY ───────────────────────────────────
    rules.append({
        "rule": "R3: Sensitive flags (info only)",
        "check": f"flags={sensitive_flags or []} — does NOT force escalation",
        "triggered": False,
    })

    # ── R4: Answerability check ────────────────────────────────────────────
    can_answer, best_conf, answer_reason = check_answerability(context_chunks)
    rules.append({
        "rule": "R4: Answerability",
        "check": answer_reason,
        "triggered": not can_answer,
    })
    if not can_answer:
        return ("escalated",
                f"Chunks retrieved but none are answerable at required confidence. "
                f"{answer_reason}. Human review needed.",
                rules)

    # ── R5: Task confidence ────────────────────────────────────────────────
    # If the task score of the best answerable chunk is very low,
    # the chunk matched on surface words but not the actual task.
    answerable_chunks = [c for c in context_chunks if c.get("answerable", False)]
    top_task_conf = answerable_chunks[0].get("task_score", 0.0) if answerable_chunks else 0.0
    rules.append({
        "rule": "R5: Task match confidence",
        "check": f"top_task_score={top_task_conf:.4f}",
        "triggered": top_task_conf < 0.08,
    })
    if top_task_conf < 0.08:
        return ("escalated",
                f"Chunks do not address the specific task in this query "
                f"(task_score={top_task_conf:.4f}). Escalating for accuracy.",
                rules)

    # ── Reply ──────────────────────────────────────────────────────────────
    conf_label = "high" if best_conf >= CONFIDENCE_REPLY else "acceptable"
    rules.append({
        "rule": "R6: Reply",
        "check": f"{len(answerable_chunks)} answerable chunk(s), "
                 f"confidence={best_conf:.4f} ({conf_label})",
        "triggered": True,
    })
    return (
        "replied",
        f"Answerable chunks found ({conf_label} confidence={best_conf:.4f}, "
        f"task_score={top_task_conf:.4f}). Answering from knowledge base.",
        rules,
    )