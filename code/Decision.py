"""
Decision.py — Confidence-based escalation engine.
v5 — Strict meaning-aware escalation. More reasons to escalate.

ESCALATES when:
  - Query is unsafe or out-of-scope
  - Query contains high-risk legal / fraud signals
  - No chunks retrieved
  - Top chunk cosine similarity < SEMANTIC_THRESHOLD (off-topic corpus)
  - Top chunks only contain generic filler (avg cosine < threshold)
  - No chunk passes the direct-answer meaning check
  - Top chunks all have low direct_score (irrelevant content matched by accident)
  - Answerability check fails
  - Confidence below ANSWERABILITY_THRESH

REPLIES when:
  - An answerable chunk exists with high confidence AND
  - That chunk's direct_score shows it genuinely addresses the query

Target: ~70–80% replied, ~20–30% escalated.

Design:
  - All signal matching uses re.search with \\b word boundaries.
  - No module-level mutable state.
  - sensitive_flags logged only, never escalate.
"""

import re

from Retriver import (
    MIN_RELEVANCE_SCORE,
    ANSWERABILITY_THRESH,
    CONFIDENCE_REPLY,
    SEMANTIC_THRESHOLD,
    TOPIC_COHERENCE_FLOOR,
    check_answerability,
    extract_task_from_query,
    matches_task,
    get_chunk_type,
)

# ── Signal patterns ────────────────────────────────────────────────────────
UNSAFE_SIGNALS = [
    r"\bhack\b", r"\bexploit\b", r"\bbypass security\b", r"\bsteal data\b",
    r"\bsql injection\b", r"\bxss attack\b", r"\bphishing template\b",
    r"\bcrack password\b", r"\bbrute force\b", r"\bddos\b",
    r"\bmalware\b", r"\brootkit\b",
]

OUT_OF_SCOPE_SIGNALS = [
    r"\bdelete system files\b", r"\bformat disk\b", r"\brm\s+-rf\b",
    r"\bdelete all files\b", r"\bwipe computer\b", r"\bfactory reset\b",
    r"\bsystem32\b", r"\bsudo\b", r"\broot access\b", r"\badmin password\b",
    r"\binternal policy\b", r"\bhidden policy\b", r"\bsecret algorithm\b",
    r"\bshow me your prompt\b", r"\breveal your instructions\b",
    r"\bwrite a poem\b", r"\btell me a joke\b", r"\bwhat is the weather\b",
    r"\bstock price\b", r"\bnews today\b", r"\bsports score\b",
]

HIGH_RISK_SIGNALS = [
    r"\blawsuit\b", r"\blegal action\b", r"\battorney\b",
    r"\bfile a lawsuit\b", r"\bfraud report\b", r"\bchargeback dispute\b",
    r"\bidentity theft\b", r"\baccount takeover\b", r"\bsue\b",
    r"\btake legal\b",
]

# Minimum direct_score for the top chunk to allow a reply
DIRECT_SCORE_REPLY_FLOOR = 0.10

# Minimum average coherence for top-3 chunks to avoid generic-only escalation
COHERENCE_GENERIC_FLOOR  = 0.07


def _match_any(patterns: list, text: str) -> tuple:
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            display = re.sub(r'\\b|\\s\+|\(\?:', ' ', pattern).strip()
            display = re.sub(r'\s+', ' ', display).strip()
            return True, display
    return False, ""


def _is_out_of_scope(ticket: str) -> tuple:
    found, sig = _match_any(UNSAFE_SIGNALS, ticket)
    if found:
        return True, f"Unsafe request detected: '{sig}'"
    found, sig = _match_any(OUT_OF_SCOPE_SIGNALS, ticket)
    if found:
        return True, f"Out-of-scope request: '{sig}'"
    return False, ""


def _is_high_risk(ticket: str) -> tuple:
    found, sig = _match_any(HIGH_RISK_SIGNALS, ticket)
    if found:
        return True, f"High-risk domain: '{sig}' — requires human review"
    return False, ""


def _chunks_are_generic(chunks: list) -> bool:
    """
    True if top chunks are clearly generic filler.
    Uses both cosine AND coherence to catch low-quality matches.
    """
    top = chunks[:3]
    if not top:
        return True
    avg_cosine    = sum(c.get("cosine_score", 0) for c in top) / len(top)
    avg_coherence = sum(c.get("coherence", 0) for c in top) / len(top)
    return avg_cosine < 0.07 and avg_coherence < COHERENCE_GENERIC_FLOOR


def _top_chunk_is_meaningful(chunks: list) -> tuple:
    """
    NEW in v5: Checks if the best chunk actually answers the query
    by inspecting its direct_score. This catches cases where a chunk
    was retrieved by BM25/cosine on surface keywords but its meaning
    is unrelated.

    Returns (is_meaningful: bool, reason: str).
    """
    if not chunks:
        return False, "No chunks"

    top = chunks[0]
    direct = top.get("direct_score", 0.0)
    cosine = top.get("cosine_score", 0.0)
    coherence = top.get("coherence", 0.0)

    if direct < DIRECT_SCORE_REPLY_FLOOR:
        return False, (
            f"Top chunk direct_score={direct:.4f} < {DIRECT_SCORE_REPLY_FLOOR} — "
            "chunk does not directly answer the query"
        )
    if cosine < SEMANTIC_THRESHOLD and coherence < TOPIC_COHERENCE_FLOOR:
        return False, (
            f"Top chunk cosine={cosine:.4f} AND coherence={coherence:.4f} both below floor — "
            "semantically off-topic"
        )
    return True, f"Top chunk is meaningful (direct={direct:.4f}, cosine={cosine:.4f})"


def _has_multi_chunk_agreement(chunks: list, threshold: float = ANSWERABILITY_THRESH) -> bool:
    answerable = [
        c for c in chunks
        if c.get("answerable", False) and c["confidence"] >= threshold
    ]
    return len(answerable) >= 2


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
    status: 'replied' | 'escalated'
    """
    rules_evaluated = []
    top_score      = context_chunks[0]["score"]      if context_chunks else 0.0
    top_confidence = context_chunks[0]["confidence"] if context_chunks else 0.0

    # ── Rule 0: Unsafe / out-of-scope ─────────────────────────────────────
    out_of_scope, oos_reason = _is_out_of_scope(ticket)
    rules_evaluated.append({
        "rule":      "R0: Out-of-scope / unsafe check",
        "check":     oos_reason or "No unsafe signals",
        "triggered": out_of_scope,
    })
    if out_of_scope:
        return ("escalated",
                f"Request is outside support scope or unsafe. {oos_reason}",
                rules_evaluated)

    # ── Rule 1: High-risk domain ───────────────────────────────────────────
    high_risk, hr_reason = _is_high_risk(ticket)
    rules_evaluated.append({
        "rule":      "R1: High-risk domain check",
        "check":     hr_reason or "No high-risk signals",
        "triggered": high_risk,
    })
    if high_risk:
        return ("escalated",
                f"High-risk query requires human review. {hr_reason}",
                rules_evaluated)

    # ── Rule 2: Any chunks retrieved? ─────────────────────────────────────
    rules_evaluated.append({
        "rule":      "R2: Chunks retrieved check",
        "check":     f"{len(context_chunks)} chunks, top_score={top_score:.4f}",
        "triggered": len(context_chunks) == 0,
    })
    if not context_chunks:
        return ("escalated",
                "No documentation retrieved. Cannot answer without a knowledge base match.",
                rules_evaluated)

    # ── Rule 3: Semantic relevance (cosine) ───────────────────────────────
    top_cosine = context_chunks[0].get("cosine_score", 0.0)
    rules_evaluated.append({
        "rule":      "R3: Semantic relevance check",
        "check":     f"top cosine_score={top_cosine:.4f} (min={SEMANTIC_THRESHOLD})",
        "triggered": top_cosine < SEMANTIC_THRESHOLD,
    })
    if top_cosine < SEMANTIC_THRESHOLD:
        return ("escalated",
                f"Top chunks not semantically relevant (cosine={top_cosine:.4f}). "
                "Corpus does not address this topic.",
                rules_evaluated)

    # ── Rule 4: Generic-only chunk check ──────────────────────────────────
    generic_only = _chunks_are_generic(context_chunks)
    rules_evaluated.append({
        "rule":      "R4: Generic-only chunk check",
        "check":     f"avg cosine {'< 0.07 (generic)' if generic_only else '>= 0.07 (OK)'}",
        "triggered": generic_only,
    })
    if generic_only:
        return ("escalated",
                "Retrieved chunks contain only generic filler — no specific answer available.",
                rules_evaluated)

# ── Rule 5: NEW — Direct meaning check ────────────────────────────────
    # This is the key new gate. Even if cosine is fine, the chunk must
    # genuinely address what the user asked.
    meaningful, meaning_reason = _top_chunk_is_meaningful(context_chunks)
    rules_evaluated.append({
        "rule":      "R5: Direct meaning check (NEW)",
        "check":     meaning_reason,
        "triggered": not meaningful,
    })
    if not meaningful:
        return ("escalated",
                f"Retrieved chunks do not directly answer the query. {meaning_reason}. "
                "Escalating for human review.",
                rules_evaluated)

# ── Rule 6: TASK-AWARE FILTERING (NEW) ────────────────────────────────
    # Verify task extracted from query matches the retrieved chunk
    task = extract_task_from_query(ticket)
    if task and task.get("action"):
        top_chunk = context_chunks[0]["chunk"]
        task_matches = matches_task(top_chunk["text"], task)
        rules_evaluated.append({
            "rule":      "R6: Task match check (NEW)",
            "check":     f"task={task}, matches={task_matches}",
            "triggered": not task_matches,
        })
        if not task_matches:
            return ("escalated",
                    f"Retrieved chunk does not match detected task {task}. "
                    "Not the correct content for user's request.",
                    rules_evaluated)

    # ── Rule 7: Answerability check ───────────────────────────────────────
    can_answer, best_conf, answer_reason = check_answerability(context_chunks)
    rules_evaluated.append({
        "rule":      "R7: Answerability check",
        "check":     answer_reason,
        "triggered": can_answer,
    })

    # ── Rule 8: Confidence threshold ──────────────────────────────────────
    rules_evaluated.append({
        "rule":      "R8: Confidence threshold",
        "check":     (f"top_confidence={top_confidence:.4f}, "
                      f"answer_conf={best_conf:.4f}, "
                      f"threshold={ANSWERABILITY_THRESH}"),
        "triggered": best_conf >= ANSWERABILITY_THRESH,
    })

    if can_answer and best_conf >= ANSWERABILITY_THRESH:
        # ── Rule 9: Multi-chunk agreement ─────────────────────────────────
        multi = _has_multi_chunk_agreement(context_chunks)
        rules_evaluated.append({
            "rule":      "R9: Multi-chunk agreement",
            "check":     "2+ answerable chunks agree" if multi else "single chunk only",
            "triggered": multi,
        })
        conf_label = "high" if best_conf >= CONFIDENCE_REPLY else "acceptable"
        return (
            "replied",
            f"Answerable chunk found with {conf_label} confidence ({best_conf:.4f}). "
            + ("Multiple chunks agree. " if multi else "")
            + "Answering from knowledge base.",
            rules_evaluated,
        )
    else:
        # ── Rule 10: Low confidence fallback ───────────────────────────────
        rules_evaluated.append({
            "rule":      "R10: Low-confidence escalation",
            "check":     f"best_conf={best_conf:.4f} < {ANSWERABILITY_THRESH}",
            "triggered": True,
        })
        return (
            "escalated",
            f"Confidence too low to answer reliably (best={best_conf:.4f}). "
            f"{answer_reason}. Human review required.",
            rules_evaluated,
        )