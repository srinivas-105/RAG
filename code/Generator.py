"""
Generator.py v7
===============
Sentence-level filtering + answer validation.

Core rules:
  1. Split every chunk into individual sentences
  2. Score each sentence against the query — keep only sentences that
     directly address the same action + object as the ticket
  3. Discard sentences about unrelated topics even if they are in a
     "good" chunk (e.g. billing sentence in a workspace chunk → discard)
  4. Validate final answer covers the query before returning
     If it does not → return empty so caller can escalate
  5. Steps: only real procedural lines, validated, no generics
  6. Output: 2-3 sentences max, no noise, no mixed content
"""

import re
from Retriver import is_valid_step

# ── Tunables ──────────────────────────────────────────────────────────────
_GEN_TASK_FLOOR        = 0.08   # chunk must have task_score >= this to enter gen
_SENTENCE_MIN_OVERLAP  = 2      # sentence must share >= N words with query
_ANSWER_VALID_FLOOR    = 1      # final answer must contain >= N query words

# ── Generic boilerplate — never output these ──────────────────────────────
_BLOCKLIST = [
    r"^log in to your .{3,40} account\.?$",
    r"^navigate to the (relevant|settings|help|account) section",
    r"^review the (help center|faq|documentation)",
    r"^if (unresolved|the issue persists|this doesn.t help)",
    r"^provide your account details",
    r"^contact support (if|for)",
    r"^please (contact|reach out|try again later)",
    r"^for (more|further|additional) (information|help|assistance)",
    r"^a (human|support) (agent|representative|team) will",
    r"^we (apologize|hope this helps|will get back)",
    r"^thank you for (contacting|reaching)",
    r"^our (team|support) (will|is)",
]

# ── Step extraction config ────────────────────────────────────────────────
_STEP_STARTERS_BLOCK = {
    "this", "the", "a", "an", "note", "if", "when", "once",
    "after", "before", "for", "in", "on", "at", "it", "there",
    "these", "those", "as", "our", "we", "you", "your",
}

_STRONG_STEP_VERBS = [
    "click", "select", "go to", "navigate to", "open", "enter", "type",
    "fill", "submit", "choose", "enable", "disable", "create", "set up",
    "install", "configure", "verify", "confirm", "log in", "sign in",
    "remove", "delete", "add", "save", "update", "copy", "press", "toggle",
    "run", "upload", "download", "check", "contact", "visit", "follow",
    "use", "find", "search", "access", "grant", "revoke", "assign",
    "invite", "generate", "activate", "deactivate", "reset",
]

_NUMBERED = re.compile(r'^(\d+[\.\)]\s+|step\s*\d+[:\.\s]+)', re.IGNORECASE)


# ═══════════════════════════════════════════════════════════════════════════
# Text cleaning
# ═══════════════════════════════════════════════════════════════════════════

def _clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r'<[^>]+>', '', text)                          # HTML
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)  # headings
    text = re.sub(r'^\s*[-*>|•]+\s*', '', text, flags=re.MULTILINE)  # bullets
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)                # bold
    text = re.sub(r'\*(.+?)\*',     r'\1', text)                # italic
    text = re.sub(r'`{1,3}[^`]*`{1,3}', '', text)               # code
    text = re.sub(r'\[(.+?)\]\(.+?\)', r'\1', text)             # links
    text = re.sub(r'https?://\S+', '', text)                    # URLs
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()


def _is_blocklisted(line: str) -> bool:
    ll = line.lower().strip()
    return any(re.search(p, ll) for p in _BLOCKLIST)


# ═══════════════════════════════════════════════════════════════════════════
# Sentence-level relevance filter  (THE CORE FIX)
# ═══════════════════════════════════════════════════════════════════════════

def _query_words(ticket: str) -> set:
    """Extract meaningful content words from the ticket."""
    STOP = {
        "the","and","for","with","this","that","from","have","has","had",
        "are","was","were","been","will","would","could","should","may",
        "might","not","all","but","its","our","their","your","you","can",
        "also","just","like","more","when","then","than","there","here",
        "they","them","what","which","who","how","why","where","any",
        "some","into","out","about","over","after","before","each",
        "please","need","want","help","hello","hi",
    }
    raw = re.findall(r'\b[a-z]{3,}\b', ticket.lower())
    return {w for w in raw if w not in STOP}


def _sentence_relevance(sentence: str, query_words: set) -> int:
    """
    Count how many query words appear in this sentence.
    Used to rank sentences and discard off-topic ones.
    """
    sent_words = set(re.findall(r'\b[a-z]{3,}\b', sentence.lower()))
    return len(query_words & sent_words)


def _filter_sentences_by_relevance(
    chunk_text: str,
    query_words: set,
    min_overlap: int = _SENTENCE_MIN_OVERLAP,
) -> list:
    """
    Split chunk into sentences. Return only sentences that share
    >= min_overlap words with the query.
    This is the sentence-level filter — removes unrelated sentences
    even from otherwise good chunks.
    """
    # Split on sentence boundaries
    raw = re.split(r'(?<=[.!?])\s+|\n', chunk_text)
    kept = []
    for s in raw:
        clean = _clean(s).strip()
        if len(clean) < 25 or len(clean) > 300:
            continue
        if _is_blocklisted(clean):
            continue
        # Skip pure headings
        if re.match(r'^[A-Z][A-Z\s]{4,}$', clean):
            continue
        if clean.endswith(':') and len(clean) < 60:
            continue
        overlap = _sentence_relevance(clean, query_words)
        if overlap >= min_overlap:
            kept.append((overlap, clean))
    # Sort by overlap descending so best sentences come first
    kept.sort(key=lambda x: -x[0])
    return [s for _, s in kept]


# ═══════════════════════════════════════════════════════════════════════════
# Answer validation
# ═══════════════════════════════════════════════════════════════════════════

def _validate_answer(answer: str, query_words: set) -> bool:
    """
    Return True if the answer text actually addresses the query.
    Checks that >= _ANSWER_VALID_FLOOR query words appear in the answer.
    """
    if not answer or len(answer) < 20:
        return False
    answer_words = set(re.findall(r'\b[a-z]{3,}\b', answer.lower()))
    overlap = len(query_words & answer_words)
    return overlap >= _ANSWER_VALID_FLOOR


# ═══════════════════════════════════════════════════════════════════════════
# Explanation builder
# ═══════════════════════════════════════════════════════════════════════════

def _extract_explanation(gen_chunks: list, ticket: str, max_sentences: int = 3) -> str:
    """
    Build explanation using ONLY sentences that pass the relevance filter.
    No mixing of unrelated topics.
    Hard cap: 320 chars.
    """
    query_words = _query_words(ticket)
    candidates  = []
    seen        = set()

    for result in gen_chunks[:5]:
        relevant_sentences = _filter_sentences_by_relevance(
            result["chunk"]["text"], query_words
        )
        for sent in relevant_sentences:
            key = sent.lower()[:90]
            if key in seen:
                continue
            seen.add(key)
            candidates.append(sent)
        if len(candidates) >= max_sentences * 2:
            break

    if not candidates:
        return ""

    # Take top sentences, join, hard cap
    selected = candidates[:max_sentences]
    combined = " ".join(selected)
    if len(combined) > 320:
        combined = combined[:315].rsplit(' ', 1)[0] + '.'
    return combined


# ═══════════════════════════════════════════════════════════════════════════
# Step extraction
# ═══════════════════════════════════════════════════════════════════════════

def _is_real_step(line: str) -> bool:
    if len(line) < 15 or len(line) > 200:
        return False
    if _is_blocklisted(line):
        return False
    ll = line.lower().strip()
    if _NUMBERED.match(ll):
        content = _NUMBERED.sub('', ll).strip()
        return len(content) > 10 and not _is_blocklisted(content)
    first = ll.split()[0].rstrip('.,:"')
    if first in _STEP_STARTERS_BLOCK:
        return False
    return any(ll.startswith(v) for v in _STRONG_STEP_VERBS)


def _extract_steps(gen_chunks: list, ticket: str, max_steps: int = 6) -> list:
    """
    Extract REAL procedural steps.
    Steps must also pass sentence relevance check — no off-topic steps.
    Returns [] if none qualify — never substitutes generics.
    """
    query_words = _query_words(ticket)
    steps       = []
    seen_lower  = set()
    seen_prefix = set()

    for result in gen_chunks[:6]:
        for raw in result["chunk"]["text"].split("\n"):
            line = _clean(raw).strip()
            if not line:
                continue

            is_numbered = bool(_NUMBERED.match(line))
            content     = _NUMBERED.sub('', line).strip()
            candidate   = content if is_numbered and len(content) > 10 else line

            if not _is_real_step(candidate):
                continue
            if not is_valid_step(candidate):
                continue
            if _is_blocklisted(candidate):
                continue

            # Sentence relevance check for steps too
            overlap = _sentence_relevance(candidate, query_words)
            if overlap < 1:
                continue

            ll     = candidate.lower()
            key    = ll[:80]
            prefix = " ".join(ll.split()[:6])

            if key in seen_lower or prefix in seen_prefix:
                continue

            seen_lower.add(key)
            seen_prefix.add(prefix)

            if not candidate.endswith(('.', '!', '?')):
                candidate += '.'
            steps.append(candidate)

            if len(steps) >= max_steps:
                break
        if len(steps) >= max_steps:
            break

    return steps


# ═══════════════════════════════════════════════════════════════════════════
# Chunk selection
# ═══════════════════════════════════════════════════════════════════════════

def _select_gen_chunks(context_chunks: list) -> list:
    valid = [
        c for c in context_chunks
        if c.get("answerable", False) and c.get("task_score", 0) >= _GEN_TASK_FLOOR
    ]
    if not valid:
        valid = [c for c in context_chunks if c.get("task_score", 0) >= _GEN_TASK_FLOOR]
    if not valid:
        valid = context_chunks[:3]
    return valid


# ═══════════════════════════════════════════════════════════════════════════
# Intent summary
# ═══════════════════════════════════════════════════════════════════════════

def _intent_summary(ticket: str, request_type: str) -> str:
    t       = ticket.strip().rstrip('?!.')
    first   = re.split(r'[.!?]', t)[0].strip()
    summary = first[:120] if len(first) > 10 else t[:120]
    prefix  = {
        "bug":             "Technical problem reported",
        "feature_request": "Feature request",
        "product_issue":   "Account / product issue",
        "invalid":         "Unclear request",
    }.get(request_type, "Support query")
    return f"{prefix}: {summary}"


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════

def generate_response(
    ticket: str,
    product: str,
    request_type: str,
    context_chunks: list,
    status: str,
    decision_reason: str,
) -> tuple:
    """
    Returns (response_dict, sources_used).
    response_dict keys: understanding, solution, steps, sources, answer_valid
    """
    understanding = _intent_summary(ticket, request_type)
    query_words   = _query_words(ticket)

    sources_used = list({
        r["chunk"]["filename"]
        for r in context_chunks
        if r.get("confidence", 0) > 0
    })[:5]

    # ── Escalation ────────────────────────────────────────────────────────
    if status == "escalated":
        solution = (
            f"Your request has been escalated to the {product.title()} support team. "
            "A specialist will review your case and respond with a resolution."
        )
        # Add 1 relevant sentence as background if available
        gen_chunks = _select_gen_chunks(context_chunks)
        if gen_chunks and context_chunks and context_chunks[0].get("task_score", 0) >= 0.15:
            partial_sents = _filter_sentences_by_relevance(
                gen_chunks[0]["chunk"]["text"], query_words, min_overlap=2
            )
            if partial_sents:
                solution += f"\n\nNote: {partial_sents[0]}"

        return {
            "understanding": understanding,
            "solution":      solution,
            "steps":         [],
            "sources":       sources_used,
            "answer_valid":  False,
        }, sources_used

    # ── Reply ─────────────────────────────────────────────────────────────
    gen_chunks  = _select_gen_chunks(context_chunks)
    explanation = _extract_explanation(gen_chunks, ticket, max_sentences=3)
    steps       = _extract_steps(gen_chunks, ticket, max_steps=6)

    # ── Answer validation ─────────────────────────────────────────────────
    answer_valid = _validate_answer(explanation, query_words)

    if not answer_valid:
        # Strict fallback: pull any clean sentences from top chunk
        if gen_chunks:
            top_text  = _clean(gen_chunks[0]["chunk"]["text"])
            sentences = re.split(r'(?<=[.!?])\s+', top_text)
            fallback  = [
                s for s in sentences
                if 30 <= len(s) <= 260
                and not _is_blocklisted(s)
                and _sentence_relevance(s, query_words) >= 1
            ][:2]
            explanation  = " ".join(fallback)
            answer_valid = _validate_answer(explanation, query_words)

    # Final solution text
    if explanation and answer_valid:
        solution = explanation
    else:
        # Answer could not be validated — surface will show escalation message
        solution = (
            f"The {product.title()} documentation was checked but a specific answer "
            "to your query could not be confirmed. "
            "This ticket has been escalated for human review."
        )
        answer_valid = False

    return {
        "understanding": understanding,
        "solution":      solution,
        "steps":         steps if answer_valid else [],
        "sources":       sources_used,
        "answer_valid":  answer_valid,
    }, sources_used


def generate_justification(
    ticket: str,
    product: str,
    request_type: str,
    status: str,
    decision_reason: str,
    context_chunks: list,
    product_scores: dict = None,
    sensitive_flags: list = None,
) -> str:
    top_conf = f"{context_chunks[0]['confidence']:.4f}"              if context_chunks else "0.0000"
    top_task = f"{context_chunks[0].get('task_score', 0):.4f}"       if context_chunks else "0.0000"
    top_cos  = f"{context_chunks[0].get('cosine_score', 0):.4f}"     if context_chunks else "0.0000"
    n        = len(context_chunks)
    ans_cnt  = sum(1 for c in context_chunks if c.get("answerable", False))

    score_str = ""
    if product_scores:
        top2 = sorted(product_scores.items(), key=lambda x: -x[1])[:2]
        score_str = "Scores: " + ", ".join(f"{p.title()}={s}" for p, s in top2) + ". "

    flag_str = ""
    if sensitive_flags:
        flag_str = f"Flags (info only): {', '.join(sensitive_flags[:3])}. "

    src_files = list({
        r["chunk"]["filename"].replace("\\", "/").split("/")[-1]
        for r in context_chunks[:3]
    })
    src_str = f"Sources: {', '.join(src_files)}." if src_files else "No sources."

    return (
        f"{score_str}"
        f"Product='{product.title()}', type='{request_type}'. "
        f"{flag_str}"
        f"Decision='{status}': {decision_reason} "
        f"{n} chunks, top_conf={top_conf}, top_task={top_task}, "
        f"top_cosine={top_cos}, answerable={ans_cnt}. {src_str}"
    )