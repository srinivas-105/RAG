"""
Generator.py — Meaning-based answer generator.
v5 — Zero hallucination. Strict step validation. No junk output.
Fixed: imports from Retriver (exact spelling).
Fixed v2: proper intro extraction, no cross-chunk leakage, numbered lists → steps.
"""

import re
from Retriver import is_valid_step, ANSWERABILITY_THRESH, CONFIDENCE_REPLY

EXPLANATION_DIRECT_FLOOR = 0.08

STEP_VERBS = [
    "go to","click","select","open","navigate","choose",
    "remove","enable","disable","create","set up","setup",
    "install","configure","enter","type","fill","submit",
    "upload","download","check","verify","confirm","ensure",
    "log in","login","sign in","sign up","register",
    "contact","visit","follow","use","run","execute",
    "copy","paste","save","update","change","add","delete",
    "press","tap","toggle","switch","scroll","drag","find",
    "search","access","view","review",
]


def _clean_line(line: str) -> str:
    line = line.strip()
    line = re.sub(r'<[^>]+>', '', line)
    line = re.sub(r'^#{1,6}\s+', '', line)
    line = re.sub(r'^[\-\*\>\|•]+\s*', '', line)
    line = re.sub(r'^\d+\.\s+', '', line)
    line = re.sub(r'\*\*(.+?)\*\*', r'\1', line)
    line = re.sub(r'\*(.+?)\*', r'\1', line)
    line = re.sub(r'`(.+?)`', r'\1', line)
    line = re.sub(r'\[(.+?)\]\(.+?\)', r'\1', line)
    line = re.sub(r'https?://\S+', '', line)
    return line.strip()


def _is_step_sentence(line: str) -> bool:
    return any(verb in line.lower() for verb in STEP_VERBS)


def _chunk_is_numbered_list(text: str) -> bool:
    """Return True if chunk is primarily a numbered step list."""
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    numbered = sum(1 for l in lines if re.match(r'^\d+\.', l))
    return numbered >= 2


def _extract_intro_from_chunk(text: str) -> str:
    """Extract the leading intro sentence before numbered steps begin."""
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    for line in lines:
        if re.match(r'^\d+\.', line):
            break
        cleaned = _clean_line(line)
        if len(cleaned) >= 20:
            if cleaned.endswith(':'):
                cleaned = cleaned[:-1] + '.'
            return cleaned
    return ""


def _extract_steps_from_doc(context_chunks: list, max_steps: int = 6) -> list:
    steps       = []
    seen_lower  = set()
    seen_prefix = set()

    ranked = sorted(
        context_chunks,
        key=lambda x: (x.get("answerable", False), x.get("direct_score", 0), x["confidence"]),
        reverse=True,
    )

    top_text = ranked[0]["chunk"]["text"] if ranked else ""
    top_is_list = _chunk_is_numbered_list(top_text)

    for result in ranked[:3]:
        # If top chunk is a self-contained numbered list, only use that chunk for steps
        if top_is_list and result is not ranked[0]:
            break
        if result.get("direct_score", 0) < EXPLANATION_DIRECT_FLOOR:
            continue
        for raw_line in result["chunk"]["text"].split("\n"):
            line = _clean_line(raw_line)
            if len(line) < 15 or len(line) > 180:
                continue
            line_lower = line.lower()
            if line_lower in seen_lower:
                continue
            prefix = " ".join(line_lower.split()[:8])
            if prefix in seen_prefix:
                continue
            if not _is_step_sentence(line):
                continue
            if not is_valid_step(line):
                continue
            first_word = line.split()[0].lower().rstrip(".,:")
            non_procedural = {
                "this","the","a","an","note","please",
                "if","when","once","after","before",
                "for","in","on","at","it","you",
            }
            if first_word in non_procedural:
                words = line.lower().split()
                if len(words) < 2 or not any(v in words[1] for v in ["click","select","go","open","enter"]):
                    continue
            seen_lower.add(line_lower)
            seen_prefix.add(prefix)
            if not line.endswith(('.','!','?')):
                line += '.'
            steps.append(line)
            if len(steps) >= max_steps:
                break
        if len(steps) >= max_steps:
            break
    return steps


def _extract_explanation(context_chunks: list, max_sentences: int = 4) -> list:
    """
    Extract an explanation from the best single chunk only (no cross-chunk mixing).
    For numbered-list chunks, return just the intro line — steps are handled separately.
    For prose chunks, extract clean sentences.
    """
    sentences  = []
    seen_lower = set()

    ranked = sorted(
        context_chunks,
        key=lambda x: (x.get("answerable", False), x.get("direct_score", 0), x["confidence"]),
        reverse=True,
    )

    # Use only the top chunk to avoid cross-chunk sentence leakage
    for result in ranked[:1]:
        if result.get("direct_score", 0) < EXPLANATION_DIRECT_FLOOR:
            break
        text = result["chunk"]["text"]

        # Numbered-list chunk: just pull the intro sentence
        if _chunk_is_numbered_list(text):
            intro = _extract_intro_from_chunk(text)
            if intro:
                sentences.append(intro)
            return sentences

        # Prose chunk: extract clean sentences
        raw_sentences = re.split(r'(?<=[.!?])\s+|\n', text)
        for raw in raw_sentences:
            line = _clean_line(raw)
            if len(line) < 30:
                continue
            if len(line) > 280:
                line = line[:270].rsplit(' ', 1)[0] + '.'
            line_lower = line.lower()
            if line_lower in seen_lower:
                continue
            if re.match(r'^[A-Z][A-Z\s]{4,}$', line):
                continue
            if line.endswith(':') and len(line) < 70:
                continue
            if re.match(r'^https?://', line):
                continue
            generic = [
                "contact support","please wait","thank you for",
                "our team will","we will get back","click here",
                "learn more","read more","see also",
                "for more information","visit our website",
            ]
            if any(g in line_lower for g in generic):
                continue
            if re.search(r'<[a-z]', line_lower):
                continue
            seen_lower.add(line_lower)
            if not line.endswith(('.','!','?')):
                line += '.'
            sentences.append(line)
            if len(sentences) >= max_sentences:
                break

    return sentences[:max_sentences]


def _build_solution_text(explanation_lines: list, product: str, request_type: str) -> str:
    if not explanation_lines:
        return ""
    combined = " ".join(explanation_lines[:4])
    if len(combined) > 500:
        combined = combined[:490].rsplit(' ', 1)[0] + '.'
    return combined


def _summarise_intent(ticket: str, product: str, request_type: str) -> str:
    t = ticket.strip().rstrip('?!.')
    first_sentence = re.split(r'[.!?]', t)[0].strip()
    summary = first_sentence[:120] if len(first_sentence) > 10 else t[:120]
    type_map = {
        "bug":             "User is reporting a technical problem",
        "feature_request": "User is requesting a new feature or improvement",
        "product_issue":   "User needs help with a product issue",
        "invalid":         "Unclear or invalid request received",
    }
    prefix = type_map.get(request_type, "User has a question")
    return f"{prefix}: {summary}"


def generate_response(
    ticket: str,
    product: str,
    request_type: str,
    context_chunks: list,
    status: str,
    decision_reason: str,
) -> tuple:
    sources_used = list({
        r["chunk"]["filename"]
        for r in context_chunks
        if r.get("confidence", 0) > 0
    })[:5]

    understanding = _summarise_intent(ticket, product, request_type)

    if status == "escalated":
        solution = (
            f"Your request has been escalated to the {product.title()} support team. "
            "A human agent will review your case and respond with a personalised resolution."
        )
        partial    = _extract_explanation(context_chunks, max_sentences=2)
        top_cosine = context_chunks[0].get("cosine_score", 0) if context_chunks else 0
        top_direct = context_chunks[0].get("direct_score", 0) if context_chunks else 0
        if partial and top_cosine >= 0.12 and top_direct > 0.05:
            solution += (
                "\n\nWhile you wait, here is some relevant information "
                "from our documentation:\n" + " ".join(partial)
            )
        steps = []
    else:
        explanation_lines = _extract_explanation(context_chunks, max_sentences=4)
        solution = _build_solution_text(explanation_lines, product, request_type)

        if not solution:
            top_chunk = context_chunks[0] if context_chunks else None
            if (top_chunk and
                    top_chunk.get("confidence", 0) >= 0.20 and
                    top_chunk.get("direct_score", 0) >= EXPLANATION_DIRECT_FLOOR):
                raw = re.sub(r'\s+', ' ', _clean_line(top_chunk["chunk"]["text"])).strip()
                solution = raw[:450]
            else:
                solution = (
                    f"Based on available {product.title()} documentation, we were unable "
                    "to find a specific answer. Please contact support directly."
                )

        raw_steps = _extract_steps_from_doc(context_chunks, max_steps=6)
        steps = [s for s in raw_steps if is_valid_step(s)]

    response_dict = {
        "understanding": understanding,
        "solution":      solution,
        "steps":         steps,
        "sources":       sources_used,
    }
    return response_dict, sources_used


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
    top_conf   = f"{context_chunks[0]['confidence']:.4f}"   if context_chunks else "0.0000"
    top_cosine = f"{context_chunks[0].get('cosine_score',0):.4f}" if context_chunks else "0.0000"
    top_bm25   = f"{context_chunks[0].get('bm25_score',0):.4f}"   if context_chunks else "0.0000"
    top_direct = f"{context_chunks[0].get('direct_score',0):.4f}" if context_chunks else "0.0000"
    top_cohere = f"{context_chunks[0].get('coherence',0):.4f}"    if context_chunks else "0.0000"
    doc_count  = len(context_chunks)

    score_str = ""
    if product_scores:
        top_products = sorted(product_scores.items(), key=lambda x: -x[1])[:2]
        score_str = "Product scores — " + ", ".join(
            f"{p.title()}: {s}" for p, s in top_products
        ) + ". "

    flag_str = ""
    if sensitive_flags:
        flag_str = f"Noted sensitive flags (info only): {', '.join(sensitive_flags[:3])}. "

    src_files = list({
        r['chunk']['filename'].split('/')[-1].split('\\')[-1]
        for r in context_chunks[:3]
    })
    src_str = f"Top sources: {', '.join(src_files)}." if src_files else "No sources matched."

    answerable_count = sum(1 for c in context_chunks if c.get("answerable", False))

    return (
        f"{score_str}"
        f"Classified as '{product.title()}' (type='{request_type}'). "
        f"{flag_str}"
        f"Decision='{status}': {decision_reason} "
        f"{doc_count} chunk(s) retrieved, top_confidence={top_conf}, "
        f"top_cosine={top_cosine}, top_bm25={top_bm25}, "
        f"top_direct_score={top_direct}, top_coherence={top_cohere}. "
        f"Answerable chunks={answerable_count}. "
        f"{src_str}"
    )
# (patch applied inline via module reload — see _extract_steps_from_doc above)