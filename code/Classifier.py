"""
Classifier.py v6
================
Stateless, deterministic. No module-level mutable state.
Every function creates fresh local dicts — zero cross-ticket carry-over.

Changes from v5:
  - Product fallback: if score == 0, try partial token matching before "unknown"
  - Sensitive flags: logging only, never used in escalation
"""

import re

PRODUCT_KEYWORDS = {
    "hackerrank": [
        "hackerrank", "hacker rank", "coding test", "assessment", "plagiarism",
        "test froze", "certificate", "skill test", "recruiter",
        "wrong answer", "test case", "coding challenge", "leaderboard", "contest",
        "compile", "runtime error", "hackerrank test", "hr test", "coding round",
        "code submission", "online judge", "hiring challenge", "proctored test",
        "test environment", "code editor", "hackerrank platform",
        "candidate", "screening", "code challenge", "competitive programming",
        "submission", "interview", "hiring", "wrong output",
    ],
    "claude": [
        "claude", "anthropic", "claude pro", "claude api", "claude team",
        "context window", "memory feature", "dark mode",
        "haiku", "sonnet", "opus", "claude response", "claude subscription",
        "claude account", "claude billing", "claude app", "claude mobile",
        "claude enterprise", "claude plan", "claude message limit",
        "claude.ai", "token limit", "api key", "system prompt",
        "ai assistant", "ai model", "language model", "llm", "chatbot",
        "ai chat", "ai response", "conversation history",
        "prompt", "tokens", "model",
    ],
    "visa": [
        "visa", "debit card", "credit card", "contactless", "tap to pay",
        "activate card", "card replacement", "cvv", "card number",
        "card blocked", "card declined", "international payment",
        "card stolen", "card lost", "billing statement", "card limit",
        "chargeback", "unauthorized charge", "wire transfer",
        "card", "payment failed", "deducted", "transaction",
        "dispute", "pin", "atm", "expiry", "otp",
        "bank", "refund", "charge", "payment", "transfer",
        "account balance", "bank statement",
        "money", "amount", "charged", "transaction failed", "declined",
    ],
}

REQUEST_TYPE_KEYWORDS = {
    "bug": [
        "froze", "freeze", "crash", "error", "not working", "broken",
        "failed", "glitch", "wrong answer", "unexpected", "500", "429",
        "infinite loading", "timeout", "exception", "not loading", "stuck",
        "keeps failing", "not responding", "blank screen", "disappeared",
        "bug", "defect", "malfunction", "corrupt", "wrong output",
        "incorrect result", "doesn't work", "won't load", "keeps crashing",
    ],
    "feature_request": [
        "add", "wish", "feature", "support for", "would be nice",
        "suggestion", "dark mode", "new language", "could you add",
        "please add", "missing feature", "want to see", "request for",
        "why doesn't", "why can't", "should have", "it would be great",
        "enhancement", "improve", "propose", "recommend", "ideally",
        "hope to see", "looking forward to", "plan to add",
    ],
    "product_issue": [
        "cannot", "can't", "unable", "not receiving", "not working",
        "failed", "deducted", "charged", "account", "access", "log in",
        "password", "locked", "suspended", "forgot", "lost", "expired",
        "not activated", "blocked", "declined", "not showing", "missing",
        "help", "need assistance", "trouble", "difficulty",
        "how to", "how do i", "what is", "where is", "why is", "question",
        "issue", "problem", "concern",
    ],
    "invalid": [
        "hello", "hi there", "test message", "just checking",
        "nothing here", "ignore this", "spam",
    ],
}

SENSITIVE_FLAGS = {
    "fraud":           ["unauthorized", "fraud", "stolen card", "compromised",
                        "skimming", "phishing", "hacked", "breach", "identity theft"],
    "financial_loss":  ["money deducted", "money taken", "lost money", "double charged",
                        "overcharged", "wrong amount charged"],
    "account_access":  ["account hacked", "someone else logged in", "account taken over"],
    "legal":           ["lawsuit", "legal action", "attorney", "lawyer", "sue", "court"],
    "billing_dispute": ["charged twice", "dispute charge", "incorrect charge",
                        "billing error", "wrong charge"],
}


def classify_product(ticket: str) -> tuple:
    """Returns (product, scores_dict, matched_dict). Never returns 'unknown' if any token matches."""
    ticket_lower = ticket.lower()
    scores  = {}
    matched = {}

    for product, keywords in PRODUCT_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in ticket_lower]
        scores[product]  = len(hits)
        matched[product] = hits

    best_score = max(scores.values())

    if best_score > 0:
        candidates = [p for p, s in scores.items() if s == best_score]
        if len(candidates) == 1:
            return candidates[0], scores, matched
        # Tie-break: longest average keyword match (more specific wins)
        def avg_kw_len(p):
            hits = matched.get(p, [])
            return sum(len(kw) for kw in hits) / max(len(hits), 1)
        return max(candidates, key=avg_kw_len), scores, matched

    # Fallback: partial token match
    tokens = set(re.findall(r'\b[a-z]{3,}\b', ticket_lower))
    FALLBACK = {
        "hackerrank": {"code", "test", "compile", "submit", "judge", "coding", "candidate"},
        "claude":     {"claude", "anthropic", "model", "prompt", "chat", "token", "api"},
        "visa":       {"card", "bank", "payment", "money", "charge", "refund", "atm"},
    }
    fb_scores = {p: len(tokens & kws) for p, kws in FALLBACK.items()}
    best_fb = max(fb_scores, key=fb_scores.get)
    if fb_scores[best_fb] > 0:
        return best_fb, scores, matched

    return "unknown", scores, matched


def classify_request_type(ticket: str) -> tuple:
    """Returns (request_type, scores_dict, matched_keywords)."""
    ticket_lower = ticket.lower()
    scores  = {}
    matched = {}
    for rt, keywords in REQUEST_TYPE_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in ticket_lower]
        scores[rt]  = len(hits)
        matched[rt] = hits

    priority   = ["bug", "product_issue", "feature_request", "invalid"]
    best_score = max(scores.values())
    if best_score == 0:
        return "product_issue", scores, []
    for rt in priority:
        if scores.get(rt, 0) == best_score:
            return rt, scores, matched.get(rt, [])
    return "product_issue", scores, []


def extract_keywords(ticket: str) -> list:
    """Return meaningful content words from ticket."""
    ticket_lower = ticket.lower()
    stopwords = {
        "i", "my", "the", "a", "an", "is", "it", "to", "in", "on", "at",
        "of", "and", "or", "but", "for", "with", "this", "that", "was",
        "are", "be", "have", "has", "had", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "can", "not", "no",
        "yes", "get", "got", "am", "been", "being", "its", "their", "they",
        "we", "you", "he", "she", "him", "her", "just", "also", "when",
        "then", "than", "there", "here", "all", "too", "very", "so", "if",
    }
    tokens = re.findall(r'\b[a-z][a-z0-9]{2,}\b', ticket_lower)
    return [t for t in tokens if t not in stopwords][:20]


def is_sensitive(ticket: str) -> tuple:
    """
    Sensitive flags for LOGGING ONLY — never used to force escalation.
    Returns (has_flags, reason, flag_list).
    """
    flags = []
    for category, keywords in SENSITIVE_FLAGS.items():
        for kw in keywords:
            pattern = r"\b" + re.escape(kw) + r"\b"
            if re.search(pattern, ticket, re.IGNORECASE):
                flags.append(f"{category}:'{kw}'")
    if flags:
        return True, f"Noted (info only): {', '.join(flags)}", flags
    return False, "", []