"""
Retriver.py — Hybrid BM25 + TF-IDF + LSA + Random Forest retrieval.
v5 — Strict meaning-aware retrieval with intent matching.

KEY IMPROVEMENTS over v4:
  1. STRICT SEMANTIC RELEVANCE GATE
       Every chunk must pass a direct-answer check before being kept.
       "merge accounts" chunk for "remove employee" query → discarded.

  2. INTENT-AWARE SCORING
       Query intent (how/why/can/what) is detected and chunks are scored
       ONLY if they can satisfy that intent type. A "how" query requires
       procedural content. A "why" query requires explanatory content.
       Mismatches get heavy penalties instead of soft ones.

  3. TOPIC COHERENCE FILTER
       After retrieval, a topic coherence check ensures the chunk and
       query share enough domain vocabulary to be genuinely related.
       Pure BM25/cosine matches on stopwords or tangential terms are
       discarded before reaching the decision engine.

  4. STEP QUALITY ENFORCEMENT
       Exported helpers validate steps before they reach the generator.
       Steps containing UI noise ("click here", HTML, broken fragments)
       are removed at source.

  5. CALIBRATED CONFIDENCE
       RF re-ranker + cosine + BM25 + intent match all contribute.
       Confidence of 0 is assigned to off-topic chunks so they escalate.

No external model weights. 100% local. Deterministic (seed=42).
"""

import os
import re
import math
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import normalize

np.random.seed(42)

# ── Thresholds ─────────────────────────────────────────────────────────────
MIN_RELEVANCE_SCORE   = 0.06
SEMANTIC_THRESHOLD    = 0.14   # cosine floor — below this = off-topic corpus
ANSWERABILITY_THRESH  = 0.22
CONFIDENCE_REPLY      = 0.28
TOPIC_COHERENCE_FLOOR = 0.15   # min topic overlap for a chunk to be kept
INTENT_MATCH_FLOOR    = 0.30   # min score after intent penalty to keep chunk

# BM25 hyperparameters (Okapi BM25)
BM25_K1 = 1.5
BM25_B  = 0.75

# LSA dimensions
LSA_COMPONENTS = 80

# ── Stopwords ──────────────────────────────────────────────────────────────
STOPWORDS = {
    "i", "my", "the", "a", "an", "is", "it", "to", "in", "on", "at", "of",
    "and", "or", "but", "for", "with", "this", "that", "was", "are", "be",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "not", "no", "yes", "get", "got",
    "am", "been", "being", "its", "their", "they", "we", "you", "he", "she",
    "him", "her", "just", "also", "when", "then", "than", "there", "here",
    "all", "too", "very", "so", "if", "about", "from", "by", "as", "up",
    "out", "what", "which", "who", "how", "why", "please", "need", "want",
    "help", "hello", "hi", "dear", "sir", "madam", "team", "support",
}

# ── Intent taxonomy ────────────────────────────────────────────────────────
# Maps query intent patterns → what chunk content MUST contain to qualify.
INTENT_SPECS = [
    {
        "name": "how_to",
        "query_patterns": [
            r"\bhow (?:do|can|should|to|would)\b",
            r"\bsteps? (?:to|for)\b",
            r"\bprocess (?:to|for|of)\b",
            r"\bguide (?:to|for)\b",
            r"\bwalk me through\b",
        ],
        "chunk_must_have": [
            r"\bstep\b", r"\bclick\b", r"\bnavigate\b", r"\bselect\b",
            r"\bopen\b", r"\bgo to\b", r"\benter\b", r"\bsubmit\b",
            r"\bchoose\b", r"\benable\b", r"\bdisable\b", r"\bfirst\b",
            r"\bthen\b", r"\bnext\b", r"\bfollowing\b", r"\binstruction\b",
            r"\bprocedure\b", r"\bprocess\b", r"\bfollow\b",
        ],
        "hard_penalty": 0.45,
        "label": "how_to",
    },
    {
        "name": "why_reason",
        "query_patterns": [
            r"\bwhy\b", r"\bwhat is the reason\b", r"\bwhat caused\b",
            r"\bwhy (?:is|was|did|does|do)\b",
        ],
        "chunk_must_have": [
            r"\bbecause\b", r"\bdue to\b", r"\breason\b", r"\bcaused?\b",
            r"\bresults? (?:in|from)\b", r"\bthis (?:happens?|occurs?|is)\b",
            r"\bin order to\b", r"\bas a result\b", r"\bexplain\b",
            r"\bsince\b", r"\bowing to\b",
        ],
        "hard_penalty": 0.35,
        "label": "why_reason",
    },
    {
        "name": "duration",
        "query_patterns": [
            r"\bhow long\b", r"\bduration\b", r"\bhow many days\b",
            r"\bhow many hours\b", r"\btime (?:to|for|until)\b",
            r"\bwhen will\b",
        ],
        "chunk_must_have": [
            r"\bdays?\b", r"\bhours?\b", r"\bminutes?\b", r"\bweeks?\b",
            r"\bwithin\b", r"\bup to\b", r"\bprocessing time\b",
            r"\bturnaround\b", r"\bdeadline\b", r"\bschedule\b",
            r"\b\d+\s*(?:day|hour|week|minute)\b",
        ],
        "hard_penalty": 0.50,
        "label": "duration",
    },
]

# ── Topic conflict pairs: query signal set vs. chunk signal set ────────────
# If query has left signals AND chunk only has right signals → discard.
CONFLICT_PAIRS = [
    ({"remove", "delete", "unsubscribe", "cancel", "revoke"},
     {"create", "add", "signup", "register", "join", "merge"}),
    ({"refund", "money back", "reimburse"},
     {"minimum", "transaction", "fee", "limit", "policy"}),
    ({"plagiarism", "cheat", "copy", "detect"},
     {"payment", "refund", "billing", "charge"}),
    ({"compile", "runtime", "error", "code", "submission"},
     {"billing", "payment", "refund", "charge"}),
    ({"forgot", "reset", "password", "locked"},
     {"payment", "charge", "billing", "refund"}),
    ({"dark mode", "theme", "ui", "interface"},
     {"payment", "billing", "charge", "refund", "code", "submission"}),
]

# ── Junk step patterns — removed before returning steps ───────────────────
JUNK_STEP_PATTERNS = [
    r"^click here",
    r"^learn more",
    r"^thank you",
    r"^<[a-z]",          # HTML tags
    r"^\s*$",            # empty
    r"^\.+$",            # just dots
    r"read more",
    r"see also",
    r"for more information",
    r"visit our",
    r"contact us for",
    r"^\d+\s*$",         # lone numbers
    r"^\W+$",            # no alphanumeric
]

# ── Explanatory / procedural signals ──────────────────────────────────────
EXPLANATORY_SIGNALS = [
    "you can", "to do this", "follow these", "step", "navigate to",
    "click on", "go to", "select", "choose", "open", "visit",
    "submit", "fill", "enter", "log in", "sign in",
    "note that", "make sure", "ensure", "verify",
    "this means", "this is", "allows you", "lets you", "enables",
    "in order to", "to resolve", "to fix", "solution", "resolved by",
    "you need to", "you should", "you must", "you may",
]

GENERIC_ONLY_SIGNALS = [
    "contact support", "please wait", "thank you", "we will", "we are",
    "our team", "get back to you", "reach out",
]

# ── Task Extraction (NEW) ───────────────────────────────────────────────────────
# Maps query task verbs → canonical action + related verbs
TASK_ACTIONS = {
    "remove":     ["remove", "delete", "unsubscribe", "cancel", "revoke", "deactivate", "terminate", "drop"],
    "add":       ["add", "create", "invite", "register", "join", "signup", "sign up", "enroll"],
    "refund":    ["refund", "reimburse", "money back", "chargeback", "reverse"],
    "fix":       ["fix", "resolve", "troubleshoot", "repair", "debug", "error"],
    "view":      ["view", "see", "check", "access", "open", "show", "display"],
    "dispute":   ["dispute", "contest", "challenge", "argue", "objection"],
    "reset":     ["reset", "forgot", "recover", "unlock", "password"],
    "apply":     ["apply", "setup", "enable", "activate", "turn on"],
    "upgrade":  ["upgrade", "upgrade to", "upgrade plan", "subscribe"],
    "downgrade": ["downgrade", "cancel plan", "unsubscribe"],
    "transfer":  ["transfer", "move", "migrate", "switch"],
}

# Maps task objects → related nouns
TASK_OBJECTS = {
    "employee":   ["employee", "user", "team member", "staff", "worker", "contractor"],
    "account":   ["account", "profile", "login", "credentials"],
    "payment":   ["payment", "bill", "invoice", "charge", "fee", "transaction"],
    "refund":    ["refund", "reimbursement", "money back"],
    "card":      ["card", "credit card", "debit card", "visa"],
    "password":  ["password", "passcode", "pin", "security code"],
    "subscription": ["subscription", "plan", "pricing", "billing cycle"],
    "api_key":   ["api key", "secret key", "token"],
    "code":      ["code", "submission", "test case", "answer", "solution"],
    "team":      ["team", "organization", "workspace", "company"],
    "document":  ["document", "file", "certificate", "report"],
}


def extract_task_from_query(query: str) -> dict:
    """
    Extract the task action and object from a user query.
    Returns dict with 'action' and 'object' keys (or None if not detected).
    """
    q = query.lower()
    result = {"action": None, "object": None}
    
    # Find action verb
    for action, verbs in TASK_ACTIONS.items():
        for verb in verbs:
            if re.search(r'\b' + re.escape(verb) + r'\b', q):
                result["action"] = action
                break
        if result["action"]:
            break
    
    # Find object noun
    for obj, nouns in TASK_OBJECTS.items():
        for noun in nouns:
            if re.search(r'\b' + re.escape(noun) + r'\b', q):
                result["object"] = obj
                break
        if result["object"]:
            break
    
    return result


def matches_task(chunk_text: str, task: dict) -> bool:
    """
    Check if chunk matches both task action AND object.
    Returns True only if chunk contains relevant content for the task.
    """
    if not task or not task.get("action"):
        return True
    
    c = chunk_text.lower()
    action = task["action"]
    obj = task["object"]
    
    # Check action match
    action_verbs = TASK_ACTIONS.get(action, [])
    has_action = any(v in c for v in action_verbs)
    
    if not has_action:
        return False
    
    # If object is specified, check object match too
    if obj:
        obj_nouns = TASK_OBJECTS.get(obj, [])
        has_obj = any(n in c for n in obj_nouns)
        if not has_obj:
            return False
    
    return True


def get_chunk_type(chunk_text: str) -> str:
    """
    Detect the type of chunk content.
    Returns: 'API_METADATA' | 'CONFIG' | 'HEADING_ONLY' | 'EXPLAINABLE'
    """
    c = chunk_text.lower()
    
    # Check for API/JSON-like metadata patterns
    api_patterns = [
        r'"applicationid"', r'"properties"', r'"type":', r'"id":',
        r'^\s*\{', r'^\s*\[', r'}\s*$', r'\]\s*$',
    ]
    api_matches = sum(1 for p in api_patterns if re.search(p, c))
    if api_matches >= 2:
        return "API_METADATA"
    
    # Check for config/settings patterns
    config_patterns = [
        r'"enabled"', r'"settings"', r'"config"', r'"option"',
        r'"default":', r'"value":', r'"parameter"',
    ]
    config_matches = sum(1 for p in config_patterns if re.search(p, c))
    if config_matches >= 2:
        return "CONFIG"
    
    # Check if mostly headings
    lines = [l.strip() for l in chunk_text.split("\n") if l.strip()]
    if len(lines) < 3:
        return "HEADING_ONLY"
    
    all_headings = all(
        len(l) < 60 and (l.endswith(":") or l.startswith("#"))
        for l in lines
    )
    if all_headings:
        return "HEADING_ONLY"
    
    # Has explanations and guidance - KEEP
    explainable_patterns = [
        "you can", "to do this", "follow these", "step",
        "click on", "go to", "select", "choose", "open",
    ]
    has_guidance = any(p in c for p in explainable_patterns)
    if has_guidance:
        return "EXPLAINABLE"
    
    if len(c) > 100:
        return "EXPLAINABLE"
    
    return "HEADING_ONLY"


# ═══════════════════════════════════════════════════════════════════════════
# Tokenization
# ═══════════════════════════════════════════════════════════════════════════

def tokenize(text: str) -> list:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 2 and t not in STOPWORDS]


def tokenize_raw(text: str) -> list:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 2]


# ═══════════════════════════════════════════════════════════════════════════
# Document loading & chunking
# ═══════════════════════════════════════════════════════════════════════════

def load_documents(data_dir: str) -> list:
    docs = []
    for product in os.listdir(data_dir):
        product_path = os.path.join(data_dir, product)
        if not os.path.isdir(product_path):
            continue
        product_name = product.lower()
        for root, dirs, files in os.walk(product_path):
            for fname in sorted(files):
                if not fname.endswith((".md", ".txt")):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read().strip()
                    if not content:
                        continue
                    rel_path = os.path.relpath(fpath, data_dir)
                    docs.append({
                        "product":  product_name,
                        "filename": rel_path,
                        "content":  content,
                    })
                except Exception as e:
                    print(f"  [warn] Could not read {fpath}: {e}")
    return docs


def _chunk_document(doc: dict) -> list:
    text   = doc["content"]
    chunks = []
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
    if not paragraphs:
        paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 30]
    if not paragraphs:
        paragraphs = [text.strip()]

    prev_heading = ""
    for para in paragraphs:
        first_line = para.split("\n")[0].strip()
        is_heading = (
            len(first_line) < 80 and
            (first_line.endswith(":") or
             re.match(r'^#{1,4}\s', first_line) or
             re.match(r'^[A-Z][A-Z\s&]{4,}$', first_line))
        )
        chunk_text = (prev_heading + "\n" + para).strip() if prev_heading else para
        chunks.append({
            "product":  doc["product"],
            "filename": doc["filename"],
            "text":     chunk_text,
        })
        if is_heading:
            clean = re.sub(r'^#{1,4}\s+', '', first_line).strip()
            prev_heading = clean if len(clean) > 3 else ""
        else:
            prev_heading = ""
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# BM25
# ═══════════════════════════════════════════════════════════════════════════

class BM25:
    def __init__(self, corpus_tokens: list, k1=BM25_K1, b=BM25_B):
        self.k1, self.b = k1, b
        self.N    = len(corpus_tokens)
        self.avgdl = sum(len(d) for d in corpus_tokens) / max(self.N, 1)
        self.df   = defaultdict(int)
        for doc in corpus_tokens:
            for term in set(doc):
                self.df[term] += 1
        self.idf = {
            term: math.log((self.N - freq + 0.5) / (freq + 0.5) + 1)
            for term, freq in self.df.items()
        }
        self.corpus_tokens = corpus_tokens

    def score(self, query_tokens: list, doc_idx: int) -> float:
        doc    = self.corpus_tokens[doc_idx]
        dl     = len(doc)
        tf_map = defaultdict(int)
        for t in doc:
            tf_map[t] += 1
        score = 0.0
        for term in set(query_tokens):
            if term not in tf_map:
                continue
            tf  = tf_map[term]
            idf = self.idf.get(term, 0.0)
            num = tf * (self.k1 + 1)
            den = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * (num / den)
        return score


# ═══════════════════════════════════════════════════════════════════════════
# Strict meaning-check helpers
# ═══════════════════════════════════════════════════════════════════════════

def _detect_query_intent(query: str) -> str:
    """Return the dominant intent label for a query."""
    q = query.lower()
    for spec in INTENT_SPECS:
        if any(re.search(p, q) for p in spec["query_patterns"]):
            return spec["name"]
    return "general"


def _intent_penalty_strict(query: str, chunk_text: str) -> float:
    """
    Returns a hard penalty [0, 1] when the chunk cannot satisfy the query intent.
    Much stricter than v4: requires at least ONE must_have pattern to match.
    """
    q = query.lower()
    c = chunk_text.lower()
    for spec in INTENT_SPECS:
        if any(re.search(p, q) for p in spec["query_patterns"]):
            # Check if chunk has ANY satisfying content
            if not any(re.search(p, c) for p in spec["chunk_must_have"]):
                return spec["hard_penalty"]
    return 0.0


def _topic_coherence(query_tokens: list, chunk_tokens: list, idf: dict) -> float:
    """
    IDF-weighted Jaccard overlap between query and chunk token sets.
    Measures true topical overlap — not just any shared words.
    Tokens common across all docs (low IDF) count less.
    """
    q_set = set(query_tokens)
    c_set = set(chunk_tokens)
    shared = q_set & c_set
    if not q_set:
        return 0.0
    # IDF-weighted intersection over union
    idf_shared = sum(idf.get(t, 1.0) for t in shared)
    idf_union  = sum(idf.get(t, 1.0) for t in q_set | c_set)
    return idf_shared / max(idf_union, 1e-9)


def _has_conflict(query_tokens: list, chunk_tokens: list) -> bool:
    """
    Returns True when the chunk is about a topic that CONFLICTS with the query.
    e.g. query asks to REMOVE something → chunk is about CREATING something.
    """
    q_set = set(query_tokens)
    c_set = set(chunk_tokens)
    for q_signals, c_signals in CONFLICT_PAIRS:
        q_hit = bool(q_set & q_signals)
        c_hit = bool(c_set & c_signals)
        no_bridge = not bool(q_set & c_signals)  # query doesn't mention chunk topic
        if q_hit and c_hit and no_bridge:
            return True
    return False


def _direct_answer_score(query: str, chunk_text: str, query_tokens: list) -> float:
    """
    Core meaning-check: how directly does this chunk answer the query?
    Returns score in [0, 1]. Threshold applied externally.

    Three components:
      a) Exact phrase overlap (bigrams from query appear in chunk)
      b) Key-noun overlap (non-stopword content words)
      c) Semantic action match (same verb class)
    """
    q_lower = query.lower()
    c_lower = chunk_text.lower()

    # a) Bigram phrase overlap
    words = [t for t in query_tokens if len(t) > 3]
    phrase_hits = 0
    for i in range(len(words) - 1):
        phrase = words[i] + " " + words[i + 1]
        if phrase in c_lower:
            phrase_hits += 1
    bigram_score = min(1.0, phrase_hits / max(len(words) - 1, 1))

    # b) Key-noun overlap (top-IDF words from query in chunk)
    q_content = [t for t in query_tokens if len(t) > 3]
    c_content  = set(tokenize(chunk_text))
    noun_hits  = sum(1 for t in q_content if t in c_content)
    noun_score = noun_hits / max(len(q_content), 1)

    # c) Verb/action class alignment
    action_verbs = {
        "remove": ["remov", "delet", "revok", "terminat", "deactivat", "unsubscrib"],
        "add":    ["add", "creat", "invit", "regist", "join"],
        "reset":  ["reset", "forgot", "recover", "unlock", "password"],
        "refund": ["refund", "reimburse", "money back", "chargeback"],
        "view":   ["view", "see", "check", "access", "open", "show"],
        "fix":    ["fix", "resolv", "troubleshoot", "error", "not work", "broken"],
    }
    action_match = 0.0
    for verb_class, stems in action_verbs.items():
        q_has = any(s in q_lower for s in stems)
        c_has = any(s in c_lower for s in stems)
        if q_has and c_has:
            action_match = 0.3
            break
        elif q_has and not c_has:
            # Query wants this action but chunk doesn't discuss it
            action_match = max(action_match, -0.2)

    score = bigram_score * 0.35 + noun_score * 0.45 + action_match * 0.20
    return round(max(0.0, min(1.0, score)), 4)


# ═══════════════════════════════════════════════════════════════════════════
# Answerability
# ═══════════════════════════════════════════════════════════════════════════

def _is_answerable(chunk: dict, query_tokens: list, confidence: float) -> bool:
    if confidence < ANSWERABILITY_THRESH:
        return False
    chunk_lower = chunk["text"].lower()
    q_set  = set(query_tokens)
    c_set  = set(chunk.get("tokens", []))
    shared = q_set & c_set

    has_explanation = any(sig in chunk_lower for sig in EXPLANATORY_SIGNALS)
    if len(shared) < 2 and not (len(shared) == 1 and has_explanation):
        return False
    if not has_explanation:
        return False

    non_generic = [
        line for line in chunk["text"].split("\n")
        if line.strip() and not any(g in line.lower() for g in GENERIC_ONLY_SIGNALS)
    ]
    return bool(non_generic)


def check_answerability(chunks: list, threshold: float = ANSWERABILITY_THRESH) -> tuple:
    if not chunks:
        return False, 0.0, "No chunks retrieved"

    best_conf = chunks[0]["confidence"]
    answerable_chunks = [c for c in chunks if c.get("answerable", False)]

    if not answerable_chunks:
        return False, best_conf, f"No answerable chunks (best conf={best_conf:.4f})"

    top_conf = answerable_chunks[0]["confidence"]

    if top_conf >= CONFIDENCE_REPLY:
        return True, top_conf, f"High confidence ({top_conf:.4f})"
    elif top_conf >= threshold:
        return True, top_conf, f"Acceptable confidence ({top_conf:.4f})"
    else:
        return False, top_conf, f"Confidence too low ({top_conf:.4f} < {threshold})"


# ═══════════════════════════════════════════════════════════════════════════
# Step validation (exported — used by Generator)
# ═══════════════════════════════════════════════════════════════════════════

def is_valid_step(step: str) -> bool:
    """
    Returns False if a step is junk, UI noise, or not actionable.
    Called by Generator before including any step in output.
    """
    s = step.strip()
    if len(s) < 10 or len(s) > 200:
        return False
    s_lower = s.lower()
    for pattern in JUNK_STEP_PATTERNS:
        if re.search(pattern, s_lower):
            return False
    # Must contain at least one real action verb
    action_verbs = [
        "click", "select", "go to", "navigate", "open", "enter", "type",
        "submit", "choose", "enable", "disable", "create", "set", "fill",
        "upload", "download", "check", "verify", "log in", "sign in",
        "remove", "delete", "add", "save", "update", "copy", "press",
        "toggle", "scroll", "tap", "run", "install", "configure",
        "contact", "visit", "follow", "use", "find", "search",
    ]
    if not any(v in s_lower for v in action_verbs):
        return False
    return True


# ═══════════════════════════════════════════════════════════════════════════
# ML Re-ranker
# ═══════════════════════════════════════════════════════════════════════════

def _build_rf_reranker(all_chunks, bm25, tfidf_vec, chunk_matrix, lsa,
                       lsa_chunk_matrix, idf_legacy):
    """
    FAST vectorized RF training — O(N) not O(N²).

    Key change from v4: instead of calling cosine_similarity(q_vec, chunk_matrix)
    N times (one per chunk), we:
      1. Build a single query matrix from all chunk first-sentences at once
      2. Compute the FULL (N_q × N) similarity matrix in one batched matmul
      3. Compute BM25 for all queries using a pre-built term-frequency array

    This reduces index build time from O(N²) to O(N) for large corpora.

    Cap: sample at most RF_TRAIN_CAP chunks to keep training fast on huge corpora.
    """
    RF_TRAIN_CAP = 400   # max source chunks used for training labels

    N = len(all_chunks)

    # ── Step 1: Extract one query sentence per chunk ───────────────────────
    query_texts  = []
    query_tokens = []
    src_indices  = []   # which chunk each query came from

    sample_indices = list(range(N))
    if N > RF_TRAIN_CAP:
        rng = np.random.default_rng(42)
        sample_indices = rng.choice(N, RF_TRAIN_CAP, replace=False).tolist()

    for src_idx in sample_indices:
        chunk = all_chunks[src_idx]
        text  = chunk["text"]
        sents = re.split(r'(?<=[.!?])\s+|\n', text)
        qt    = next((s.strip() for s in sents if len(s.strip()) > 20), "")
        if not qt:
            continue
        toks = tokenize(qt)
        if not toks:
            continue
        query_texts.append(qt)
        query_tokens.append(toks)
        src_indices.append(src_idx)

    if not query_texts:
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit([[0] * 9], [0])
        return rf

    Q = len(query_texts)

    # ── Step 2: Batch TF-IDF cosine — ONE matrix multiply (Q × N) ─────────
    q_matrix    = tfidf_vec.transform(query_texts)          # (Q, vocab)
    # cosine_similarity on sparse is already vectorized
    cos_all     = cosine_similarity(q_matrix, chunk_matrix) # (Q, N)

    # ── Step 3: Batch LSA cosine — ONE matrix multiply ─────────────────────
    q_lsa_all   = normalize(lsa.transform(q_matrix), norm="l2")  # (Q, lsa_dim)
    lsa_all     = q_lsa_all @ lsa_chunk_matrix.T                  # (Q, N)

    # ── Step 4: BM25 — vectorized per-document term frequency ─────────────
    # Build a (Q, N) BM25 score matrix using the BM25 scorer
    # We batch this per query token set to avoid N*Q individual calls.
    # For speed: compute BM25 only for top-cos candidates per query.
    # Full BM25 matrix would be Q*N scorer calls — still manageable for Q<=400, N<=2000

    # Pre-build tf maps for all chunks (once)
    tf_maps = []
    for chunk in all_chunks:
        tf_map = defaultdict(int)
        for t in chunk["tokens"]:
            tf_map[t] += 1
        tf_maps.append(tf_map)

    # ── Step 5: Build training set ─────────────────────────────────────────
    X, y = [], []

    for qi, (src_idx, qt, qtoks) in enumerate(zip(src_indices, query_texts, query_tokens)):
        src_chunk   = all_chunks[src_idx]
        cos_scores  = cos_all[qi]    # (N,)
        lsa_scores  = lsa_all[qi]    # (N,)

        # BM25 for this query — only need top-20 candidates so compute selectively
        # Use cosine pre-filter to get candidates, then compute BM25 only for those
        pre_top_idx = np.argpartition(cos_scores, -min(40, N))[-min(40, N):]
        bm25_top    = np.zeros(N)
        for ci in pre_top_idx:
            bm25_top[ci] = bm25.score(qtoks, ci)
        norm_bm25 = np.minimum(bm25_top / 6.0, 1.0)

        heuristic = cos_scores * 0.5 + norm_bm25 * 0.5
        top3      = set(np.argsort(heuristic)[-3:])
        candidates = list(pre_top_idx)  # only score the pre-filtered 40

        for cand_idx in candidates:
            cand     = all_chunks[cand_idx]
            c_tokens = cand["tokens"]

            coherence  = _topic_coherence(qtoks, c_tokens, idf_legacy)
            direct     = _direct_answer_score(qt, cand["text"], qtoks)
            intent_pen = _intent_penalty_strict(qt, cand["text"])
            conflict   = 1.0 if _has_conflict(qtoks, c_tokens) else 0.0
            prod_match = 1.0 if cand["product"] == src_chunk["product"] else 0.0
            len_norm   = min(1.0, len(c_tokens) / 100.0)

            X.append([
                float(norm_bm25[cand_idx]),
                float(cos_scores[cand_idx]),
                float(lsa_scores[cand_idx]),
                coherence,
                direct,
                prod_match,
                len_norm,
                intent_pen,
                conflict,
            ])
            y.append(1 if cand_idx in top3 else 0)

    if not X:
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit([[0] * 9], [0])
        return rf

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X, y)
    return rf


# ═══════════════════════════════════════════════════════════════════════════
# Index building
# ═══════════════════════════════════════════════════════════════════════════

def build_tfidf_index(docs: list) -> dict:
    all_chunks = []
    for doc in docs:
        for chunk in _chunk_document(doc):
            chunk["tokens"]     = tokenize(chunk["text"])
            chunk["raw_tokens"] = tokenize_raw(chunk["text"])
            all_chunks.append(chunk)

    N = len(all_chunks)

    corpus_tokens = [c["tokens"] for c in all_chunks]
    bm25 = BM25(corpus_tokens)

    chunk_texts = [c["text"] for c in all_chunks]
    tfidf_vec   = TfidfVectorizer(
        max_features=10000,
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=1,
        strip_accents="unicode",
        analyzer="word",
    )
    chunk_matrix = tfidf_vec.fit_transform(chunk_texts)

    n_comp = min(LSA_COMPONENTS, N - 1, chunk_matrix.shape[1] - 1)
    n_comp = max(n_comp, 1)
    lsa    = TruncatedSVD(n_components=n_comp, random_state=42)
    lsa_matrix = normalize(lsa.fit_transform(chunk_matrix), norm="l2")

    # IDF for coherence scoring
    df_map = defaultdict(int)
    for chunk in all_chunks:
        for t in set(chunk["tokens"]):
            df_map[t] += 1
    idf_legacy = {t: math.log((N + 1) / (freq + 1)) + 1 for t, freq in df_map.items()}

    rf_reranker = _build_rf_reranker(
        all_chunks, bm25, tfidf_vec, chunk_matrix, lsa, lsa_matrix, idf_legacy
    )

    return {
        "chunks":       all_chunks,
        "bm25":         bm25,
        "tfidf_vec":    tfidf_vec,
        "chunk_matrix": chunk_matrix,
        "lsa":          lsa,
        "lsa_matrix":   lsa_matrix,
        "rf_reranker":  rf_reranker,
        "idf":          idf_legacy,
        "N":            N,
        "doc_count":    len(docs),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Confidence computation
# ═══════════════════════════════════════════════════════════════════════════

def _compute_confidence(bm25_score, cosine_score, lsa_score, coherence,
                        direct_score, rf_score, intent_penalty, has_conflict,
                        is_target_product) -> float:
    """
    v5 weighted confidence — direct_score and coherence now carry real weight.

    Weights:
      RF re-ranker    30%  (ML signal)
      direct_score    25%  (meaning-match — most important semantic gate)
      cosine TF-IDF   18%  (topic alignment)
      BM25 norm       12%  (term importance)
      coherence       10%  (IDF-weighted topic overlap)
      LSA cosine       5%  (latent semantic / synonyms)
    """
    norm_bm25 = min(1.0, bm25_score / 6.0)

    conf = (
        rf_score      * 0.30
        + direct_score  * 0.25
        + cosine_score  * 0.18
        + norm_bm25     * 0.12
        + coherence     * 0.10
        + lsa_score     * 0.05
        - intent_penalty * 0.55   # harder penalty
        - (0.35 if has_conflict else 0.0)
    )
    if not is_target_product:
        conf *= 0.50
    return round(max(0.0, min(1.0, conf)), 4)


# ═══════════════════════════════════════════════════════════════════════════
# Main search
# ═══════════════════════════════════════════════════════════════════════════

def search(query: str, index: dict, product_filter: str = None, top_k: int = 15) -> tuple:
    """
    v5 hybrid retrieval with strict meaning checks.
    Returns (results_list, stats_dict).

    Pipeline:
      1. TF-IDF cosine + BM25 + LSA pre-score
      2. Pre-filter: remove clearly off-topic chunks
      3. RF re-ranking on filtered candidates
      4. Strict meaning checks: conflict + coherence + direct_answer
      5. Intent penalty
      6. Final confidence blend + answerability flag
      7. Task-aware filtering (NEW)
      8. Document type filtering (NEW)
    """
    query_tokens = tokenize(query)
    intent       = _detect_query_intent(query)
    
    # NEW: Task extraction for task-aware filtering
    task = extract_task_from_query(query)

    q_vec        = index["tfidf_vec"].transform([query])
    cosine_scores = cosine_similarity(q_vec, index["chunk_matrix"])[0]

    q_lsa        = normalize(index["lsa"].transform(q_vec), norm="l2")
    lsa_scores   = cosine_similarity(q_lsa, index["lsa_matrix"])[0]

    N = len(index["chunks"])

    # Fast BM25: pre-filter via cosine, then BM25 only on candidates
    PRE_K = min(N, max(60, int(N * 0.30)))
    pre_cos_idx = np.argpartition(cosine_scores, -PRE_K)[-PRE_K:]
    bm25_all = np.zeros(N, dtype=np.float32)
    for i in pre_cos_idx:
        bm25_all[i] = index["bm25"].score(query_tokens, int(i))

    pre_combined = cosine_scores * 0.5 + np.minimum(bm25_all / 6.0, 1.0) * 0.5
    pre_idx = np.where(
        (cosine_scores >= SEMANTIC_THRESHOLD * 0.5) |
        (bm25_all >= 0.15) |
        (pre_combined >= 0.04)
    )[0]
    discarded_semantic = N - len(pre_idx)

    # RF probabilities on filtered candidates
    if len(pre_idx) > 0:
        rf_feats = []
        idf = index["idf"]
        for i in pre_idx:
            chunk    = index["chunks"][i]
            c_tokens = chunk["tokens"]
            coherence   = _topic_coherence(query_tokens, c_tokens, idf)
            direct      = _direct_answer_score(query, chunk["text"], query_tokens)
            intent_pen  = _intent_penalty_strict(query, chunk["text"])
            conflict    = 1.0 if _has_conflict(query_tokens, c_tokens) else 0.0
            prod_match  = 1.0 if (product_filter is None or
                                   chunk["product"] == (product_filter or "").lower()) else 0.0
            len_norm    = min(1.0, len(c_tokens) / 100.0)
            rf_feats.append([
                min(1.0, float(bm25_all[i]) / 6.0),
                float(cosine_scores[i]),
                float(lsa_scores[i]),
                coherence,
                direct,
                prod_match,
                len_norm,
                intent_pen,
                conflict,
            ])

        rf_arr  = np.array(rf_feats, dtype=np.float32)
        rf_raw  = index["rf_reranker"].predict_proba(rf_arr)
        rf_probs = rf_raw[:, 1] if rf_raw.shape[1] >= 2 else (
            np.minimum(bm25_all[pre_idx] / 6.0, 1.0) * 0.5 + cosine_scores[pre_idx] * 0.5
        )
    else:
        pre_idx  = np.arange(N)
        rf_probs = np.zeros(N)

    # Score all filtered candidates with full meaning checks
    scored = []
    idf    = index["idf"]
    for enum_i, idx in enumerate(pre_idx):
        chunk    = index["chunks"][idx]
        c_tokens = chunk["tokens"]

        bm25_s   = float(bm25_all[idx])
        cosine_s = float(cosine_scores[idx])
        lsa_s    = float(lsa_scores[idx])
        coherence= _topic_coherence(query_tokens, c_tokens, idf)
        direct   = _direct_answer_score(query, chunk["text"], query_tokens)
        i_pen    = _intent_penalty_strict(query, chunk["text"])
        conflict = _has_conflict(query_tokens, c_tokens)
        rf_s     = float(rf_probs[enum_i])
        is_target= (product_filter is None or
                    chunk["product"] == (product_filter or "").lower())

# ── STRICT MEANING GATE ────────────────────────────────────────
        # Discard chunk immediately if it clearly conflicts or has
        # near-zero topical coherence — don't waste confidence budget.
        if conflict:
            continue
        if coherence < TOPIC_COHERENCE_FLOOR and cosine_s < SEMANTIC_THRESHOLD:
            continue
        
        # ── TASK-AWARE FILTERING (NEW) ───────────────────────────────────────
        # Task must match: action AND (if detected) object
        if task and task.get("action") and not matches_task(chunk["text"], task):
            continue
        
        # ── DOCUMENT TYPE FILTER (NEW) ────────────────────────────────
        # Discard API metadata, config, or heading-only chunks
        chunk_type = get_chunk_type(chunk["text"])
        if chunk_type in ("API_METADATA", "CONFIG", "HEADING_ONLY"):
            continue

        conf = _compute_confidence(
            bm25_s, cosine_s, lsa_s, coherence, direct,
            rf_s, i_pen, conflict, is_target
        )

        # ── Post-score meaning gate ────────────────────────────────────
        # Even after confidence blending, if direct answer score is
        # very low, cap confidence so it can't accidentally reply.
        if direct < 0.08 and coherence < TOPIC_COHERENCE_FLOOR:
            conf = min(conf, ANSWERABILITY_THRESH * 0.8)

        combined = bm25_s * 0.4 + cosine_s * 0.4 + (coherence * 0.2)
        if not is_target:
            combined *= 0.5

        answerable = _is_answerable(chunk, query_tokens, conf)

        scored.append({
            "chunk":          chunk,
            "score":          combined,
            "bm25_score":     bm25_s,
            "cosine_score":   cosine_s,
            "semantic_score": cosine_s,
            "lsa_score":      lsa_s,
            "rf_score":       rf_s,
            "coherence":      coherence,
            "direct_score":   direct,
            "confidence":     conf,
            "answerable":     answerable,
        })

    scored.sort(key=lambda x: (x["confidence"], x["score"]), reverse=True)

    answerable_count = sum(1 for s in scored if s["answerable"])
    non_zero         = sum(1 for s in scored if s["score"] > 0)

    stats = {
        "total_chunks_in_index":     index["N"],
        "total_docs_in_index":       index.get("doc_count", "?"),
        "chunks_evaluated":          N,
        "chunks_discarded_semantic": discarded_semantic,
        "chunks_discarded_meaning":  N - len(pre_idx) - len(scored),
        "chunks_with_nonzero_score": non_zero,
        "answerable_chunks":         answerable_count,
        "product_filter":            product_filter or "none",
        "query_tokens":              query_tokens,
        "query_intent":              intent,
        "top_confidence":            scored[0]["confidence"] if scored else 0.0,
    }

    return scored[:top_k], stats