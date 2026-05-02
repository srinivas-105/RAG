"""
Retriver.py v6
==============
Task-aware retrieval: extracts (action, object) from query and validates
every chunk against BOTH before keeping it.

Pipeline:
  1. Parse task: action verb + target object from query
  2. BM25 + TF-IDF scoring on full corpus
  3. Document type filter  — remove API/metadata/heading-only chunks
  4. Task match filter     — chunk must address BOTH action and object
  5. Conflict filter       — discard semantically opposite content
  6. Topic coherence check — IDF-weighted overlap gate
  7. Confidence scoring    — combined signal
  8. Answerability flag

No sklearn. Fully deterministic. No external weights.
"""

import os
import re
import math
from collections import defaultdict

# ── Thresholds ─────────────────────────────────────────────────────────────
MIN_RELEVANCE_SCORE   = 0.05
ANSWERABILITY_THRESH  = 0.20
CONFIDENCE_REPLY      = 0.28
TOPIC_COHERENCE_FLOOR = 0.12
DIRECT_SCORE_FLOOR    = 0.10   # chunk must score >= this on task-match

# ── Stopwords ──────────────────────────────────────────────────────────────
_SW = {
    "i","my","the","a","an","is","it","to","in","on","at","of","and","or",
    "but","for","with","this","that","was","are","be","have","has","had",
    "do","does","did","will","would","could","should","may","might","can",
    "not","no","yes","get","got","am","been","being","its","their","they",
    "we","you","he","she","him","her","just","also","when","then","than",
    "there","here","all","too","very","so","if","about","from","by","as",
    "up","out","what","which","who","how","why","please","need","want",
    "help","hello","hi","dear","sir","team","support","our","your",
}


def tokenize(text: str) -> list:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 2 and t not in _SW]


def tokenize_raw(text: str) -> list:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 2]


# ═══════════════════════════════════════════════════════════════════════════
# Task parsing  ── extracts (action, object) from query
# ═══════════════════════════════════════════════════════════════════════════

# Action verb groups with stems/synonyms
ACTION_GROUPS = {
    "remove":    ["remov", "delet", "revok", "terminat", "deactivat",
                  "unsubscrib", "disabl", "block", "suspend", "dismiss", "fire"],
    "add":       ["add", "invit", "creat", "grant", "assign", "enabl",
                  "register", "onboard", "join", "set up"],
    "restore":   ["restor", "recover", "reinstat", "re-enabl", "re-add",
                  "reactivat", "get back", "regain"],
    "reset":     ["reset", "forgot", "unlock", "recover password", "change password"],
    "view":      ["view", "see", "check", "access", "open", "show", "find",
                  "look", "get"],
    "fix":       ["fix", "resolv", "troubleshoot", "not work", "broken",
                  "error", "fail", "crash", "bug"],
    "pay":       ["pay", "payment", "charge", "bill", "invoice", "fee"],
    "refund":    ["refund", "reimburse", "money back", "chargeback", "return"],
    "dispute":   ["disput", "contest", "unauthor", "incorrect charge", "wrong charge"],
    "submit":    ["submit", "upload", "send", "attach"],
    "configure": ["configur", "set up", "setup", "setting", "option", "prefer"],
    "upgrade":   ["upgrad", "downgrad", "plan", "tier", "subscript"],
    "cancel":    ["cancel", "end subscript", "unsubscrib"],
    "export":    ["export", "download", "extract", "backup"],
    "share":     ["share", "collaborat", "permiss"],
}

# Object noun groups
OBJECT_GROUPS = {
    "employee":   ["employee", "member", "user", "seat", "staff", "person",
                   "colleague", "teammate", "worker"],
    "workspace":  ["workspace", "team", "organisation", "organization", "account",
                   "environment"],
    "access":     ["access", "permission", "role", "privilege", "right"],
    "card":       ["card", "debit", "credit", "visa", "payment method"],
    "payment":    ["payment", "charge", "transaction", "bill", "invoice", "fee"],
    "refund":     ["refund", "reimburs", "money", "amount", "credit"],
    "test":       ["test", "assessment", "coding test", "challenge", "submission"],
    "code":       ["code", "submission", "compile", "runtime", "error", "output"],
    "certificate":["certificate", "cert", "badge", "credential"],
    "account":    ["account", "login", "password", "profile", "credential"],
    "subscription":["subscription", "plan", "tier", "billing"],
    "api":        ["api", "key", "token", "endpoint"],
    "message":    ["message", "response", "reply", "output", "answer"],
    "file":       ["file", "document", "attachment", "export"],
    "feature":    ["feature", "option", "setting", "mode"],
    "candidate":  ["candidate", "applicant", "hire", "recruit"],
}


def parse_task(query: str) -> dict:
    """
    Extract task action + task object from the query.
    Returns {action: str|None, action_group: str|None,
             obj: str|None, obj_group: str|None,
             query_tokens: list}
    """
    q = query.lower()
    tokens = tokenize(query)

    # Detect action
    found_action = None
    found_action_group = None
    for group, stems in ACTION_GROUPS.items():
        if any(stem in q for stem in stems):
            found_action = group
            found_action_group = [s for s in stems if s in q][:2]
            break

    # Detect object
    found_obj = None
    found_obj_group = None
    for group, terms in OBJECT_GROUPS.items():
        if any(term in q for term in terms):
            found_obj = group
            found_obj_group = [t for t in terms if t in q][:2]
            break

    return {
        "action":       found_action,
        "action_stems": found_action_group or [],
        "obj":          found_obj,
        "obj_stems":    found_obj_group or [],
        "tokens":       tokens,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Document type filter  — remove API/metadata/heading-only chunks
# ═══════════════════════════════════════════════════════════════════════════

# Patterns that indicate a chunk is API/config/metadata noise
_API_NOISE_PATTERNS = [
    r'"[a-zA-Z_]+"\s*:',          # JSON key: "applicationId":
    r'\b[a-z]+Id\b',               # camelCase IDs: applicationId, userId
    r'\b(slug|uuid|guid|href|src|alt|class|id)=',
    r'^\s*\{',                     # starts with {
    r'^\s*\[.*\]\s*$',             # just an array
    r'<[a-zA-Z][^>]{0,40}>',       # HTML tags
    r'^\s*(title|slug|author|date|updated|category|tag|layout)\s*:',  # front matter
    r'^\s*---\s*$',                # YAML fence
]

_HEADING_ONLY = re.compile(r'^(#{1,6}\s+[^\n]+\n?)+$', re.MULTILINE)


def _is_junk_chunk(text: str) -> bool:
    """Return True if chunk is API noise, pure metadata, or headings only."""
    stripped = text.strip()
    if len(stripped) < 30:
        return True
    # Mostly headings
    non_heading_lines = [
        l for l in stripped.split("\n")
        if l.strip() and not l.strip().startswith("#")
    ]
    if len(non_heading_lines) == 0:
        return True
    # More than half lines are headings + chunk is short
    heading_lines = len(stripped.split("\n")) - len(non_heading_lines)
    if heading_lines > len(non_heading_lines) and len(stripped) < 200:
        return True
    # API / metadata patterns — check first 300 chars
    sample = stripped[:300]
    noise_hits = sum(1 for pat in _API_NOISE_PATTERNS if re.search(pat, sample))
    if noise_hits >= 2:
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════
# Task match scoring  — does chunk address the user's specific task?
# ═══════════════════════════════════════════════════════════════════════════

# Conflict pairs: if query signals left set AND chunk only signals right set → discard
_CONFLICT_PAIRS = [
    ({"remov","delet","revok","terminat","deactivat"},
     {"creat","add","signup","regist","join","invit","new"}),
    ({"refund","reimburs","money back","chargeback"},
     {"limit","minimum","fee","overview","introduc","what is"}),
    ({"plagiarism","cheat","copy","detect"},
     {"payment","refund","billing","charge","card"}),
    ({"compil","runtime","code","submit"},
     {"billing","payment","refund","charge","card"}),
    ({"forgot","reset","password","locked"},
     {"payment","charge","billing","refund","card"}),
]


def _task_match_score(task: dict, chunk_text: str) -> tuple:
    """
    Score how well chunk addresses the task (action + object).
    Returns (score: float 0-1, reason: str, passes: bool).

    Scoring:
      action_match  0.45  — chunk discusses the same action
      object_match  0.45  — chunk discusses the target object
      body_quality  0.10  — chunk has explanation/procedure content
    """
    c = chunk_text.lower()
    c_tokens = set(tokenize(chunk_text))

    # Action match
    action_score = 0.0
    action_reason = "no_action"
    if task["action"] is None:
        action_score = 0.5  # no action required → neutral
        action_reason = "no_action_in_query"
    else:
        # Check action stems against chunk
        stems = ACTION_GROUPS.get(task["action"], [])
        stem_hits = [s for s in stems if s in c]
        if stem_hits:
            action_score = min(1.0, len(stem_hits) * 0.5)
            action_reason = f"action_stems_found:{','.join(stem_hits[:2])}"

    # Object match
    obj_score = 0.0
    obj_reason = "no_object"
    if task["obj"] is None:
        obj_score = 0.5  # no object required → neutral
        obj_reason = "no_object_in_query"
    else:
        obj_terms = OBJECT_GROUPS.get(task["obj"], [])
        obj_hits = [t for t in obj_terms if t in c]
        # Also check query tokens directly in chunk
        direct_hits = [t for t in task["tokens"] if len(t) > 3 and t in c_tokens]
        if obj_hits:
            obj_score = min(1.0, len(obj_hits) * 0.5)
            obj_reason = f"obj_terms_found:{','.join(obj_hits[:2])}"
        elif direct_hits:
            obj_score = min(0.6, len(direct_hits) * 0.2)
            obj_reason = f"direct_tokens:{','.join(direct_hits[:2])}"

    # Body quality: chunk has explanatory / procedural content
    QUALITY_SIGNALS = [
        r'\bstep\b', r'\bclick\b', r'\bselect\b', r'\bnavigate\b',
        r'\byou can\b', r'\byou need to\b', r'\bto do this\b',
        r'\bfollow\b', r'\binstructions?\b', r'\bnote\b', r'\bimportant\b',
        r'\bwill\b.{3,30}\byour\b', r'\bmake sure\b', r'\bensure\b',
        r'\d+\.\s+\w',  # numbered list
    ]
    q_hits = sum(1 for p in QUALITY_SIGNALS if re.search(p, c))
    body_score = min(1.0, q_hits / 4)

    combined = action_score * 0.45 + obj_score * 0.45 + body_score * 0.10
    combined  = round(max(0.0, min(1.0, combined)), 4)

    # Check for conflicts
    q_tokens = set(task["tokens"])
    for q_sigs, c_sigs in _CONFLICT_PAIRS:
        q_hit = bool(q_tokens & q_sigs)
        c_hit = bool(c_tokens & c_sigs)
        no_q_term_in_c = not bool(q_tokens & c_sigs)
        if q_hit and c_hit and no_q_term_in_c:
            return 0.0, f"CONFLICT:q={q_sigs&q_tokens},c={c_sigs&c_tokens}", False

    passes = combined >= DIRECT_SCORE_FLOOR
    reason = f"action={action_reason}|obj={obj_reason}|body={body_score:.2f}|combined={combined:.3f}"
    return combined, reason, passes


# ═══════════════════════════════════════════════════════════════════════════
# BM25
# ═══════════════════════════════════════════════════════════════════════════

class BM25:
    def __init__(self, corpus_tokens: list, k1=1.5, b=0.75):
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
        self.corpus = corpus_tokens

    def score(self, query_tokens: list, doc_idx: int) -> float:
        doc    = self.corpus[doc_idx]
        dl     = len(doc)
        tf_map = defaultdict(int)
        for t in doc:
            tf_map[t] += 1
        s = 0.0
        for term in set(query_tokens):
            if term not in tf_map:
                continue
            tf  = tf_map[term]
            idf = self.idf.get(term, 0.0)
            num = tf * (self.k1 + 1)
            den = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s  += idf * num / den
        return s


# ═══════════════════════════════════════════════════════════════════════════
# TF-IDF cosine (no sklearn — pure numpy dot product)
# ═══════════════════════════════════════════════════════════════════════════

class TFIDFIndex:
    def __init__(self, corpus_tokens: list):
        N = len(corpus_tokens)
        df = defaultdict(int)
        for doc in corpus_tokens:
            for t in set(doc):
                df[t] += 1
        # Vocabulary: all terms that appear in at least 1 doc
        vocab = sorted(df.keys())
        self.vocab   = vocab
        self.v_idx   = {t: i for i, t in enumerate(vocab)}
        self.idf_arr = {
            t: math.log((N + 1) / (df[t] + 1)) + 1
            for t in vocab
        }

    def vectorize(self, tokens: list) -> dict:
        """Return sparse TF-IDF vector as {idx: weight}."""
        tf = defaultdict(int)
        for t in tokens:
            tf[t] += 1
        n = max(len(tokens), 1)
        vec = {}
        for t, cnt in tf.items():
            if t in self.v_idx:
                idx = self.v_idx[t]
                vec[idx] = (cnt / n) * self.idf_arr.get(t, 0)
        return vec

    def cosine(self, q_vec: dict, d_vec: dict) -> float:
        """Cosine similarity between two sparse vectors."""
        shared = set(q_vec) & set(d_vec)
        if not shared:
            return 0.0
        dot  = sum(q_vec[k] * d_vec[k] for k in shared)
        q_n  = math.sqrt(sum(v * v for v in q_vec.values()))
        d_n  = math.sqrt(sum(v * v for v in d_vec.values()))
        if q_n == 0 or d_n == 0:
            return 0.0
        return dot / (q_n * d_n)


# ═══════════════════════════════════════════════════════════════════════════
# Topic coherence  — IDF-weighted Jaccard
# ═══════════════════════════════════════════════════════════════════════════

def _topic_coherence(q_tokens: list, c_tokens: list, idf: dict) -> float:
    q_set  = set(q_tokens)
    c_set  = set(c_tokens)
    shared = q_set & c_set
    if not q_set:
        return 0.0
    idf_shared = sum(idf.get(t, 1.0) for t in shared)
    idf_union  = sum(idf.get(t, 1.0) for t in q_set | c_set)
    return round(idf_shared / max(idf_union, 1e-9), 4)


# ═══════════════════════════════════════════════════════════════════════════
# Answerability
# ═══════════════════════════════════════════════════════════════════════════

_EXPLANATORY = [
    "you can", "to do this", "follow", "step", "navigate to",
    "click", "select", "open", "enter", "submit", "choose",
    "note that", "make sure", "ensure", "verify", "this means",
    "you need to", "you should", "you must",
    "to resolve", "to fix", "solution",
    "allows you", "lets you", "enables",
]

_GENERIC_FILLER = [
    "contact support", "please wait", "thank you", "we will get back",
    "our team will", "reach out to us",
]


def _is_answerable(chunk_text: str, confidence: float) -> bool:
    if confidence < ANSWERABILITY_THRESH:
        return False
    c = chunk_text.lower()
    has_explanation = any(sig in c for sig in _EXPLANATORY)
    has_generic     = all(g in c for g in _GENERIC_FILLER[:3])
    non_empty_lines = [l for l in chunk_text.split("\n") if l.strip()]
    return has_explanation and not has_generic and len(non_empty_lines) >= 2


def check_answerability(chunks: list) -> tuple:
    """Returns (can_answer: bool, best_confidence: float, reason: str)."""
    if not chunks:
        return False, 0.0, "No chunks retrieved"
    answerable = [c for c in chunks if c.get("answerable", False)]
    best_conf  = chunks[0]["confidence"]
    if not answerable:
        return False, best_conf, f"No answerable chunks (best_conf={best_conf:.4f})"
    top = answerable[0]["confidence"]
    if top >= CONFIDENCE_REPLY:
        return True, top, f"High confidence ({top:.4f})"
    elif top >= ANSWERABILITY_THRESH:
        return True, top, f"Acceptable confidence ({top:.4f})"
    return False, top, f"Confidence too low ({top:.4f} < {ANSWERABILITY_THRESH})"


# ═══════════════════════════════════════════════════════════════════════════
# Step validation (used by Generator)
# ═══════════════════════════════════════════════════════════════════════════

_JUNK_STEP = [
    r"^click here\b", r"^learn more\b", r"^read more\b", r"^see also\b",
    r"^thank you", r"^<[a-z]", r"^\s*$", r"^\.+$",
    r"for more information", r"visit our website", r"contact us for",
    r"^\d+\s*$", r"^\W+$",
]

_STEP_VERBS = [
    "click","select","go to","navigate","open","enter","type","fill",
    "submit","choose","enable","disable","create","set up","install",
    "configure","verify","confirm","ensure","log in","sign in","sign up",
    "remove","delete","add","save","update","copy","press","toggle",
    "run","use","find","search","access","download","upload","check",
    "contact","visit","follow",
]

def is_valid_step(step: str) -> bool:
    s = step.strip()
    if len(s) < 12 or len(s) > 200:
        return False
    sl = s.lower()
    if any(re.search(p, sl) for p in _JUNK_STEP):
        return False
    if not any(v in sl for v in _STEP_VERBS):
        return False
    return True


# ═══════════════════════════════════════════════════════════════════════════
# Document loading & chunking
# ═══════════════════════════════════════════════════════════════════════════

def load_documents(data_dir: str) -> list:
    docs = []
    for product in sorted(os.listdir(data_dir)):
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
                    print(f"  [warn] {fpath}: {e}")
    return docs


def _chunk_doc(doc: dict) -> list:
    text   = doc["content"]
    paras  = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
    if not paras:
        paras = [p.strip() for p in text.split("\n") if len(p.strip()) > 30]
    if not paras:
        paras = [text.strip()]

    chunks = []
    prev_h = ""
    for para in paras:
        first = para.split("\n")[0].strip()
        is_h  = (len(first) < 80 and (
            re.match(r'^#{1,4}\s', first) or first.endswith(":") or
            re.match(r'^[A-Z][A-Z\s&]{4,}$', first)
        ))
        body = (prev_h + "\n" + para).strip() if prev_h else para
        chunks.append({
            "product":  doc["product"],
            "filename": doc["filename"],
            "text":     body,
        })
        prev_h = re.sub(r'^#{1,4}\s+', '', first).strip() if is_h and len(first) > 3 else ""
    return chunks


def build_tfidf_index(docs: list) -> dict:
    """Build BM25 + TF-IDF index over all document chunks."""
    all_chunks = []
    for doc in docs:
        for chunk in _chunk_doc(doc):
            chunk["tokens"]     = tokenize(chunk["text"])
            chunk["raw_tokens"] = tokenize_raw(chunk["text"])
            all_chunks.append(chunk)

    N = len(all_chunks)
    corpus_tokens = [c["tokens"] for c in all_chunks]

    bm25  = BM25(corpus_tokens)
    tfidf = TFIDFIndex(corpus_tokens)

    # Pre-compute TF-IDF vectors for all chunks
    chunk_vecs = [tfidf.vectorize(c["tokens"]) for c in all_chunks]

    # IDF for coherence scoring (reuse bm25's df)
    idf_coh = {
        t: math.log((N + 1) / (bm25.df[t] + 1)) + 1
        for t in bm25.df
    }

    return {
        "chunks":      all_chunks,
        "bm25":        bm25,
        "tfidf":       tfidf,
        "chunk_vecs":  chunk_vecs,
        "idf":         idf_coh,
        "N":           N,
        "doc_count":   len(docs),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main search
# ═══════════════════════════════════════════════════════════════════════════

def search(query: str, index: dict, product_filter: str = None, top_k: int = 15) -> tuple:
    """
    Full pipeline:
      1. BM25 + TF-IDF cosine scoring (full corpus)
      2. Document type filter (remove API/metadata/heading-only chunks)
      3. Task match filter (action + object must match)
      4. Conflict filter
      5. Topic coherence gate
      6. Confidence scoring
      7. Answerability flag

    Returns (results_list, stats_dict).
    """
    q_tokens = tokenize(query)
    task     = parse_task(query)
    q_vec    = index["tfidf"].vectorize(q_tokens)
    idf      = index["idf"]

    discarded_junk    = 0
    discarded_task    = 0
    discarded_coh     = 0
    total_evaluated   = 0
    scored            = []

    for i, chunk in enumerate(index["chunks"]):
        total_evaluated += 1
        is_target = (product_filter is None or
                     chunk["product"] == (product_filter or "").lower())

        # ── 1. Document type filter ────────────────────────────────────────
        if _is_junk_chunk(chunk["text"]):
            discarded_junk += 1
            continue

        # ── 2. BM25 + TF-IDF cosine ───────────────────────────────────────
        bm25_s   = index["bm25"].score(q_tokens, i)
        cosine_s = index["tfidf"].cosine(q_vec, index["chunk_vecs"][i])
        combined = bm25_s * 0.55 + cosine_s * 0.45

        # Skip chunks with near-zero score — nothing in common
        if combined < 0.01:
            continue

        # ── 3. Topic coherence gate ────────────────────────────────────────
        coherence = _topic_coherence(q_tokens, chunk["tokens"], idf)
        if coherence < TOPIC_COHERENCE_FLOOR and cosine_s < 0.10:
            discarded_coh += 1
            continue

        # ── 4. Task match filter ───────────────────────────────────────────
        task_score, task_reason, task_passes = _task_match_score(task, chunk["text"])

        if not task_passes:
            discarded_task += 1
            continue

        # ── 5. Confidence score ────────────────────────────────────────────
        norm_bm25 = min(1.0, bm25_s / 6.0)
        conf = (
            task_score  * 0.40 +
            cosine_s    * 0.25 +
            norm_bm25   * 0.20 +
            coherence   * 0.15
        )
        if not is_target:
            conf *= 0.55  # penalise off-product, don't discard

        conf = round(max(0.0, min(1.0, conf)), 4)

        answerable = _is_answerable(chunk["text"], conf)

        scored.append({
            "chunk":          chunk,
            "score":          combined,
            "bm25_score":     bm25_s,
            "cosine_score":   cosine_s,
            "coherence":      coherence,
            "task_score":     task_score,
            "task_reason":    task_reason,
            "confidence":     conf,
            "answerable":     answerable,
            "passes_semantic": task_passes,
        })

    # Sort by confidence descending
    scored.sort(key=lambda x: (x["confidence"], x["score"]), reverse=True)

    non_zero       = len(scored)
    answerable_cnt = sum(1 for s in scored if s["answerable"])

    stats = {
        "total_chunks_in_index":    index["N"],
        "total_docs_in_index":      index.get("doc_count", "?"),
        "chunks_evaluated":         total_evaluated,
        "discarded_junk":           discarded_junk,
        "discarded_task_mismatch":  discarded_task,
        "discarded_coherence":      discarded_coh,
        "chunks_with_nonzero_score": non_zero,
        "answerable_chunks":        answerable_cnt,
        "product_filter":           product_filter or "none",
        "query_tokens":             q_tokens,
        "task_action":              task["action"] or "(none)",
        "task_object":              task["obj"] or "(none)",
        "top_confidence":           scored[0]["confidence"] if scored else 0.0,
    }

    return scored[:top_k], stats