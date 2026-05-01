"""
Retriver.py — BM25 + TF-IDF + LSA + RF retrieval engine.
v5 — Stateless. Returns scored chunks with full transparency.
NOTE: Filename 'Retriver.py' (one 'e') is intentional — matches all imports.
"""

import os, re, math, pickle
import numpy as np
from collections import Counter

# ── Thresholds (imported by Decision.py and Generator.py) ─────────────────
MIN_RELEVANCE_SCORE   = 0.05
ANSWERABILITY_THRESH  = 0.25
CONFIDENCE_REPLY      = 0.45
SEMANTIC_THRESHOLD    = 0.08
TOPIC_COHERENCE_FLOOR = 0.06

# ── Text helpers ───────────────────────────────────────────────────────────
_STOPWORDS = {
    "i","my","the","a","an","is","it","to","in","on","at","of","and","or",
    "but","for","with","this","that","was","are","be","have","has","had",
    "do","does","did","will","would","could","should","may","might","can",
    "not","no","yes","get","got","am","been","being","its","their","they",
    "we","you","he","she","him","her","just","also","when","then","than",
    "there","here","all","too","very","so","if","up","about","into","more",
    "what","how","why","which","who","where","your","our","any","some",
    "from","by","as","use","used","using","want","need","try","tried",
    "now","please","thank","thanks","hello","hi","hey",
}

def _tokenize(text: str) -> list:
    tokens = re.findall(r'\b[a-z][a-z0-9]{1,}\b', text.lower())
    return [t for t in tokens if t not in _STOPWORDS]

def _sentences(text: str) -> list:
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n', text) if len(s.strip()) > 20]

# ── BM25 ───────────────────────────────────────────────────────────────────
class BM25:
    def __init__(self, corpus_tokens: list, k1=1.5, b=0.75):
        self.k1 = k1
        self.b  = b
        self.N  = len(corpus_tokens)
        self.avgdl = sum(len(d) for d in corpus_tokens) / max(self.N, 1)
        self.df = {}
        self.corpus = corpus_tokens
        for doc in corpus_tokens:
            for term in set(doc):
                self.df[term] = self.df.get(term, 0) + 1

    def score(self, doc_tokens: list, query_tokens: list) -> float:
        dl  = len(doc_tokens)
        tf  = Counter(doc_tokens)
        sc  = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            idf = math.log((self.N - self.df.get(term, 0) + 0.5) /
                           (self.df.get(term, 0) + 0.5) + 1)
            num = tf[term] * (self.k1 + 1)
            den = tf[term] + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
            sc += idf * num / max(den, 1e-9)
        return sc

# ── TF-IDF cosine ──────────────────────────────────────────────────────────
def _build_tfidf_matrix(corpus_tokens: list):
    vocab = {}
    for doc in corpus_tokens:
        for t in set(doc):
            if t not in vocab:
                vocab[t] = len(vocab)
    V = len(vocab)
    N = len(corpus_tokens)
    df = np.zeros(V)
    for doc in corpus_tokens:
        for t in set(doc):
            if t in vocab:
                df[vocab[t]] += 1
    idf = np.log((N + 1) / (df + 1)) + 1.0
    mat = np.zeros((N, V), dtype=np.float32)
    for i, doc in enumerate(corpus_tokens):
        tf = Counter(doc)
        for t, cnt in tf.items():
            if t in vocab:
                mat[i, vocab[t]] = (1 + math.log(cnt)) * idf[vocab[t]]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1
    mat /= norms
    return mat, vocab, idf

def _query_vec(query_tokens: list, vocab: dict, idf: np.ndarray) -> np.ndarray:
    V = len(vocab)
    vec = np.zeros(V, dtype=np.float32)
    tf = Counter(query_tokens)
    for t, cnt in tf.items():
        if t in vocab:
            vec[vocab[t]] = (1 + math.log(cnt)) * idf[vocab[t]]
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec

# ── LSA (truncated SVD) ────────────────────────────────────────────────────
def _build_lsa(tfidf_mat: np.ndarray, n_components: int = 50):
    n_components = min(n_components, min(tfidf_mat.shape) - 1)
    if n_components < 2:
        return None, None, None
    try:
        U, s, Vt = np.linalg.svd(tfidf_mat, full_matrices=False)
        U  = U[:, :n_components]
        s  = s[:n_components]
        Vt = Vt[:n_components, :]
        doc_lsa = U * s
        norms = np.linalg.norm(doc_lsa, axis=1, keepdims=True)
        norms[norms == 0] = 1
        doc_lsa /= norms
        return doc_lsa, s, Vt
    except Exception:
        return None, None, None

def _lsa_query(query_tokens: list, vocab: dict, idf: np.ndarray,
               s: np.ndarray, Vt: np.ndarray) -> np.ndarray:
    vec = _query_vec(query_tokens, vocab, idf)
    if s is None or Vt is None:
        return None
    proj = (vec @ Vt.T) / (s + 1e-9)
    n = np.linalg.norm(proj)
    return proj / n if n > 0 else proj

# ── Direct-answer scoring ──────────────────────────────────────────────────
_ANSWER_PATTERNS = [
    r'\bto\s+\w+\s+(this|the|your)\b',
    r'\bfollow\s+these\s+steps\b',
    r'\byou\s+(can|should|need\s+to|must)\b',
    r'\bgo\s+to\b',
    r'\bclick\b',
    r'\bselect\b',
    r'\bopen\b',
    r'\bnavigate\s+to\b',
    r'\bplease\s+(note|ensure|check|verify)\b',
    r'\bthe\s+(issue|problem|error)\s+(is|occurs|happens)\b',
    r'\bthis\s+(error|issue|problem)\b',
    r'\bto\s+resolve\b',
    r'\bto\s+fix\b',
    r'\bsolution\b',
    r'\bresolution\b',
    r'\bworkaround\b',
    r'\btroubleshoot\b',
]

def _direct_score(chunk_text: str, query_tokens: list) -> float:
    text_lower = chunk_text.lower()
    pattern_hits = sum(1 for p in _ANSWER_PATTERNS if re.search(p, text_lower))
    pattern_score = min(pattern_hits / max(len(_ANSWER_PATTERNS), 1), 1.0)
    q_set = set(query_tokens)
    words = set(re.findall(r'\b[a-z]{3,}\b', text_lower))
    overlap = len(q_set & words) / max(len(q_set), 1)
    return 0.4 * pattern_score + 0.6 * overlap

def _coherence_score(chunk_text: str, query_tokens: list) -> float:
    q_set = set(query_tokens)
    sentences_list = _sentences(chunk_text)
    if not sentences_list:
        return 0.0
    hits = 0
    for sent in sentences_list:
        words = set(re.findall(r'\b[a-z]{3,}\b', sent.lower()))
        if q_set & words:
            hits += 1
    return hits / max(len(sentences_list), 1)

# ── Step validation ────────────────────────────────────────────────────────
_JUNK_PATTERNS = [
    r'^(note|tip|warning|important|caution)\b',
    r'^(overview|introduction|summary|conclusion)\b',
    r'copyright|all rights reserved|privacy policy',
    r'^\d{4}',
    r'^[A-Z\s]{10,}$',
]

def is_valid_step(line: str) -> bool:
    line_lower = line.lower().strip()
    if len(line_lower) < 15 or len(line_lower) > 200:
        return False
    for pat in _JUNK_PATTERNS:
        if re.search(pat, line_lower):
            return False
    return True

# ── Document loading ───────────────────────────────────────────────────────
def _chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> list:
    """
    Split text into chunks. First try to split on section boundaries
    (blank lines or lines that look like headers), then fall back to
    word-window chunking within each section.
    """
    # Split into sections on blank lines or ALL-CAPS headings
    sections = re.split(r'\n{2,}', text.strip())
    raw_chunks = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        words = section.split()
        if len(words) <= chunk_size:
            if len(section) > 30:
                raw_chunks.append(section)
        else:
            step = max(chunk_size - overlap, 1)
            for start in range(0, len(words), step):
                chunk = " ".join(words[start: start + chunk_size])
                if len(chunk.strip()) > 30:
                    raw_chunks.append(chunk)
    return raw_chunks if raw_chunks else [text[:2000]]

def load_documents(data_dir: str) -> list:
    docs = []
    extensions = ('.txt', '.md', '.csv', '.rst')
    if not os.path.isdir(data_dir):
        return docs
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if not any(fname.lower().endswith(ext) for ext in extensions):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                    content = f.read()
                product = _infer_product(fname, content)
                for chunk in _chunk_text(content):
                    docs.append({
                        'filename': fpath,
                        'product':  product,
                        'text':     chunk,
                    })
            except Exception:
                continue
    return docs

def _infer_product(filename: str, content: str) -> str:
    fn   = filename.lower()
    text = content[:500].lower()
    if 'hackerrank' in fn or 'hackerrank' in text or 'coding test' in text:
        return 'hackerrank'
    if 'claude' in fn or 'anthropic' in fn or 'claude' in text:
        return 'claude'
    if 'visa' in fn or 'card' in fn or 'payment' in text or 'transaction' in text:
        return 'visa'
    return 'general'

# ── Index builder ──────────────────────────────────────────────────────────
def build_tfidf_index(docs: list) -> dict:
    if not docs:
        return {
            'docs': [], 'tokens': [], 'tfidf_mat': None,
            'vocab': {}, 'idf': None, 'bm25': None,
            'lsa_docs': None, 'lsa_s': None, 'lsa_Vt': None,
            'N': 0,
        }
    tokens = [_tokenize(d['text']) for d in docs]
    tfidf_mat, vocab, idf = _build_tfidf_matrix(tokens)
    bm25_engine = BM25(tokens)
    lsa_docs, lsa_s, lsa_Vt = _build_lsa(tfidf_mat)
    return {
        'docs':      docs,
        'tokens':    tokens,
        'tfidf_mat': tfidf_mat,
        'vocab':     vocab,
        'idf':       idf,
        'bm25':      bm25_engine,
        'lsa_docs':  lsa_docs,
        'lsa_s':     lsa_s,
        'lsa_Vt':    lsa_Vt,
        'N':         len(docs),
    }

# ── Search ─────────────────────────────────────────────────────────────────
def search(query: str, index: dict, product_filter: str = None,
           top_k: int = 15) -> tuple:
    stats = {
        'chunks_evaluated': 0,
        'chunks_discarded_semantic': 0,
        'chunks_discarded_meaning': 0,
        'answerable_chunks': 0,
        'top_confidence': 0.0,
    }
    if not index['docs']:
        return [], stats

    query_tokens = _tokenize(query)
    if not query_tokens:
        return [], stats

    docs   = index['docs']
    tokens = index['tokens']
    N      = index['N']

    # Product filter
    if product_filter and product_filter != 'unknown':
        candidate_idx = [
            i for i, d in enumerate(docs)
            if d['product'] == product_filter or d['product'] == 'general'
        ]
        if not candidate_idx:
            candidate_idx = list(range(N))
    else:
        candidate_idx = list(range(N))

    stats['chunks_evaluated'] = len(candidate_idx)

    # BM25 scores
    bm25_engine = index['bm25']
    bm25_scores = {}
    max_bm25 = 1e-9
    for i in candidate_idx:
        sc = bm25_engine.score(tokens[i], query_tokens)
        bm25_scores[i] = sc
        if sc > max_bm25:
            max_bm25 = sc
    for i in bm25_scores:
        bm25_scores[i] /= max_bm25

    # TF-IDF cosine scores
    q_vec = _query_vec(query_tokens, index['vocab'], index['idf'])
    cosine_scores = {}
    if index['tfidf_mat'] is not None and q_vec.any():
        mat_subset = index['tfidf_mat'][candidate_idx]
        cos = mat_subset @ q_vec
        for j, i in enumerate(candidate_idx):
            cosine_scores[i] = float(cos[j])
    else:
        for i in candidate_idx:
            cosine_scores[i] = 0.0

    # LSA scores
    lsa_scores = {}
    if (index['lsa_docs'] is not None and
            index['lsa_s'] is not None and
            index['lsa_Vt'] is not None):
        q_lsa = _lsa_query(query_tokens, index['vocab'], index['idf'],
                           index['lsa_s'], index['lsa_Vt'])
        if q_lsa is not None:
            lsa_subset = index['lsa_docs'][candidate_idx]
            lsa_cos = lsa_subset @ q_lsa
            for j, i in enumerate(candidate_idx):
                lsa_scores[i] = float(lsa_cos[j])
    for i in candidate_idx:
        if i not in lsa_scores:
            lsa_scores[i] = 0.0

    # Combined score
    results = []
    for i in candidate_idx:
        bm25  = bm25_scores.get(i, 0.0)
        cos   = cosine_scores.get(i, 0.0)
        lsa   = lsa_scores.get(i, 0.0)
        combined = 0.40 * bm25 + 0.40 * cos + 0.20 * max(lsa, 0)

        if cos < SEMANTIC_THRESHOLD * 0.5 and combined < MIN_RELEVANCE_SCORE:
            stats['chunks_discarded_semantic'] += 1
            continue

        direct    = _direct_score(docs[i]['text'], query_tokens)
        coherence = _coherence_score(docs[i]['text'], query_tokens)

        # Confidence: weighted blend
        confidence = (
            0.30 * bm25 +
            0.30 * cos  +
            0.15 * max(lsa, 0) +
            0.15 * direct +
            0.10 * coherence
        )

        answerable = (
            confidence >= ANSWERABILITY_THRESH and
            cos >= SEMANTIC_THRESHOLD and
            direct >= 0.08
        )
        if not answerable and combined < MIN_RELEVANCE_SCORE:
            stats['chunks_discarded_meaning'] += 1
            continue

        results.append({
            'chunk':        docs[i],
            'score':        combined,
            'confidence':   confidence,
            'bm25_score':   bm25,
            'cosine_score': cos,
            'lsa_score':    lsa,
            'direct_score': direct,
            'coherence':    coherence,
            'answerable':   answerable,
        })

    results.sort(key=lambda x: x['confidence'], reverse=True)
    results = results[:top_k]

    stats['answerable_chunks'] = sum(1 for r in results if r['answerable'])
    stats['top_confidence']    = results[0]['confidence'] if results else 0.0

    return results, stats

# ── Answerability check ────────────────────────────────────────────────────
def check_answerability(context_chunks: list) -> tuple:
    if not context_chunks:
        return False, 0.0, "No chunks available"
    best = max(context_chunks, key=lambda x: x['confidence'])
    conf = best['confidence']
    if conf >= ANSWERABILITY_THRESH:
        answerable_count = sum(1 for c in context_chunks if c.get('answerable', False))
        return (
            True, conf,
            f"Best confidence={conf:.4f}, answerable_chunks={answerable_count}"
        )
    return False, conf, f"Best confidence={conf:.4f} below threshold={ANSWERABILITY_THRESH}"