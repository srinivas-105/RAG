#!/usr/bin/env python3
"""
main.py — Multi-Domain Support Triage Agent v5
================================================================
Architecture:
  - Hybrid BM25 + TF-IDF + LSA cosine + Random Forest re-ranking
  - Strict meaning-aware retrieval (direct_score + coherence gates)
  - Keyword-based classification with product disambiguation
  - Confidence-based escalation engine (9 sequential rules)
  - Grounded response generation — zero hallucination
  - Strict step validation (no junk, no HTML, no generic filler)
  - Clean terminal output — all debug saved to debug_log.txt
  - CSV mode + Custom input mode

No API calls. No external model weights. 100% deterministic.
================================================================
"""

import os
import csv
import sys
import time
import importlib.util
import textwrap

import numpy as np
np.random.seed(42)

# ── Debug log buffer ───────────────────────────────────────────────────────
_DEBUG_LINES = []

def _dbg(msg: str):
    _DEBUG_LINES.append(str(msg))

def _flush_debug(path: str):
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(_DEBUG_LINES))
    except Exception:
        pass

# ── Module loader ──────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def _load(module_name: str, filename: str):
    target = filename.lower()
    filepath = None
    for f in os.listdir(_SCRIPT_DIR):
        if f.lower() == target:
            filepath = os.path.join(_SCRIPT_DIR, f)
            break
    if filepath is None:
        filepath = os.path.join(_SCRIPT_DIR, filename)
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    if not spec or not spec.loader:
        raise ImportError(f"Cannot load '{module_name}' from '{filepath}'")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod

_load("Retriver",   "Retriver.py")
_load("Classifier", "Classifier.py")
_load("Decision",   "Decision.py")
_load("Generator",  "Generator.py")

from Retriver   import (load_documents, build_tfidf_index, search,
                        check_answerability, MIN_RELEVANCE_SCORE, ANSWERABILITY_THRESH)
from Classifier import classify_product, classify_request_type, extract_keywords, is_sensitive
from Decision   import decide
from Generator  import generate_response, generate_justification

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

for _d in ["support_tickets", "support_issues"]:
    _p = os.path.join(BASE_DIR, _d)
    if os.path.isdir(_p):
        TICKETS_DIR = _p
        break
else:
    TICKETS_DIR = os.path.join(BASE_DIR, "support_tickets")
    os.makedirs(TICKETS_DIR, exist_ok=True)

for _name in ["support_tickets.csv", "support_issues.csv"]:
    _f = os.path.join(TICKETS_DIR, _name)
    if os.path.isfile(_f):
        INPUT_CSV = _f
        break
else:
    INPUT_CSV = os.path.join(TICKETS_DIR, "support_tickets.csv")

OUTPUT_CSV = os.path.join(TICKETS_DIR, "output.csv")
DEBUG_LOG  = os.path.join(TICKETS_DIR, "debug_log.txt")

# ── ANSI ───────────────────────────────────────────────────────────────────
R    = "\033[0m"
BOLD = "\033[1m"
GRN  = "\033[92m"
RED  = "\033[91m"
CYN  = "\033[96m"
BLU  = "\033[94m"
DIM  = "\033[2m"
YLW  = "\033[93m"

def c(t, *codes): return "".join(codes) + str(t) + R

LINE = "=" * 80

def _wrap(text: str, indent: int = 2, width: int = 78) -> str:
    return textwrap.fill(str(text), width=width,
                         initial_indent=" " * indent,
                         subsequent_indent=" " * indent)


# ── Ticket printer ─────────────────────────────────────────────────────────

def _print_ticket(ticket_id, description, product, request_type,
                  status, decision_reason, response_dict):
    colour = GRN if status == "replied" else RED
    print(c(LINE, BOLD, colour))
    print(c(f"  TICKET #{ticket_id}  —  {status.upper()}  —  {product.title()}", BOLD, colour))
    print(c(LINE, BOLD, colour))

    print(c("\nISSUE:", BOLD))
    print(_wrap(description))

    print(c("\nSOLUTION:", BOLD))
    for line in response_dict["solution"].split("\n"):
        if line.strip():
            print(_wrap(line.strip()))
        else:
            print()

    if response_dict["steps"]:
        print(c("\nSTEPS:", BOLD))
        for i, step in enumerate(response_dict["steps"], 1):
            wrapped = textwrap.fill(
                f"{i}. {step}", width=78,
                initial_indent="  ", subsequent_indent="     ",
            )
            print(wrapped)
    print()


# ── Core pipeline ──────────────────────────────────────────────────────────

def process_ticket(ticket_id: str, description: str, index: dict) -> dict:
    _dbg(f"\n{'='*70}")
    _dbg(f"TICKET #{ticket_id}")
    _dbg(f"INPUT: {description}")

    keywords = extract_keywords(description)
    _dbg(f"KEYWORDS: {keywords}")

    product, prod_scores, prod_matched = classify_product(description)
    _dbg(f"PRODUCT: {product}  scores={prod_scores}")

    request_type, rt_scores, rt_hits = classify_request_type(description)
    _dbg(f"REQUEST_TYPE: {request_type}  scores={rt_scores}")

    sensitive, sensitive_reason, sensitive_flags = is_sensitive(description)
    _dbg(f"SENSITIVE: {sensitive}  flags={sensitive_flags}")

    filter_arg = product if product != "unknown" else None
    chunks, stats = search(description, index, product_filter=filter_arg, top_k=15)
    _dbg(f"RETRIEVAL: {stats}")
    for i, r in enumerate(chunks[:5], 1):
        _dbg(f"  chunk[{i}] conf={r['confidence']:.4f} "
             f"cosine={r['cosine_score']:.4f} "
             f"direct={r.get('direct_score', 0):.4f} "
             f"coherence={r.get('coherence', 0):.4f} "
             f"ans={r['answerable']} src={r['chunk']['filename']}")

    status, decision_reason, rules_evaluated = decide(
        description, product, request_type,
        chunks, sensitive, sensitive_reason, sensitive_flags,
    )
    _dbg(f"DECISION: {status}  reason={decision_reason}")
    for rule in rules_evaluated:
        _dbg(f"  {rule['rule']} triggered={rule['triggered']} check={rule['check']}")

    best_chunks = [r for r in chunks if r.get("answerable", False)][:3]
    if not best_chunks:
        best_chunks = chunks[:3]

    response_dict, sources_used = generate_response(
        description, product, request_type, best_chunks, status, decision_reason,
    )
    justification = generate_justification(
        description, product, request_type, status, decision_reason,
        chunks, prod_scores, sensitive_flags,
    )
    _dbg(f"RESPONSE: understanding={response_dict['understanding']}")
    _dbg(f"          solution={response_dict['solution'][:120]}")
    _dbg(f"          steps={response_dict['steps']}")
    _dbg(f"          sources={sources_used}")

    _print_ticket(ticket_id, description, product, request_type,
                  status, decision_reason, response_dict)

    steps_text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(response_dict["steps"]))
    csv_response = (
        f"{response_dict['solution']}\n\n"
        + (f"Steps:\n{steps_text}" if steps_text else "")
    ).strip()

    return {
        "ticket_id":     ticket_id,
        "description":   description,
        "status":        status,
        "product_area":  product.title(),
        "response":      csv_response,
        "justification": justification,
        "request_type":  request_type,
        "steps_detail": (
            "keywords=["  + ",".join(keywords[:6])          + "] | "
            "prod_scores=" + str(prod_scores)                + " | "
            "req_type="    + request_type                    + " | "
            "sensitive="   + str(sensitive)                  + " | "
            "chunks_eval=" + str(stats["chunks_evaluated"])  + " | "
            "discarded_semantic=" + str(stats["chunks_discarded_semantic"]) + " | "
            "discarded_meaning="  + str(stats.get("chunks_discarded_meaning", 0)) + " | "
            "answerable="  + str(stats["answerable_chunks"]) + " | "
            "top_conf="    + f"{stats['top_confidence']:.4f}" + " | "
            "status="      + status
        ),
    }


# ── KB loader ──────────────────────────────────────────────────────────────
_INDEX = None

def _load_kb():
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    print(c(f"\n  Loading knowledge base from: {DATA_DIR}", DIM))
    if not os.path.isdir(DATA_DIR):
        print(c(f"  ERROR: data/ folder not found at {DATA_DIR}", RED))
        sys.exit(1)
    docs = load_documents(DATA_DIR)
    if not docs:
        print(c("  WARNING: No documents found. All tickets will escalate.", YLW))
    else:
        print(c(f"  ✓ {len(docs)} documents loaded", GRN))
    print(c("  Building BM25 + TF-IDF + LSA + RF index...", DIM))
    _INDEX = build_tfidf_index(docs)
    print(c(f"  ✓ {_INDEX['N']} chunks indexed\n", GRN))
    return _INDEX


# ── CSV mode ───────────────────────────────────────────────────────────────

def run_csv_mode():
    print(c("\n  ── CSV MODE ─────────────────────────────────────────", BOLD, BLU))
    index = _load_kb()
    if not os.path.isfile(INPUT_CSV):
        print(c(f"  ERROR: Input CSV not found at {INPUT_CSV}", RED))
        sys.exit(1)
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        tickets = list(csv.DictReader(f))
    print(c(f"  ✓ {len(tickets)} tickets loaded", GRN))
    print(c(f"  Processing {len(tickets)} tickets...\n", BOLD))

    results = []
    for i, row in enumerate(tickets, 1):
        desc = (
            row.get("Issue") or row.get("issue") or
            row.get("Description") or row.get("description") or
            row.get("Ticket") or row.get("ticket") or ""
        ).strip()
        if not desc:
            continue
        result = process_ticket(str(i), desc, index)
        results.append(result)
        time.sleep(0.01)

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    fields = ["ticket_id", "description", "status", "product_area",
              "response", "justification", "request_type", "steps_detail"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    _flush_debug(DEBUG_LOG)

    replied   = sum(1 for r in results if r["status"] == "replied")
    escalated = sum(1 for r in results if r["status"] == "escalated")
    total     = len(results)

    print(c(LINE, BOLD, BLU))
    print(c("  SUMMARY", BOLD, BLU))
    print(c(LINE, BOLD, BLU))
    print(c(f"  Total processed : {total}", BOLD))
    print(c(f"  Replied         : {replied}  ({replied * 100 // max(total, 1)}%)", BOLD, GRN))
    print(c(f"  Escalated       : {escalated}  ({escalated * 100 // max(total, 1)}%)", BOLD, RED))
    print(c(f"\n  Output CSV      : {OUTPUT_CSV}", DIM))
    print(c(f"  Debug log       : {DEBUG_LOG}", DIM))
    print(c(f"\n  ✓ Done. All decisions grounded in corpus — zero hallucination.\n", BOLD, GRN))


# ── Custom input mode ──────────────────────────────────────────────────────

def run_custom_mode():
    print(c("\n  ── CUSTOM INPUT MODE ────────────────────────────────", BOLD, CYN))
    index    = _load_kb()
    ticket_n = 1
    while True:
        print(c(f"\n  Enter your support ticket (or 'exit' to quit):", BOLD))
        print(c("  > ", BOLD, CYN), end="")
        try:
            desc = input().strip()
        except (EOFError, KeyboardInterrupt):
            break
        if desc.lower() in ("exit", "quit", "q"):
            break
        if not desc:
            print(c("  (empty — please type a ticket description)", YLW))
            continue
        process_ticket(f"C{ticket_n}", desc, index)
        ticket_n += 1
        print(c("  Process another? [Enter to continue / 'exit' to quit]", DIM))
        print(c("  > ", BOLD, CYN), end="")
        try:
            again = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if again in ("exit", "quit", "q", "no", "n"):
            break
    _flush_debug(DEBUG_LOG)


# ── Entry ──────────────────────────────────────────────────────────────────

def main():
    print(c("\n" + "=" * 62, BOLD, BLU))
    print(c("  SUPPORT TRIAGE AGENT v5", BOLD, BLU))
    print(c("  HackerRank · Claude · Visa", DIM))
    print(c("  BM25 + TF-IDF + LSA + RF · Strict Meaning Checks", DIM))
    print(c("  No hallucinations · No API · No RL", DIM))
    print(c("=" * 62 + "\n", BOLD, BLU))
    print(c("  Select mode:", BOLD))
    print(c("  1", BOLD, GRN) + "  → CSV mode    (processes support_tickets/support_tickets.csv)")
    print(c("  2", BOLD, CYN) + "  → Custom mode (type a ticket manually)")
    print(c("  > ", BOLD), end="")
    try:
        choice = input().strip()
    except (EOFError, KeyboardInterrupt):
        choice = "1"
    if choice == "2":
        run_custom_mode()
    else:
        if choice != "1":
            print(c("  (defaulting to CSV mode)", DIM))
        run_csv_mode()


if __name__ == "__main__":
    main()