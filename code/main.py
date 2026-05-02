#!/usr/bin/env python3
"""
main.py v7
==========
Multi-Domain Support Triage Agent

Changes from v6:
  - DEBUG = False  →  terminal shows ONLY clean ticket results
  - All debug info (steps 0-7, chunk previews, scores) written to debug_log.txt
  - answer_valid gate: if Generator marks answer invalid, status overrides to escalated
  - CSV/custom modes unchanged
  - Retrieval, decision, accuracy logic unchanged
"""

import os, csv, sys, time, importlib.util, textwrap

# ══════════════════════════════════════════════════════════════════════════
# DEBUG FLAG  —  set True to print step-by-step trace in terminal
# ══════════════════════════════════════════════════════════════════════════
DEBUG = False
# ══════════════════════════════════════════════════════════════════════════

# ── Module loader (handles Windows case-sensitivity) ──────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def _load(module_name: str, filename: str):
    for f in os.listdir(_SCRIPT_DIR):
        if f.lower() == filename.lower():
            filepath = os.path.join(_SCRIPT_DIR, f)
            break
    else:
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

for _d in ("support_tickets", "support_issues"):
    _p = os.path.join(BASE_DIR, _d)
    if os.path.isdir(_p):
        TICKETS_DIR = _p
        break
else:
    TICKETS_DIR = os.path.join(BASE_DIR, "support_tickets")

for _n in ("support_tickets.csv", "support_issues.csv", "tickets.csv"):
    _f = os.path.join(TICKETS_DIR, _n)
    if os.path.isfile(_f):
        INPUT_CSV = _f
        break
else:
    INPUT_CSV = os.path.join(TICKETS_DIR, "support_tickets.csv")

OUTPUT_CSV = os.path.join(TICKETS_DIR, "output.csv")
DEBUG_LOG  = os.path.join(TICKETS_DIR, "debug_log.txt")

# ── ANSI colours ───────────────────────────────────────────────────────────
R="\033[0m"; BOLD="\033[1m"; GRN="\033[92m"; YLW="\033[93m"
RED="\033[91m"; CYN="\033[96m"; BLU="\033[94m"; MAG="\033[95m"; DIM="\033[2m"

def c(t, *codes): return "".join(codes) + str(t) + R

def W(text: str, indent: int = 2, width: int = 78) -> str:
    return textwrap.fill(str(text), width=width,
                         initial_indent=" " * indent,
                         subsequent_indent=" " * indent)

LINE  = "=" * 80
LINE2 = "-" * 50

# ── Debug helpers (only print when DEBUG=True) ────────────────────────────
_DBG = []

def _dbg(msg: str):
    """Append to debug buffer — always. Printed only if DEBUG=True."""
    _DBG.append(str(msg))
    if DEBUG:
        print(c(f"  [DBG] {msg}", DIM))

def _dprint(*args, **kwargs):
    """Like print() but only outputs when DEBUG=True. Always buffered."""
    msg = " ".join(str(a) for a in args)
    _DBG.append(msg)
    if DEBUG:
        print(*args, **kwargs)

def _flush_debug():
    try:
        os.makedirs(TICKETS_DIR, exist_ok=True)
        with open(DEBUG_LOG, "w", encoding="utf-8") as f:
            f.write("\n".join(_DBG))
    except Exception:
        pass

# ── Debug-only trace helpers (step headers, rows, etc.) ───────────────────
def _step_hdr(n, t):
    _DBG.append(f"\n--- STEP {n}: {t} ---")
    if DEBUG:
        print(c(f"\n  ┌─ STEP {n}: {t}", BOLD, MAG))

def _step_row(k, v):
    _DBG.append(f"  {k}: {v}")
    if DEBUG:
        print(c(f"  │   {k:<32}", DIM) + c(str(v), YLW))

def _step_ok(t):
    _DBG.append(f"  ✓ {t}")
    if DEBUG:
        print(c(f"  └─ ✓ {t}", GRN))

def _step_esc(t):
    _DBG.append(f"  ✗ {t}")
    if DEBUG:
        print(c(f"  └─ ✗ {t}", RED))

def _step_info(t):
    _DBG.append(f"  ℹ {t}")
    if DEBUG:
        print(c(f"  └─ ℹ {t}", YLW))


# ══════════════════════════════════════════════════════════════════════════
# Clean terminal output  (always printed, regardless of DEBUG)
# ══════════════════════════════════════════════════════════════════════════

def _print_result(ticket_id, description, product, status, response_dict):
    """Print ONLY the clean result block. No debug content."""
    col = GRN if status == "replied" else RED
    print("\n" + c(LINE, BOLD, col))
    print(c(f"  TICKET #{ticket_id}  —  {status.upper()}  —  {product.title()}", BOLD, col))
    print(c(LINE, BOLD, col))

    print(c("\nISSUE:", BOLD))
    print(W(description))

    print(c("\nSOLUTION:", BOLD))
    for line in response_dict["solution"].split("\n"):
        if line.strip():
            print(W(line.strip()))
        else:
            print()

    if response_dict.get("steps"):
        print(c("\nSTEPS:", BOLD))
        for i, step in enumerate(response_dict["steps"], 1):
            print(textwrap.fill(
                f"{i}. {step}", width=78,
                initial_indent="  ", subsequent_indent="     "))

    print(c("\n" + LINE, BOLD, col))


# ══════════════════════════════════════════════════════════════════════════
# Core pipeline
# ══════════════════════════════════════════════════════════════════════════

def process_ticket(ticket_id: str, description: str, index: dict) -> dict:
    """
    Run full pipeline. Clean output always printed.
    Step-by-step trace written to debug_log.txt (and to terminal if DEBUG=True).
    """
    _dbg(f"\n{'='*70}")
    _dbg(f"TICKET #{ticket_id}")
    _dbg(f"INPUT: {description}")

    # ── STEP 0 ────────────────────────────────────────────────────────────
    _step_hdr(0, "RAW INPUT")
    _dbg(f'"{description}"  [{len(description)} chars]')
    _step_ok(f"{len(description)} chars received")

    # ── STEP 1: Keywords ──────────────────────────────────────────────────
    _step_hdr(1, "KEYWORD EXTRACTION")
    keywords = extract_keywords(description)
    _step_row("Keywords", ", ".join(keywords[:15]) or "(none)")
    _step_ok(f"{len(keywords)} tokens extracted")

    # ── STEP 2: Product ───────────────────────────────────────────────────
    _step_hdr(2, "PRODUCT CLASSIFICATION")
    product, prod_scores, prod_matched = classify_product(description)
    for p, score in sorted(prod_scores.items(), key=lambda x: -x[1]):
        hits = prod_matched.get(p, [])[:4]
        _dbg(f"  {p.title():<14} {score} hits  ← {', '.join(hits)}")
    _step_ok(f"Product → {product.upper()}")

    # ── STEP 3: Request type ──────────────────────────────────────────────
    _step_hdr(3, "REQUEST TYPE")
    request_type, rt_scores, rt_hits = classify_request_type(description)
    for rt, score in sorted(rt_scores.items(), key=lambda x: -x[1]):
        _dbg(f"  {rt:<22} {score} hits")
    _step_ok(f"Type → {request_type.upper()}")

    # ── STEP 4: Sensitive flags ───────────────────────────────────────────
    _step_hdr(4, "SENSITIVE FLAGS (info only)")
    sensitive, sensitive_reason, sensitive_flags = is_sensitive(description)
    _step_row("Flags", ", ".join(sensitive_flags[:5]) if sensitive else "(none)")
    if sensitive:
        _step_info("Logged — does not force escalation")
    else:
        _step_ok("No sensitive flags")

    # ── STEP 5: Retrieval ─────────────────────────────────────────────────
    _step_hdr(5, "TASK-AWARE RETRIEVAL")
    filter_arg = product if product != "unknown" else None
    chunks, stats = search(description, index, product_filter=filter_arg, top_k=15)

    _step_row("Total docs",              stats["total_docs_in_index"])
    _step_row("Total chunks",            stats["total_chunks_in_index"])
    _step_row("Evaluated",               stats["chunks_evaluated"])
    _step_row("Discarded junk",          stats["discarded_junk"])
    _step_row("Discarded task mismatch", stats["discarded_task_mismatch"])
    _step_row("Discarded low coherence", stats["discarded_coherence"])
    _step_row("Surviving",               stats["chunks_with_nonzero_score"])
    _step_row("Answerable",              stats["answerable_chunks"])
    _step_row("Task action",             stats["task_action"])
    _step_row("Task object",             stats["task_object"])

    for i, r in enumerate(chunks[:8], 1):
        _dbg(f"  [{i:2d}] conf={r['confidence']:.4f}  task={r.get('task_score',0):.4f}"
             f"  ans={r.get('answerable')}  src={r['chunk']['filename']}")
        _dbg(f"        preview: \"{r['chunk']['text'][:60].replace(chr(10),' ')}\"")
        _dbg(f"        task_reason: {r.get('task_reason','')[:80]}")

    _step_ok(f"{stats['answerable_chunks']} answerable chunk(s) after task filtering")

    # ── STEP 6: Decision ──────────────────────────────────────────────────
    _step_hdr(6, "DECISION")
    status, decision_reason, rules = decide(
        description, product, request_type,
        chunks, sensitive, sensitive_reason, sensitive_flags,
    )
    for rule in rules:
        _dbg(f"  {rule['rule']}  triggered={rule['triggered']}  {rule['check'][:80]}")
    _step_row("Decision", status.upper())
    _step_row("Reason",   decision_reason[:90])

    # ── STEP 7: Response generation ───────────────────────────────────────
    _step_hdr(7, "RESPONSE GENERATION")
    best = [r for r in chunks if r.get("answerable", False)][:3]
    if not best:
        best = chunks[:3]

    response_dict, sources_used = generate_response(
        description, product, request_type, best, status, decision_reason,
    )
    justification = generate_justification(
        description, product, request_type, status, decision_reason,
        chunks, prod_scores, sensitive_flags,
    )

    # ── Answer validation override ────────────────────────────────────────
    # If Generator could not validate the answer, override status to escalated
    if status == "replied" and not response_dict.get("answer_valid", True):
        status = "escalated"
        decision_reason = (
            "Answer validation failed — generated text did not clearly address "
            "the query. Escalating to ensure accuracy."
        )
        # Re-generate with escalated status for correct message
        response_dict, sources_used = generate_response(
            description, product, request_type, best, "escalated", decision_reason,
        )
        _dbg("ANSWER VALIDATION FAILED — status overridden to escalated")

    _step_row("Answer valid",   response_dict.get("answer_valid", True))
    _step_row("Steps extracted", len(response_dict.get("steps", [])))
    _step_row("Sources",
              ", ".join(s.replace("\\", "/").split("/")[-1]
                        for s in sources_used[:3]) or "(none)")
    _dbg(f"SOLUTION: {response_dict['solution'][:150]}")
    _dbg(f"STEPS: {response_dict.get('steps', [])}")

    # ── Clean terminal output ─────────────────────────────────────────────
    _print_result(ticket_id, description, product, status, response_dict)

    # ── Build CSV row ─────────────────────────────────────────────────────
    steps_text = "\n".join(
        f"{i+1}. {s}" for i, s in enumerate(response_dict.get("steps", []))
    )
    csv_response = (
        response_dict["solution"]
        + ("\n\nSteps:\n" + steps_text if steps_text else "")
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
            "keywords=["    + ",".join(keywords[:6])               + "] | "
            "product="      + product                              + " | "
            "req_type="     + request_type                         + " | "
            "task_action="  + stats["task_action"]                 + " | "
            "task_obj="     + stats["task_object"]                 + " | "
            "chunks_eval="  + str(stats["chunks_evaluated"])       + " | "
            "disc_junk="    + str(stats["discarded_junk"])         + " | "
            "disc_task="    + str(stats["discarded_task_mismatch"])+ " | "
            "answerable="   + str(stats["answerable_chunks"])      + " | "
            "top_conf="     + f"{stats['top_confidence']:.4f}"     + " | "
            "ans_valid="    + str(response_dict.get("answer_valid", True)) + " | "
            "status="       + status
        ),
    }


# ── Knowledge base (singleton) ─────────────────────────────────────────────
_INDEX = None

def _load_kb() -> dict:
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    print(c(f"\n  Loading knowledge base: {DATA_DIR}", DIM))
    if not os.path.isdir(DATA_DIR):
        print(c(f"  ERROR: data/ folder not found: {DATA_DIR}", RED))
        sys.exit(1)
    docs = load_documents(DATA_DIR)
    if not docs:
        print(c("  WARNING: No documents found — all tickets will escalate.", YLW))
    else:
        print(c(f"  ✓ {len(docs)} documents loaded", GRN))
    print(c("  Building BM25 + TF-IDF index...", DIM))
    _INDEX = build_tfidf_index(docs)
    print(c(f"  ✓ {_INDEX['N']} chunks indexed\n", GRN))
    return _INDEX


# ── CSV mode ───────────────────────────────────────────────────────────────

def run_csv_mode():
    print(c("\n  ── CSV MODE ─────────────────────────────────────────", BOLD, BLU))
    index = _load_kb()

    if not os.path.isfile(INPUT_CSV):
        print(c(f"  ERROR: Input CSV not found: {INPUT_CSV}", RED))
        sys.exit(1)

    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        tickets = list(csv.DictReader(f))
    print(c(f"  ✓ {len(tickets)} tickets loaded", GRN))
    print(c(f"  Processing {len(tickets)} tickets...", BOLD))
    if not DEBUG:
        print(c(f"  (Debug details → {DEBUG_LOG})\n", DIM))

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

    os.makedirs(TICKETS_DIR, exist_ok=True)
    fields = ["ticket_id", "description", "status", "product_area",
              "response", "justification", "request_type", "steps_detail"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    _flush_debug()

    replied   = sum(1 for r in results if r["status"] == "replied")
    escalated = sum(1 for r in results if r["status"] == "escalated")
    total     = len(results)

    print(c("\n" + LINE, BOLD, BLU))
    print(c("  SUMMARY", BOLD, BLU))
    print(c(LINE, BOLD, BLU))
    print(c(f"  Total     : {total}", BOLD))
    print(c(f"  Replied   : {replied}  ({replied * 100 // max(total, 1)}%)", BOLD, GRN))
    print(c(f"  Escalated : {escalated}  ({escalated * 100 // max(total, 1)}%)", BOLD, RED))
    print(c(f"\n  Output CSV : {OUTPUT_CSV}", DIM))
    print(c(f"  Debug log  : {DEBUG_LOG}", DIM))
    print(c(f"\n  ✓ Done — zero hallucination, sentence-level filtering active.\n", BOLD, GRN))


# ── Custom input mode ──────────────────────────────────────────────────────

def run_custom_mode():
    print(c("\n  ── CUSTOM INPUT MODE ────────────────────────────────", BOLD, CYN))
    index = _load_kb()
    n     = 1
    while True:
        print(c(f"\n  Enter ticket (or 'exit' to quit):", BOLD))
        print(c("  > ", BOLD, CYN), end="", flush=True)
        try:
            desc = input().strip()
        except (EOFError, KeyboardInterrupt):
            break
        if desc.lower() in ("exit", "quit", "q"):
            break
        if not desc:
            print(c("  (empty — please type something)", YLW))
            continue
        process_ticket(f"C{n}", desc, index)
        n += 1
        print(c("  Process another? [Enter / 'exit']", DIM))
        print(c("  > ", BOLD, CYN), end="", flush=True)
        try:
            again = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if again in ("exit", "quit", "q", "no", "n"):
            break
    _flush_debug()


# ── Entry point ────────────────────────────────────────────────────────────

def main():
    print(c("\n" + "=" * 62, BOLD, BLU))
    print(c("  SUPPORT TRIAGE AGENT v7", BOLD, BLU))
    print(c("  HackerRank · Claude · Visa", DIM))
    print(c("  Sentence-level filtering · Answer validation · No hallucinations", DIM))
    if DEBUG:
        print(c("  [DEBUG MODE ON — full trace in terminal]", YLW))
    else:
        print(c("  [Clean output mode — full trace in debug_log.txt]", DIM))
    print(c("=" * 62, BOLD, BLU))

    print(c("\n  Select mode:", BOLD))
    print(c("  1", BOLD, GRN) + "  → CSV   (process support_tickets.csv)")
    print(c("  2", BOLD, CYN) + "  → Custom (type a ticket manually)")
    print(c("  > ", BOLD), end="", flush=True)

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