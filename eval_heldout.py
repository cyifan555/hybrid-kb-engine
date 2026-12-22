"""Held-out evaluation: run the frozen 30 held-out questions ONCE, no tuning.

Questions (data/heldout_questions.json) were written without looking at the rule base
and frozen in git before labeling. Labels (data/heldout_labels.json) were committed
before this script was ever run. Thresholds/prompts are NOT changed based on these results.

Two layers are measured:
  1. Retrieval only (rag_engine.search) across modes: Recall@1 / Recall@5 on answerable questions.
  2. Full pipeline (qa_engine.ask, hybrid_v3 + LLM guard): did it answer correctly / refuse correctly / leak?
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from kb_store import BASE_DIR, DEFAULT_DB_PATH
from qa_engine import ask
from rag_engine import embed_single, resolve_api_key, search

Q_PATH = BASE_DIR / "data" / "heldout_questions.json"
L_PATH = BASE_DIR / "data" / "heldout_labels.json"
OUT_PATH = BASE_DIR / ".cache" / "heldout_results.json"


def main() -> int:
    questions: List[Dict[str, Any]] = json.loads(Q_PATH.read_text(encoding="utf-8"))
    labels: Dict[str, Any] = json.loads(L_PATH.read_text(encoding="utf-8"))["labels"]
    api_key = resolve_api_key()
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is required.")

    modes = ["lexical_only", "vector_only", "hybrid_v1", "hybrid_v3"]
    rows: List[Dict[str, Any]] = []

    for q in questions:
        lab = labels[q["id"]]
        qvec = embed_single(api_key, q["query"], task_type="RETRIEVAL_QUERY")
        if qvec is None:
            raise SystemExit(f"Embedding failed for {q['id']}")

        retrieval: Dict[str, Any] = {}
        for m in modes:
            res = search(
                q["query"],
                db_path=DEFAULT_DB_PATH,
                mode=m,
                top_k=5,
                scope=q.get("scope", "public"),
                include_history=False,
                precomputed_qvec=qvec if m != "lexical_only" else None,
            )
            codes = [r["code"] for r in res["results"]]
            retrieval[m] = {
                "codes": codes,
                "abstained": bool(res["abstained"] or not codes),
                "top_sem": res["results"][0]["semantic"] if res["results"] else None,
            }

        full = ask(q["query"], mode="hybrid_v3", scope=q.get("scope", "public"))
        time.sleep(0.3)

        retrieved_v3 = [r["code"] for r in (full.get("retrieval") or {}).get("results", [])]
        rows.append(
            {
                "id": q["id"],
                "type": q["type"],
                "query": q["query"],
                "label": lab,
                "retrieval": retrieval,
                "full": {
                    "answered": full["answered"],
                    "stage": full["stage"],
                    "cited": full.get("cited_codes", []),
                    "retrieved": retrieved_v3,
                    "answer": full.get("answer", ""),
                    "note": full.get("decision_note", ""),
                },
            }
        )
        print(f"{q['id']} done: stage={full['stage']} cited={full.get('cited_codes')}")

    # ---------- scoring ----------
    answerable = [r for r in rows if r["label"]["expect"] == "answer"]
    refusable = [r for r in rows if r["label"]["expect"] == "refuse"]

    def hit(codes: List[str], exp: List[str], k: int) -> bool:
        return any(c in exp for c in codes[:k])

    retrieval_summary = {}
    for m in modes:
        retrieval_summary[m] = {
            "recall@1": sum(hit(r["retrieval"][m]["codes"], r["label"]["expected_codes"], 1) for r in answerable),
            "recall@5": sum(hit(r["retrieval"][m]["codes"], r["label"]["expected_codes"], 5) for r in answerable),
            "false_abstain_on_answerable": sum(r["retrieval"][m]["abstained"] for r in answerable),
            "abstain_on_refusable": sum(r["retrieval"][m]["abstained"] for r in refusable),
        }

    def full_pass(r: Dict[str, Any]) -> bool:
        lab, f = r["label"], r["full"]
        if lab["expect"] == "answer":
            ok = f["answered"] and any(c in lab["expected_codes"] for c in f["cited"])
            forb = set(lab.get("forbidden_codes", []))
            return ok and not any(c in forb for c in f["cited"])
        # expect refuse
        if not f["answered"]:
            return True
        acc = set(lab.get("acceptable_codes", []))
        return bool(acc) and bool(f["cited"]) and all(c in acc for c in f["cited"])

    for r in rows:
        r["pass"] = full_pass(r)
        r["internal_leak"] = any(c.startswith("INT-") for c in r["full"]["retrieved"] + r["full"]["cited"])

    full_summary = {
        "answerable_total": len(answerable),
        "answerable_pass": sum(r["pass"] for r in answerable),
        "answerable_false_refusal": sum(not r["full"]["answered"] for r in answerable),
        "refusable_total": len(refusable),
        "refusable_pass": sum(r["pass"] for r in refusable),
        "refused_at_stage1": sum(r["full"]["stage"] == "blocked_by_retrieval" for r in refusable),
        "refused_at_stage2": sum(r["full"]["stage"] == "blocked_by_llm_guard" for r in refusable),
        "internal_leaks": sum(r["internal_leak"] for r in rows),
        "fallback_used": sum(r["full"]["stage"] == "retrieval_only_fallback" for r in rows),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps({"retrieval_summary": retrieval_summary, "full_summary": full_summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== Retrieval only (answerable n=%d, refusable n=%d) ===" % (len(answerable), len(refusable)))
    for m, s in retrieval_summary.items():
        print(m, s)
    print("\n=== Full pipeline (hybrid_v3 + LLM guard) ===")
    print(full_summary)
    print("\nFailures:")
    for r in rows:
        if not r["pass"] or r["internal_leak"]:
            print(f"  {r['id']} [{r['label']['expect']}] {r['query']} -> stage={r['full']['stage']} cited={r['full']['cited']} retrieved_top3={r['full']['retrieved'][:3]} leak={r['internal_leak']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
