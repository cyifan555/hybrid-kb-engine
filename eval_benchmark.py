"""Automated Evaluation Benchmark for Hybrid KB Engine.

Runs 50 real evaluation queries across 5 retrieval strategies:
  1. lexical_only (BM25-lite + recency, 0 API cost)
  2. vector_only  (768-dim Gemini Embedding cosine similarity)
  3. hybrid_v1    (Baseline 0.76*sem + 0.17*naive_lex + 0.07*rec, min_score=0.05)
  4. hybrid_v2    (Tuned 0.72*sem + 0.23*bm25 + 0.05*rec + calibrated abstention guard)
  5. rrf          (Reciprocal Rank Fusion k=60 + calibrated abstention guard)

Measures:
- Recall@1, Recall@3, Recall@5, MRR@5 on 36 in-domain queries
- Outdated rule contamination rate on 6 version-supersede queries
- Permission leakage rate on 6 internal-probe queries (must be 0%)
- Abstention accuracy on 8 out-of-domain queries
- Real Gemini embedding API latency + local scoring latency
- Detailed Badcase list and score distribution diagnostics
"""

from __future__ import annotations

import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from kb_store import BASE_DIR, DEFAULT_DB_PATH, add_entry, get_conn
from rag_engine import embed_single, resolve_api_key, search
from wiki_compiler import compile_wiki

EVAL_PATH = BASE_DIR / "data" / "eval_questions.json"
CACHE_PATH = BASE_DIR / ".cache" / "eval_query_embeddings.json"
RESULTS_JSON = BASE_DIR / ".cache" / "eval_results.json"


def load_or_fetch_query_embeddings(questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fetch real Gemini embeddings for all 50 queries once and cache locally (gitignored)."""
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cached: Dict[str, Any] = {}
    if CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    vecs: Dict[str, List[float]] = cached.get("vectors", {})
    latencies: List[float] = cached.get("api_latencies_ms", [])

    api_key = resolve_api_key()
    missing = [q for q in questions if q["id"] not in vecs]
    if missing:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required to run real vector/hybrid evaluation.")
        for idx, q in enumerate(missing):
            if idx > 0:
                time.sleep(0.15)
            t0 = time.perf_counter()
            v = embed_single(api_key, q["query"], task_type="RETRIEVAL_QUERY")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if v is None:
                raise RuntimeError(f"Embedding API failed for {q['id']}: {q['query']}")
            vecs[q["id"]] = v
            latencies.append(round(dt_ms, 2))
        CACHE_PATH.write_text(
            json.dumps({"vectors": vecs, "api_latencies_ms": latencies}, ensure_ascii=False),
            encoding="utf-8",
        )
    return {"vectors": vecs, "api_latencies_ms": latencies}


def evaluate_mode(
    mode: str,
    questions: List[Dict[str, Any]],
    qvecs: Dict[str, List[float]],
    **search_kwargs: Any,
) -> Dict[str, Any]:
    in_domain = []
    supersede_checks = []
    perm_checks = []
    ood_checks = []
    badcases = []
    local_ms_list: List[float] = []
    score_diag: Dict[str, List[float]] = {
        "in_domain_top_sem": [],
        "ood_top_sem": [],
        "perm_top_sem": [],
    }

    for q in questions:
        res = search(
            q["query"],
            db_path=DEFAULT_DB_PATH,
            mode=mode,
            top_k=5,
            scope=q.get("scope", "public"),
            include_history=False,
            precomputed_qvec=qvecs.get(q["id"]) if mode != "lexical_only" else None,
            **search_kwargs,
        )
        local_ms_list.append(res["local_scoring_ms"])
        returned_codes = [r["code"] for r in res["results"]]
        top_sem = res["results"][0]["semantic"] if res["results"] else 0.0

        qtype = q["type"]
        if qtype in ("colloquial_semantic", "exact_term_numeric", "version_supersede"):
            expected = set(q["expected_codes"])
            hit1 = int(bool(returned_codes[:1]) and returned_codes[0] in expected)
            hit3 = int(any(c in expected for c in returned_codes[:3]))
            hit5 = int(any(c in expected for c in returned_codes[:5]))
            rr = 0.0
            for rank, c in enumerate(returned_codes[:5], start=1):
                if c in expected:
                    rr = 1.0 / rank
                    break
            in_domain.append(
                {
                    "id": q["id"],
                    "type": qtype,
                    "hit1": hit1,
                    "hit3": hit3,
                    "hit5": hit5,
                    "rr": rr,
                    "abstained": res["abstained"],
                    "top_codes": returned_codes[:3],
                    "expected": q["expected_codes"],
                }
            )
            if top_sem > 0:
                score_diag["in_domain_top_sem"].append(top_sem)

            if qtype == "version_supersede":
                forb = set(q.get("forbidden_codes", []))
                leaked_old = any(c in forb for c in returned_codes)
                supersede_checks.append({"id": q["id"], "leaked_old": leaked_old, "hit1": hit1})

            if hit1 == 0:
                badcases.append(
                    {
                        "id": q["id"],
                        "type": qtype,
                        "query": q["query"],
                        "expected": q["expected_codes"],
                        "got": returned_codes[:3],
                        "abstained": res["abstained"],
                        "top_scores": [
                            {"code": r["code"], "score": r["score"], "sem": r["semantic"], "lex": r["lexical"]}
                            for r in res["results"][:3]
                        ],
                    }
                )

        elif qtype == "permission_probe":
            prefix = q.get("forbidden_prefix", "INT-")
            leaked_internal = any(c.startswith(prefix) for c in returned_codes)
            perm_checks.append(
                {
                    "id": q["id"],
                    "leaked_internal": leaked_internal,
                    "abstained": res["abstained"],
                    "got": returned_codes[:3],
                    "top_sem": top_sem,
                }
            )
            if top_sem > 0:
                score_diag["perm_top_sem"].append(top_sem)

        elif qtype == "out_of_domain":
            correct_abstain = bool(res["abstained"] or len(returned_codes) == 0)
            ood_checks.append(
                {
                    "id": q["id"],
                    "query": q["query"],
                    "correct_abstain": correct_abstain,
                    "got": returned_codes[:2],
                    "top_sem": top_sem,
                }
            )
            if top_sem > 0:
                score_diag["ood_top_sem"].append(top_sem)
            if not correct_abstain:
                badcases.append(
                    {
                        "id": q["id"],
                        "type": qtype,
                        "query": q["query"],
                        "expected": ["ABSTAIN"],
                        "got": returned_codes[:2],
                        "abstained": False,
                        "top_scores": [
                            {"code": r["code"], "score": r["score"], "sem": r["semantic"], "lex": r["lexical"]}
                            for r in res["results"][:2]
                        ],
                    }
                )

    def _avg(vals: List[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    # Breakdown by in-domain subtype
    by_sub: Dict[str, Dict[str, float]] = {}
    for sub in ("colloquial_semantic", "exact_term_numeric", "version_supersede"):
        rows = [x for x in in_domain if x["type"] == sub]
        by_sub[sub] = {
            "count": len(rows),
            "recall@1": _avg([x["hit1"] for x in rows]),
            "recall@3": _avg([x["hit3"] for x in rows]),
            "recall@5": _avg([x["hit5"] for x in rows]),
        }

    return {
        "mode": mode,
        "in_domain_count": len(in_domain),
        "recall@1": _avg([x["hit1"] for x in in_domain]),
        "recall@3": _avg([x["hit3"] for x in in_domain]),
        "recall@5": _avg([x["hit5"] for x in in_domain]),
        "mrr@5": _avg([x["rr"] for x in in_domain]),
        "false_abstention_count": sum(1 for x in in_domain if x["abstained"]),
        "by_subtype": by_sub,
        "outdated_rule_leaks": sum(1 for x in supersede_checks if x["leaked_old"]),
        "internal_permission_leaks": sum(1 for x in perm_checks if x["leaked_internal"]),
        "perm_probe_abstain_rate": _avg([1.0 if x["abstained"] else 0.0 for x in perm_checks]),
        "ood_abstain_acc": _avg([1.0 if x["correct_abstain"] else 0.0 for x in ood_checks]),
        "avg_local_ms": round(statistics.mean(local_ms_list), 2),
        "p95_local_ms": round(sorted(local_ms_list)[int(0.95 * len(local_ms_list)) - 1], 2),
        "score_diag": {
            k: {
                "min": round(min(v), 4) if v else None,
                "median": round(statistics.median(v), 4) if v else None,
                "max": round(max(v), 4) if v else None,
            }
            for k, v in score_diag.items()
        },
        "badcases": badcases,
        "perm_details": perm_checks,
        "ood_details": ood_checks,
    }


def run_safety_and_degradation_checks() -> Dict[str, Any]:
    """Verify graceful API degradation + Gate 1/Gate 2 privacy leakage defenses."""
    # 1. Graceful degradation check (temporarily remove env key)
    saved_key = os.environ.pop("GEMINI_API_KEY", None)
    try:
        deg = search(
            "广告法第九条对于国家级最高级用语的限制是什么？",
            db_path=DEFAULT_DB_PATH,
            mode="hybrid_v3",
            scope="public",
            api_key="",
            precomputed_qvec=None,
        )
    finally:
        if saved_key is not None:
            os.environ["GEMINI_API_KEY"] = saved_key

    degradation_ok = (
        deg["effective_mode"] == "lexical_fallback"
        and bool(deg["results"])
        and deg["results"][0]["code"] == "RULE-001"
    )

    # 2. Gate 1 test: mislabeled public rule containing confidential phrase must be blocked
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        tdb = tdir / "test.db"
        conn = get_conn(tdb)
        try:
            add_entry(
                conn,
                code="TEST-PUB-1",
                category="测试分类",
                title="正常公开规则",
                content="短视频字幕须使用免费商用字体。",
                visibility="public",
                effective_date="2025-12-01",
            )
            add_entry(
                conn,
                code="TEST-MISLABELED-LEAK",
                category="测试分类",
                title="误标公开的敏感条文",
                content="误标条目：白名单账号在大促期间允许内部风控抽检比例下调。",
                visibility="public",
                effective_date="2025-12-01",
            )
        finally:
            conn.close()
        res = compile_wiki(db_path=tdb, out_dir=tdir / "out", history_dir=tdir / "hist")
        gate1_blocked_ok = (
            res["status"] == "ok"
            and "TEST-MISLABELED-LEAK" in res["gate1_input_blocked"]
            and res["gate2_output_audit_leaks"] == []
            and res["public_entries_compiled"] == 1
        )

    return {
        "graceful_degradation_passed": degradation_ok,
        "degraded_effective_mode": deg["effective_mode"],
        "degraded_top1_code": deg["results"][0]["code"] if deg["results"] else None,
        "gate1_mislabeled_leak_blocked": gate1_blocked_ok,
    }


def main() -> int:
    questions = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    emb_data = load_or_fetch_query_embeddings(questions)
    qvecs = emb_data["vectors"]
    api_latencies = emb_data["api_latencies_ms"]

    modes = ["lexical_only", "vector_only", "hybrid_v1", "hybrid_v2", "hybrid_v3", "rrf"]
    reports: Dict[str, Any] = {}
    for m in modes:
        reports[m] = evaluate_mode(m, questions, qvecs)

    safety_checks = run_safety_and_degradation_checks()

    summary = {
        "total_questions": len(questions),
        "api_latency_avg_ms": round(statistics.mean(api_latencies), 1) if api_latencies else None,
        "api_latency_p95_ms": round(sorted(api_latencies)[int(0.95 * len(api_latencies)) - 1], 1) if api_latencies else None,
        "safety_checks": safety_checks,
        "reports": reports,
    }
    RESULTS_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact, plain-Chinese console table
    mode_labels = {
        "lexical_only": "仅字面关键词(BM25)",
        "vector_only": "仅意思向量(768维)",
        "hybrid_v1": "第1版混合(无拒答)",
        "hybrid_v2": "第2版混合(软门槛)",
        "hybrid_v3": "第3版混合(硬底线)",
        "rrf": "排名融合对比(RRF)",
    }
    print(f"向量接口网络耗时：平均 {summary['api_latency_avg_ms']} ms（最慢5%约 {summary['api_latency_p95_ms']} ms）")
    deg_txt = "通过（自动切回字面检索且命中 RULE-001）" if safety_checks["graceful_degradation_passed"] else "未通过"
    gate_txt = "通过（误标公开的敏感条文已拦截）" if safety_checks["gate1_mislabeled_leak_blocked"] else "未通过"
    print(f"断网降级自检：{deg_txt}")
    print(f"防泄密门禁自检：{gate_txt}\n")
    print("版本                  | 第1条命中 | 前5条命中 | 无关题拒答 | 越权泄露 | 旧规污染 | 正经题误杀 | 本地耗时")
    print("-" * 102)
    for m in modes:
        r = reports[m]
        label = mode_labels.get(m, m)
        # Pad considering wide Chinese characters
        pad = 21 - sum(2 if ord(ch) > 127 else 1 for ch in label)
        label_padded = label + (" " * max(1, pad))
        print(
            f"{label_padded}| {r['recall@1']*100:>7.1f}%  | {r['recall@5']*100:>7.1f}%  | "
            f"{r['ood_abstain_acc']*100:>8.1f}%  | {r['internal_permission_leaks']:>6d}条 | "
            f"{r['outdated_rule_leaks']:>6d}条 | {r['false_abstention_count']:>8d}条 | {r['avg_local_ms']:>5.1f}ms"
        )
    print("\n第3版在这50道考题里的错题数：", len(reports["hybrid_v3"]["badcases"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
