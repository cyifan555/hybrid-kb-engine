"""Zero-dependency Hybrid RAG Engine over SQLite + Gemini Embedding API.

Supports multiple retrieval modes for transparent A/B benchmarking:
- lexical_only : BM25-lite lexical scoring + recency (no API needed)
- vector_only  : 768-dim cosine similarity (gemini-embedding-001)
- hybrid_v1    : Baseline weighted score (0.76*sem + 0.17*naive_lex + 0.07*rec, min_score=0.05)
- hybrid_v2    : Tuned weighted score (0.72*sem + 0.23*bm25_lex + 0.05*rec) with
                 soft abstention guard (demonstrates cross-domain keyword bypass badcase)
- hybrid_v3    : Calibrated production mode: adds hard semantic floor (top_sem < 0.60)
                 to prevent cross-domain homonyms ("医院"/"视频") from bypassing abstention
- rrf          : Reciprocal Rank Fusion (k=60) combining vector rank + BM25 rank

Built-in safeguards:
1. Scope isolation (`scope='public'` never leaks `internal` entries).
2. Version awareness (`include_history=False` excludes `superseded` outdated rules).
3. Graceful degradation (if embedding API is unavailable, falls back to lexical + recency).
4. Abstention / fallback rejection when no entry crosses the relevance floor.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from kb_store import BASE_DIR, DEFAULT_DB_PATH, get_conn, now_iso

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768

# Calibrated abstention thresholds (gemini-embedding-001 cosine scale)
DEFAULT_V2_SEM_FLOOR = 0.62
DEFAULT_V2_SCORE_FLOOR = 0.50
DEFAULT_V3_SEM_HARD_FLOOR = 0.60
DEFAULT_V3_SEM_SOFT_FLOOR = 0.64


def resolve_api_key() -> str:
    """Resolve GEMINI_API_KEY from environment or local .env (never hardcoded)."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val and val != "your_gemini_api_key_here":
                    return val
    return ""


def _pack_vec(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _unpack_vec(blob: bytes, dim: int) -> Tuple[float, ...]:
    return struct.unpack(f"<{dim}f", blob)


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    return (dot / denom) if denom > 0.0 else 0.0


def embed_texts_batch(
    api_key: str,
    texts: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    model: str = EMBED_MODEL,
    dim: int = EMBED_DIM,
) -> List[Optional[List[float]]]:
    if not api_key or not texts:
        return [None] * len(texts)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": t[:4000]}]},
                "taskType": task_type,
                "outputDimensionality": dim,
            }
            for t in texts
        ]
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        embs = data.get("embeddings") or []
        return [e.get("values") if isinstance(e, dict) else None for e in embs]
    except Exception:
        return [None] * len(texts)


def embed_single(
    api_key: str,
    text: str,
    task_type: str = "RETRIEVAL_QUERY",
    model: str = EMBED_MODEL,
    dim: int = EMBED_DIM,
) -> Optional[List[float]]:
    if not api_key or not text.strip():
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
    body = {
        "content": {"parts": [{"text": text[:4000]}]},
        "taskType": task_type,
        "outputDimensionality": dim,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["embedding"]["values"]
    except Exception:
        return None


def index_missing_embeddings(
    db_path: Path = DEFAULT_DB_PATH,
    batch_size: int = 40,
    api_key: str = "",
) -> Dict[str, int]:
    key = api_key or resolve_api_key()
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            """
            SELECT e.id, e.code, e.category, e.subkey, e.title, e.content, e.effective_date
            FROM entries e
            LEFT JOIN entry_embeddings v ON v.entry_id = e.id
            WHERE v.entry_id IS NULL
            ORDER BY e.id ASC
            """
        ).fetchall()
        if not rows or not key:
            total = conn.execute("SELECT COUNT(*) FROM entry_embeddings").fetchone()[0]
            return {"newly_indexed": 0, "total_indexed": total, "missing": len(rows)}

        newly = 0
        for i in range(0, len(rows), batch_size):
            if i > 0:
                time.sleep(1.0)
            chunk = rows[i : i + batch_size]
            texts = [
                f"[{r['code']} | {r['category']}/{r['subkey']} | {r['effective_date']}] {r['title']}：{r['content']}"
                for r in chunk
            ]
            vecs = embed_texts_batch(key, texts, task_type="RETRIEVAL_DOCUMENT")
            ts = now_iso()
            for r, vec in zip(chunk, vecs):
                if vec and len(vec) == EMBED_DIM:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO entry_embeddings (entry_id, model, dim, vec, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (r["id"], EMBED_MODEL, len(vec), _pack_vec(vec), ts),
                    )
                    newly += 1
            conn.commit()

        total = conn.execute("SELECT COUNT(*) FROM entry_embeddings").fetchone()[0]
        return {"newly_indexed": newly, "total_indexed": total, "missing": len(rows) - newly}
    finally:
        conn.close()


# ---- Lexical Tokenizers & Scorers ----

STOP_BIGRAMS = {
    "什么", "怎么", "可以", "不能", "能否", "是否", "如何", "我们", "你们", "他们",
    "这个", "那个", "一下", "进行", "需要", "使用", "规定", "规则", "要求", "相关",
    "问题", "时候", "如果", "因为", "所以", "或者", "以及", "还是", "没有", "不是",
}


def extract_tokens(text: str, filter_stop: bool = False) -> List[str]:
    """Extract English/numeric tokens + Chinese 2-char bigrams (plus exact numbers/codes)."""
    lower = text.lower()
    alnum = re.findall(r"[a-z0-9_.-]{2,}", lower)
    # Keep standalone numbers with units like 28天, 7天, 100%
    num_units = re.findall(r"\d+[%天小时元倍条次岁万]?", lower)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", lower)
    bigrams: List[str] = []
    for run in cjk_runs:
        if 2 <= len(run) <= 4:
            bigrams.append(run)
        for j in range(len(run) - 1):
            bg = run[j : j + 2]
            if filter_stop and bg in STOP_BIGRAMS:
                continue
            bigrams.append(bg)
    tokens = alnum + num_units + bigrams
    if filter_stop:
        tokens = [t for t in tokens if t not in STOP_BIGRAMS]
    return list(dict.fromkeys(tokens))


def naive_lexical_score(query_tokens: List[str], doc_text: str) -> float:
    """v1 baseline lexical scorer (simple overlap ratio capped at 6 tokens)."""
    if not query_tokens:
        return 0.0
    low = doc_text.lower()
    hits = sum(1 for tok in query_tokens if tok in low)
    return min(1.0, hits / max(1, min(len(query_tokens), 6)))


class BM25Lite:
    """Zero-dependency BM25 scorer over corpus documents (used in lexical_only, hybrid_v2, rrf)."""

    def __init__(self, docs_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.n_docs = len(docs_tokens)
        self.k1 = k1
        self.b = b
        self.doc_freqs: List[Counter] = [Counter(toks) for toks in docs_tokens]
        self.doc_lens: List[int] = [len(toks) for toks in docs_tokens]
        self.avg_dl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0

        df: Counter = Counter()
        for c in self.doc_freqs:
            for term in c.keys():
                df[term] += 1
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query_tokens: List[str]) -> List[float]:
        if not query_tokens or self.n_docs == 0:
            return [0.0] * self.n_docs
        raw_scores: List[float] = []
        for idx in range(self.n_docs):
            tf_map = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            s = 0.0
            for q in query_tokens:
                tf = tf_map.get(q, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(q, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                s += idf * (tf * (self.k1 + 1.0)) / denom
            raw_scores.append(s)
        # Normalize to [0, 1] with soft saturation so rare exact hits don't get washed out
        return [1.0 - math.exp(-s / 4.5) if s > 0.0 else 0.0 for s in raw_scores]


def recency_score(date_str: str, ref_date: Optional[datetime] = None) -> float:
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
        now = ref_date or datetime.now()
        days = max(0, (now - dt).days)
        return 1.0 / (1.0 + days / 180.0)
    except Exception:
        return 0.3


def search(
    query: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    mode: str = "hybrid_v3",
    top_k: int = 5,
    scope: str = "public",            # 'public' | 'all'
    category: str = "",
    include_history: bool = False,
    precomputed_qvec: Optional[Sequence[float]] = None,
    api_key: Optional[str] = None,
    sem_floor: float = DEFAULT_V2_SEM_FLOOR,
    score_floor: float = DEFAULT_V2_SCORE_FLOOR,
    sem_hard_floor: float = DEFAULT_V3_SEM_HARD_FLOOR,
    sem_soft_floor: float = DEFAULT_V3_SEM_SOFT_FLOOR,
    weights: Tuple[float, float, float] = (0.72, 0.23, 0.05),
) -> Dict[str, Any]:
    """Run retrieval over kb.db with configurable strategy, scope isolation, and abstention."""
    t0 = time.perf_counter()
    conn = get_conn(db_path)
    try:
        where_clauses: List[str] = []
        params: List[Any] = []
        if not include_history:
            where_clauses.append("e.status = 'active'")
        if scope == "public":
            where_clauses.append("e.visibility = 'public'")
        if category:
            where_clauses.append("e.category = ?")
            params.append(category)
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        rows = conn.execute(
            f"""
            SELECT e.id, e.code, e.category, e.subkey, e.title, e.content,
                   e.source, e.visibility, e.effective_date, e.status, e.superseded_by,
                   v.dim, v.vec
            FROM entries e
            LEFT JOIN entry_embeddings v ON v.entry_id = e.id
            {where_sql}
            ORDER BY e.id ASC
            """,
            params,
        ).fetchall()

        # Resolve query embedding only if strategy needs vector similarity
        qvec: Optional[Tuple[float, ...]] = None
        embed_ms = 0.0
        degraded = False
        if mode != "lexical_only":
            if precomputed_qvec is not None:
                qvec = tuple(precomputed_qvec)
            else:
                key = resolve_api_key() if api_key is None else api_key
                if key:
                    te0 = time.perf_counter()
                    vec_list = embed_single(key, query, task_type="RETRIEVAL_QUERY")
                    embed_ms = (time.perf_counter() - te0) * 1000.0
                    if vec_list:
                        qvec = tuple(vec_list)
            if qvec is None:
                degraded = True

        # Prepare texts and BM25 corpus
        doc_texts = [f"{r['code']} {r['category']} {r['subkey']} {r['title']} {r['content']}" for r in rows]
        doc_tokens_filtered = [extract_tokens(t, filter_stop=True) for t in doc_texts]
        bm25 = BM25Lite(doc_tokens_filtered)

        qtokens_raw = extract_tokens(query, filter_stop=False)
        qtokens_filtered = extract_tokens(query, filter_stop=True)
        bm25_scores = bm25.score_all(qtokens_filtered)

        # Compute per-entry component scores
        sem_scores: List[float] = []
        naive_lex_scores: List[float] = []
        rec_scores: List[float] = []

        for idx, r in enumerate(rows):
            naive_lex_scores.append(naive_lexical_score(qtokens_raw, doc_texts[idx]))
            rec_scores.append(recency_score(r["effective_date"]))
            if qvec is not None and r["vec"] is not None and r["dim"] == len(qvec):
                sem_scores.append(cosine_sim(qvec, _unpack_vec(r["vec"], r["dim"])))
            else:
                sem_scores.append(0.0)

        # Rank-based fusion helper for RRF
        rrf_scores = [0.0] * len(rows)
        if mode == "rrf" and rows:
            vec_order = sorted(range(len(rows)), key=lambda i: sem_scores[i], reverse=True)
            lex_order = sorted(range(len(rows)), key=lambda i: bm25_scores[i], reverse=True)
            vec_rank = {doc_i: rnk + 1 for rnk, doc_i in enumerate(vec_order)}
            lex_rank = {doc_i: rnk + 1 for rnk, doc_i in enumerate(lex_order)}
            k_rrf = 60.0
            for i in range(len(rows)):
                rrf_scores[i] = (1.0 / (k_rrf + vec_rank[i])) + (1.0 / (k_rrf + lex_rank[i]))

        w_sem, w_lex, w_rec = weights
        scored: List[Tuple[float, float, float, int]] = []
        effective_mode = "lexical_fallback" if degraded else mode

        for i in range(len(rows)):
            sem = sem_scores[i]
            rec = rec_scores[i]
            if effective_mode in ("lexical_only", "lexical_fallback"):
                lex = bm25_scores[i]
                final = 0.90 * lex + 0.10 * rec
            elif effective_mode == "vector_only":
                lex = bm25_scores[i]
                final = sem
            elif effective_mode == "hybrid_v1":
                lex = naive_lex_scores[i]
                final = 0.76 * sem + 0.17 * lex + 0.07 * rec
            elif effective_mode in ("hybrid_v2", "hybrid_v3"):
                lex = bm25_scores[i]
                final = w_sem * sem + w_lex * lex + w_rec * rec
            elif effective_mode == "rrf":
                lex = bm25_scores[i]
                final = rrf_scores[i]
            else:
                raise ValueError(f"Unknown mode: {mode}")
            scored.append((final, sem, lex, i))

        scored.sort(key=lambda x: x[0], reverse=True)

        # Apply abstention / filtering per mode
        results: List[Dict[str, Any]] = []
        abstained = False
        abstention_reason = ""

        if scored:
            top_final, top_sem, top_lex, _ = scored[0]
            if effective_mode == "hybrid_v3":
                # Hard semantic floor prevents cross-domain homonyms ("医院"/"视频") from bypassing abstention
                if top_sem < sem_hard_floor:
                    abstained = True
                    abstention_reason = (
                        f"最高语义分 {top_sem:.3f} < 硬底线 {sem_hard_floor}（避免跨领域高频词误触发），触发兜底拒答"
                    )
                elif top_sem < sem_soft_floor and top_lex < 0.30:
                    abstained = True
                    abstention_reason = (
                        f"最高语义分 {top_sem:.3f} < 软阈值 {sem_soft_floor} 且关键词分 {top_lex:.3f} 过低，触发兜底拒答"
                    )
                elif top_final < score_floor:
                    abstained = True
                    abstention_reason = f"最高综合分 {top_final:.3f} < 阈值 {score_floor}，触发兜底拒答"
            elif effective_mode == "hybrid_v2":
                # Soft abstention guard (kept to demonstrate Q43/Q49 cross-domain keyword bypass badcase)
                if top_sem < sem_floor and top_lex < 0.35:
                    abstained = True
                    abstention_reason = f"最高语义分 {top_sem:.3f} < 阈值 {sem_floor} 且关键词分 {top_lex:.3f} 过低，触发兜底拒答"
                elif top_final < score_floor:
                    abstained = True
                    abstention_reason = f"最高综合分 {top_final:.3f} < 阈值 {score_floor}，触发兜底拒答"
            elif effective_mode == "rrf":
                if top_sem < sem_floor and top_lex < 0.35:
                    abstained = True
                    abstention_reason = f"RRF 语义保底未通过（top_sem={top_sem:.3f} < {sem_floor}）"
            elif effective_mode == "lexical_only":
                if top_lex < 0.22:
                    abstained = True
                    abstention_reason = f"最高 BM25 分 {top_lex:.3f} < 0.22，无相关条目"

        if not abstained:
            for final, sem, lex, i in scored[:top_k]:
                if effective_mode == "hybrid_v1" and final <= 0.05:
                    continue
                if effective_mode == "lexical_only" and lex < 0.10:
                    continue
                r = rows[i]
                results.append(
                    {
                        "id": r["id"],
                        "code": r["code"],
                        "score": round(final, 4),
                        "semantic": round(sem, 4),
                        "lexical": round(lex, 4),
                        "category": r["category"],
                        "subkey": r["subkey"],
                        "title": r["title"],
                        "content": r["content"],
                        "visibility": r["visibility"],
                        "status": r["status"],
                        "effective_date": r["effective_date"],
                        "source": r["source"],
                    }
                )

        total_ms = (time.perf_counter() - t0) * 1000.0
        local_ms = max(0.0, total_ms - embed_ms)

        return {
            "query": query,
            "requested_mode": mode,
            "effective_mode": effective_mode,
            "scope": scope,
            "abstained": abstained,
            "abstention_reason": abstention_reason,
            "returned": len(results),
            "total_searched": len(rows),
            "latency_ms": round(total_ms, 2),
            "local_scoring_ms": round(local_ms, 2),
            "embed_api_ms": round(embed_ms, 2),
            "results": results,
        }
    finally:
        conn.close()


def format_markdown(res: Dict[str, Any]) -> str:
    header = (
        f"### 检索结果（mode=`{res['effective_mode']}` | scope=`{res['scope']}` | "
        f"命中 {res['returned']}/{res['total_searched']} | 耗时 {res['latency_ms']}ms）"
    )
    if res["abstained"] or not res["results"]:
        reason = res["abstention_reason"] or "未找到达到相关性阈值的知识条目"
        return f"{header}\n\n> **兜底拒答**：{reason}。建议转人工法务/风控复核，不编造答案。"

    lines = [header, ""]
    for item in res["results"]:
        lines.append(
            f"- **`[{item['code']}]`** (score={item['score']:.3f} | sem={item['semantic']:.3f} | lex={item['lexical']:.3f}) "
            f"[{item['category']}/{item['subkey']} | 生效 {item['effective_date']}] **{item['title']}**：{item['content']}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid RAG Search CLI")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("index", help="Build Gemini 768-dim embeddings for unindexed entries")

    pq = sub.add_parser("query", help="Run a retrieval query")
    pq.add_argument("text")
    pq.add_argument("--mode", default="hybrid_v3", choices=["lexical_only", "vector_only", "hybrid_v1", "hybrid_v2", "hybrid_v3", "rrf"])
    pq.add_argument("--scope", default="public", choices=["public", "all"])
    pq.add_argument("--top-k", type=int, default=5)
    pq.add_argument("--include-history", action="store_true")
    pq.add_argument("--json", action="store_true")

    args = parser.parse_args()
    db_path = Path(args.db)

    if args.cmd == "index":
        print(json.dumps(index_missing_embeddings(db_path=db_path), ensure_ascii=False, indent=2))
        return 0

    res = search(
        args.text,
        db_path=db_path,
        mode=args.mode,
        scope=args.scope,
        top_k=args.top_k,
        include_history=args.include_history,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(format_markdown(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
