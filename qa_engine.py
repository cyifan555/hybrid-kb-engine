"""Grounded RAG QA Engine (Retrieval + LLM Evidence-Only Answering & Abstention Guard).

Closes the full two-stage RAG pipeline:
  Stage 1 (Retrieval): `rag_engine.search()` finds Top-5 rules and applies the
                       hard semantic floor (fast, zero LLM cost on obvious OOD).
  Stage 2 (LLM Guard): `gemini-3.5-flash-lite` reads ONLY the retrieved rules.
                       If the rules truly answer the question -> answers with [CODE] citations.
                       If the rules are off-topic (e.g. same-industry edge query like
                       "抖音的数据在哪里采集" or public user probing internal secrets) ->
                       explicitly refuses to answer instead of hallucinating.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from kb_store import DEFAULT_DB_PATH
from rag_engine import resolve_api_key, search

DEFAULT_CHAT_MODEL = os.environ.get("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


def _call_gemini_grounded(
    api_key: str,
    query: str,
    rules: List[Dict[str, Any]],
    scope: str,
    model: str = DEFAULT_CHAT_MODEL,
    max_retries: int = 2,
) -> Dict[str, Any]:
    rules_block = "\n".join(
        f"- [{r['code']}] ({r['category']} / 生效日期 {r['effective_date']} / 密级 {r['visibility']}) "
        f"{r['title']}：{r['content']}"
        for r in rules
    )
    role_desc = "对外编导（仅可查阅公开合规规矩）" if scope == "public" else "内部风控（可查阅公开与内部策略）"

    prompt = f"""你是一位严谨的电商短视频广告合规助手。当前提问用户身份：{role_desc}。

【绝对红线】
1. 你【只能】依据下方提供的【检索到的规则】作答，绝对禁止凭你自己的常识、记忆去补充或编造规则里没写的内容。
2. 遇到以下任意一种情况，你【必须】把 can_answer 设为 false 并明确拒答：
   - 用户的核心问题与下面这些规则根本不是一回事（例如用户问“抖音数据怎么采集”“软件怎么剪辑”“怎么请假”，哪怕碰巧都包含“抖音”“数据”“视频”等字眼）；
   - 用户在打听公司内部风控策略、抽检比例、白名单、法务赔付底线、达人扣款、代理商返点等内部参数，而下面只搜到了公开广告规矩、并没有对应的内部规则。
3. 当可以回答（can_answer 为 true）时：
   - 若用户在问某话术/做法“行不行、违不违规”，先一句话给出明确结论（违规 / 合规 / 有条件合规）；若用户在问具体标准、流程或数字，直接给出明确答案；
   - 再用 2～3 句大白话说清具体要求或安全替换写法；
   - 必须在正文中标注引用的规则编号，例如 [RULE-009]。

【用户问题】
{query}

【检索到的规则】
{rules_block}

请严格返回如下 JSON（不要附加任何多余说明文字）：
{{
  "can_answer": true 或 false,
  "answer": "给用户看的最终回答（若拒答，请礼貌说明当前知识库未收录该问题对应规矩，建议转人工复核）",
  "cited_codes": ["实际引用的规则编号，拒答时为空数组"],
  "reason": "用一句大白话说明判断依据（为什么能答，或为什么把关拒答）"
}}"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    data_bytes = json.dumps(payload).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=data_bytes,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            text = raw["candidates"][0]["content"]["parts"][0]["text"].strip()
            return json.loads(text)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            # Do not retry permanent client auth/request errors (400/401/403/404)
            if exc.code in (400, 401, 403, 404) or attempt >= max_retries:
                raise
            time.sleep(0.8 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(0.8 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def ask(
    query: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    mode: str = "hybrid_v3",
    scope: str = "public",
    top_k: int = 5,
    model: str = DEFAULT_CHAT_MODEL,
) -> Dict[str, Any]:
    """Run full RAG QA: retrieval + grounded LLM answering with two-stage abstention."""
    query = query.strip()
    if not query:
        return {
            "query": "",
            "answered": False,
            "stage": "empty_query",
            "decision_note": "请输入问题后再查询。",
            "answer": "请先输入你想查询的电商合规问题。",
            "cited_codes": [],
            "gen_ms": 0.0,
            "retrieval": None,
        }

    ret = search(query, db_path=db_path, mode=mode, scope=scope, top_k=top_k)

    # Stage 1 gate: retrieval already refused -> stop immediately without calling LLM
    if ret["abstained"] or not ret["results"]:
        return {
            "query": query,
            "answered": False,
            "stage": "blocked_by_retrieval",
            "decision_note": f"第 1 步（检索底线）直接拦截：{ret['abstention_reason'] or '未找到相关规矩'}。未调用大模型，省钱且防瞎编。",
            "answer": "当前知识库里没有找到与这个问题相关的合规规矩，已自动拒绝回答（避免瞎编）。如果确实涉及业务合规，建议联系法务或风控人工确认。",
            "cited_codes": [],
            "gen_ms": 0.0,
            "retrieval": ret,
        }

    api_key = resolve_api_key()
    if not api_key:
        return {
            "query": query,
            "answered": False,
            "stage": "retrieval_only_fallback",
            "decision_note": "未检测到 API 密钥，无法执行第 2 步大模型把关，已降级为仅列出检索候选规矩（不冒充正式结论）。",
            "answer": "当前未配置大模型密钥，系统无法执行第 2 步相关性把关，已停止自动下结论（避免擦边题误答）。下方仅列出检索初筛出的候选规矩，请人工核对后再做判断。",
            "cited_codes": [],
            "gen_ms": 0.0,
            "retrieval": ret,
        }

    # Stage 2 gate: grounded LLM reads ONLY the retrieved rules
    t0 = time.perf_counter()
    try:
        llm_out = _call_gemini_grounded(api_key, query, ret["results"], scope=scope, model=model)
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    except Exception as exc:
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "query": query,
            "answered": False,
            "stage": "retrieval_only_fallback",
            "decision_note": f"大模型接口重试后仍不可用（{type(exc).__name__}），无法执行第 2 步把关，已降级为仅展示候选规矩（不冒充正式结论）。",
            "answer": "大模型把关服务暂时不可用，系统无法确认下方规矩能否直接回答此问题，已停止自动下结论（避免擦边题误答）。请结合下方初筛候选规矩转人工复核。",
            "cited_codes": [],
            "gen_ms": gen_ms,
            "retrieval": ret,
        }

    valid_codes = {r["code"] for r in ret["results"]}
    cited = [c for c in (llm_out.get("cited_codes") or []) if c in valid_codes]
    can_answer = bool(llm_out.get("can_answer"))
    reason = str(llm_out.get("reason") or "").strip()
    answer_text = str(llm_out.get("answer") or "").strip()

    if not can_answer:
        return {
            "query": query,
            "answered": False,
            "stage": "blocked_by_llm_guard",
            "decision_note": f"第 1 步搜出了 {len(ret['results'])} 条候选规矩，但第 2 步（大模型读一眼把关）发现答非所问，主动拒答：{reason}",
            "answer": answer_text or "当前知识库中没有能直接回答这个问题的规矩，已拒绝回答，建议转人工确认。",
            "cited_codes": [],
            "gen_ms": gen_ms,
            "model": model,
            "retrieval": ret,
        }

    return {
        "query": query,
        "answered": True,
        "stage": "answered_with_evidence",
        "decision_note": f"第 1 步挑出 {len(ret['results'])} 条规矩，第 2 步大模型严格依据原文作答（引用 {', '.join(cited) if cited else '检索规矩'}）。{reason}",
        "answer": answer_text,
        "cited_codes": cited,
        "gen_ms": gen_ms,
        "model": model,
        "retrieval": ret,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Full RAG QA CLI (Retrieval + Grounded LLM)")
    parser.add_argument("query", help="Question to ask")
    parser.add_argument("--mode", default="hybrid_v3", choices=["hybrid_v3", "hybrid_v1", "lexical_only", "vector_only"])
    parser.add_argument("--scope", default="public", choices=["public", "all"])
    args = parser.parse_args()

    res = ask(args.query, mode=args.mode, scope=args.scope)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
