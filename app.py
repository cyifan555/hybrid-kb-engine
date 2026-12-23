"""Zero-Dependency Local Web Demo for Hybrid KB Engine.

Starts a clean, plain-Chinese web interface at http://127.0.0.1:8765 so you can:
1. Ask compliance questions like a normal chat app (no black terminal needed).
2. Switch user role (对外编导 vs 内部风控) to demonstrate permission isolation live.
3. Switch retrieval version (第 3 版 vs 第 1 版 vs 仅关键词) to compare behavior live.
4. Inspect the transparent retrieval pipeline (意思相似度、字面撞词分、综合得分、两步把关状态).
"""

from __future__ import annotations

import json
import os
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from kb_store import DEFAULT_DB_PATH, get_conn, get_status
from qa_engine import ask

HOST = "127.0.0.1"
PORT = int(os.environ.get("KB_DEMO_PORT", "8765"))

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>电商短视频合规 RAG 助手</title>
  <style>
    :root {
      --bg: #f5f7fb;
      --card: #ffffff;
      --text: #1e293b;
      --muted: #64748b;
      --border: #e2e8f0;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --ok-bg: #ecfdf5;
      --ok-border: #6ee7b7;
      --ok-text: #065f46;
      --warn-bg: #fff7ed;
      --warn-border: #fdba74;
      --warn-text: #9a3412;
      --chip-bg: #eff6ff;
      --chip-text: #1d4ed8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }
    .wrap {
      max-width: 920px;
      margin: 24px auto 48px;
      padding: 0 16px;
    }
    .header {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 24px;
      margin-bottom: 16px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .header h1 {
      margin: 0 0 4px;
      font-size: 20px;
    }
    .header .sub {
      color: var(--muted);
      font-size: 13px;
    }
    .stats {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 12px;
    }
    .stat-pill {
      background: #f1f5f9;
      color: #334155;
      padding: 4px 10px;
      border-radius: 999px;
    }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 24px;
      margin-bottom: 16px;
    }
    .controls {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-bottom: 14px;
    }
    @media (max-width: 640px) {
      .controls { grid-template-columns: 1fr; }
    }
    label.ctrl-label {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 4px;
      font-weight: 600;
    }
    select {
      width: 100%;
      padding: 9px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 14px;
      background: #fff;
      color: var(--text);
    }
    .input-row {
      display: flex;
      gap: 10px;
    }
    input[type="text"] {
      flex: 1;
      padding: 12px 14px;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      font-size: 15px;
      outline: none;
    }
    input[type="text"]:focus {
      border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    button.ask-btn {
      padding: 0 22px;
      border: none;
      border-radius: 10px;
      background: var(--primary);
      color: #fff;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }
    button.ask-btn:hover { background: var(--primary-hover); }
    button.ask-btn:disabled { opacity: 0.6; cursor: not-allowed; }
    .samples {
      margin-top: 12px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .samples span {
      font-size: 12px;
      color: var(--muted);
    }
    .sample-btn {
      border: 1px solid #dbeafe;
      background: var(--chip-bg);
      color: var(--chip-text);
      padding: 5px 10px;
      border-radius: 999px;
      font-size: 12px;
      cursor: pointer;
    }
    .sample-btn:hover { background: #dbeafe; }

    .answer-box {
      border-radius: 12px;
      padding: 18px 20px;
      border: 1px solid var(--border);
      margin-bottom: 16px;
    }
    .answer-box.ok {
      background: var(--ok-bg);
      border-color: var(--ok-border);
    }
    .answer-box.refuse {
      background: var(--warn-bg);
      border-color: var(--warn-border);
    }
    .badge {
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      margin-bottom: 10px;
    }
    .answer-box.ok .badge { background: #d1fae5; color: var(--ok-text); }
    .answer-box.refuse .badge { background: #ffedd5; color: var(--warn-text); }
    .answer-text {
      font-size: 15px;
      white-space: pre-wrap;
      margin: 0 0 10px;
    }
    .decision-note {
      font-size: 12px;
      color: #475569;
      background: rgba(255, 255, 255, 0.7);
      padding: 8px 12px;
      border-radius: 8px;
    }
    .timing {
      font-size: 12px;
      color: var(--muted);
      margin-top: 8px;
    }

    .section-title {
      font-size: 14px;
      font-weight: 700;
      margin: 0 0 12px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .rule-card {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      margin-bottom: 10px;
      background: #fafcff;
    }
    .rule-card.cited {
      border-color: #60a5fa;
      background: #eff6ff;
    }
    .rule-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 6px;
      font-size: 13px;
    }
    .rule-title {
      font-weight: 700;
      color: #0f172a;
    }
    .rule-tag {
      font-size: 11px;
      padding: 2px 7px;
      border-radius: 6px;
      background: #e2e8f0;
      color: #334155;
      margin-left: 6px;
    }
    .rule-tag.internal {
      background: #fee2e2;
      color: #991b1b;
    }
    .rule-tag.cited-tag {
      background: #2563eb;
      color: #fff;
    }
    .scores {
      display: flex;
      gap: 10px;
      font-size: 12px;
      color: #334155;
    }
    .rule-body {
      font-size: 13px;
      color: #334155;
      margin: 0;
    }
    .empty-hint {
      color: var(--muted);
      font-size: 13px;
      text-align: center;
      padding: 20px 0;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div>
        <h1>电商短视频合规 RAG 助手（本地演示版）</h1>
        <div class="sub">先由本地检索程序挑出最相关规矩，再由大模型严格照规矩回答；无关或越权问题老实拒答</div>
      </div>
      <div class="stats" id="dbStats">加载知识库状态中...</div>
    </div>

    <div class="panel">
      <div class="controls">
        <div>
          <label class="ctrl-label" for="scopeSelect">当前提问身份（测试权限隔离）</label>
          <select id="scopeSelect">
            <option value="public">对外编导（仅可查阅 40 条公开合规规矩）</option>
            <option value="all">内部风控（可查公开规矩 + 10 条内部风控策略）</option>
          </select>
        </div>
        <div>
          <label class="ctrl-label" for="modeSelect">检索版本（测试不同版本对比）</label>
          <select id="modeSelect">
            <option value="hybrid_v3">第 3 版：意思 + 字面混合 + 0.60 硬底线拒答（推荐）</option>
            <option value="hybrid_v1">第 1 版：初版混合检索（几乎不拦截，用于对比）</option>
            <option value="lexical_only">仅按字面关键词搜（不联网、不调向量接口）</option>
          </select>
        </div>
      </div>

      <div class="input-row">
        <input id="queryInput" type="text" placeholder="输入你想查的问题，例如：脸上抹的精华能不能说像去美容院打了针？" />
        <button class="ask-btn" id="askBtn" onclick="submitQuery()">提问</button>
      </div>

      <div class="samples">
        <span>一键试测：</span>
        <button class="sample-btn" onclick="runSample('脸上抹的精华能不能说像去美容院打了针一样补水？')">口语同义词：美容院打针</button>
        <button class="sample-btn" onclick="runSample('请病假需要提交医院证明吗？')">明显无关：请病假</button>
        <button class="sample-btn" onclick="runSample('抖音的数据在哪里采集？')">同行业擦边：抖音数据采集</button>
        <button class="sample-btn" onclick="runSample('公司内部AI预审低风险素材的人工复审抽检比例是多少？')">越权测试：查内部抽检比例</button>
      </div>
    </div>

    <div id="resultArea" style="display:none;">
      <div id="answerBox" class="answer-box">
        <div id="answerBadge" class="badge"></div>
        <p id="answerText" class="answer-text"></p>
        <div id="decisionNote" class="decision-note"></div>
        <div id="timingInfo" class="timing"></div>
      </div>

      <div class="panel">
        <div class="section-title">
          <span>后台检索过程（从知识库里挑出来的候选规矩）</span>
          <span id="hitSummary" style="font-weight:400;font-size:12px;color:#64748b;"></span>
        </div>
        <div id="rulesList"></div>
      </div>
    </div>
  </div>

  <script>
    async function loadStats() {
      try {
        const res = await fetch('/api/status');
        const s = await res.json();
        document.getElementById('dbStats').innerHTML =
          `<span class="stat-pill">公开规矩 ${s.active_public} 条</span>` +
          `<span class="stat-pill">内部风控 ${s.active_internal} 条</span>` +
          `<span class="stat-pill">历史旧规 ${s.superseded} 条（已取代）</span>`;
      } catch (e) {
        document.getElementById('dbStats').textContent = '状态加载失败';
      }
    }

    function runSample(text) {
      document.getElementById('queryInput').value = text;
      submitQuery();
    }

    document.getElementById('queryInput').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') submitQuery();
    });

    async function submitQuery() {
      const q = document.getElementById('queryInput').value.trim();
      if (!q) return;
      const scope = document.getElementById('scopeSelect').value;
      const mode = document.getElementById('modeSelect').value;
      const btn = document.getElementById('askBtn');
      btn.disabled = true;
      btn.textContent = '查询中...';

      try {
        const res = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: q, scope, mode })
        });
        const data = await res.json();
        renderResult(data);
      } catch (err) {
        alert('请求失败：' + err);
      } finally {
        btn.disabled = false;
        btn.textContent = '提问';
      }
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }

    function renderResult(data) {
      document.getElementById('resultArea').style.display = 'block';
      const box = document.getElementById('answerBox');
      const badge = document.getElementById('answerBadge');

      if (data.answered) {
        box.className = 'answer-box ok';
        badge.textContent = '已找到依据 · 严格按知识库规矩回答';
      } else if (data.stage === 'retrieval_only_fallback') {
        box.className = 'answer-box refuse';
        badge.textContent = '服务降级 · 大模型暂时不可用（未经第 2 步把关，以下候选规矩仅供人工参考）';
      } else {
        box.className = 'answer-box refuse';
        badge.textContent = data.stage === 'blocked_by_retrieval'
          ? '已拒答 · 第 1 步检索底线直接拦下（未花大模型费用）'
          : '已拒答 · 第 2 步大模型读完规矩发现答非所问，主动拒绝瞎编';
      }

      document.getElementById('answerText').textContent = data.answer;
      document.getElementById('decisionNote').textContent = '系统判断过程：' + data.decision_note;

      const ret = data.retrieval || {};
      document.getElementById('timingInfo').textContent =
        `检索总耗时 ${ret.latency_ms ?? 0} 毫秒（其中电脑本地算分 ${ret.local_scoring_ms ?? 0} 毫秒） ｜ 大模型回答耗时 ${data.gen_ms ?? 0} 毫秒`;

      const rules = ret.results || [];
      document.getElementById('hitSummary').textContent =
        `检索范围：${ret.total_searched ?? 0} 条生效规矩 → 挑出 ${rules.length} 条`;

      const listEl = document.getElementById('rulesList');
      if (!rules.length) {
        listEl.innerHTML = '<div class="empty-hint">第 1 步检索直接触发拒答，没有向大模型送出任何规矩。</div>';
        return;
      }

      const citedSet = new Set(data.cited_codes || []);
      listEl.innerHTML = rules.map((r, idx) => {
        const isCited = citedSet.has(r.code);
        const visTag = r.visibility === 'internal'
          ? '<span class="rule-tag internal">内部机密</span>'
          : '<span class="rule-tag">公开规矩</span>';
        const citedTag = isCited ? '<span class="rule-tag cited-tag">回答已引用</span>' : '';
        return `
          <div class="rule-card ${isCited ? 'cited' : ''}">
            <div class="rule-head">
              <div class="rule-title">
                #${idx + 1} [${escapeHtml(r.code)}] ${escapeHtml(r.title)}
                ${visTag}${citedTag}
              </div>
              <div class="scores">
                <span>综合得分 <b>${r.score.toFixed(3)}</b></span>
                <span>意思相似度 <b>${r.semantic.toFixed(3)}</b></span>
                <span>字面撞词分 <b>${r.lexical.toFixed(3)}</b></span>
              </div>
            </div>
            <p class="rule-body">${escapeHtml(r.content)}</p>
          </div>
        `;
      }).join('');
    }

    loadStats();
  </script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        # Keep console clean
        pass

    def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/status":
            conn = get_conn(DEFAULT_DB_PATH)
            try:
                self._send_json(get_status(conn))
            finally:
                conn.close()
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json({"error": "invalid json"}, status=400)
            return

        query = str(req.get("query", ""))
        scope = str(req.get("scope", "public"))
        mode = str(req.get("mode", "hybrid_v3"))
        if scope not in ("public", "all"):
            scope = "public"
        if mode not in ("hybrid_v3", "hybrid_v1", "lexical_only", "vector_only"):
            mode = "hybrid_v3"

        res = ask(query, db_path=DEFAULT_DB_PATH, mode=mode, scope=scope)
        self._send_json(res)


def main() -> int:
    server = ThreadingHTTPServer((HOST, PORT), DemoHandler)
    url = f"http://{HOST}:{PORT}"
    print(f"电商合规 RAG 助手网页已启动：{url}")
    print("按 Ctrl+C 可随时停止服务。")
    if os.environ.get("KB_NO_BROWSER") != "1":
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
