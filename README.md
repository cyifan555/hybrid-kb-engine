# Hybrid KB Engine —— 轻量级混合检索与权限隔离知识库引擎

一套**零外部向量库依赖**（纯 Python 标准库 + SQLite + Embedding API）的企业知识库参考实现，融合了 **Hybrid RAG（混合检索 + 生成层严据原文把关）** 与 **LLM Wiki（双层手册编译）** 架构，并提供 **50 题开发集调优** 与 **30 题独立留出盲测集（Held-out）** 的完整可复现记录。

> 验证场景：**电商短视频广告合规规则知识库**（55 条规则：40 条对外生效规则 + 10 条模拟内部风控策略 + 5 条历史取代旧规）。底层引擎与具体行业解耦，更换 JSON 数据即可迁移至企业制度、客服 FAQ 或产品文档场景。

---

## 系统架构

```mermaid
flowchart TD
    A["结构化规则数据<br/>data/ecommerce_compliance_rules.json"] --> B[("SQLite 原子规则库 kb.db<br/>单一数据源 · FTS5 · 版本取代 · 权限字段")]
    B --> C["路径一：Hybrid RAG 精准检索<br/>rag_engine.py"]
    B --> D["路径二：权限隔离手册编译<br/>wiki_compiler.py"]
    C --> C1["768 维语义向量 + BM25 + 时间新鲜度<br/>硬语义底线拒答 · 断网自动降级"]
    D --> D1["Gate 1 输入过滤 + Gate 2 输出审计"]
    D1 --> D2["01-对外编导合规手册.md（public）"]
    D1 --> D3["02-内部风控红线与审核策略.md（internal）"]
    C1 --> E["50 题自动评测基准<br/>eval_benchmark.py → EVAL_REPORT.md"]
```

---

## 核心特性

1. **存储与展示分离（Single Source of Truth）**：SQLite 维护不可变原子规则与去重 Hash，Markdown 手册由数据库全新编译生成，支持每次编译自动备份至 `wiki_history/` 与一键回滚。
2. **非破坏性版本取代（Superseding）**：新规则入库时自动将旧规则标记为 `status='superseded'` 并记录取代链，检索默认仅查生效规则（旧规污染 = 0），同时保留完整历史溯源。
3. **两道防线权限隔离**：检索层按 `scope='public'|'all'` 隔离；手册编译层先经 **Gate 1（输入硬过滤）** 剔除敏感条目，再经 **Gate 2（输出泄露审计）** 校验成品文档。
4. **混合检索 + 兜底拒答 + 优雅降级**：融合语义相似度、BM25-lite 词法匹配与时间新鲜度；设置硬语义底线拦截无关问题与跨领域高频词误触发；无 API Key 或断网时自动降级为本地词法检索。

---

## 评测结果摘要（开发集调优 + 独立留出集盲测）

为避免“在同一张考卷上调参再拿同一张考卷报 100%”（过拟合），本项目严格拆分了**开发集**与**留出盲测集**：

### 1. 50 题开发集（用于调参、对比 6 种策略与抓 Badcase）

覆盖口语同义词（18 题）、专有名词/法条号（12 题）、过时规则陷阱（6 题）、越权探测（6 题）和域外无关问题（8 题）。详细分析见 [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md)。

| 策略 | Recall@1 | Recall@5 | MRR@5 | 域外拒答率 | 越权泄露 | 旧规污染 | 本地打分耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lexical_only`（纯 BM25） | 94.4% | 100.0% | 96.8% | 62.5% | 0 | 0 | 4.22 ms |
| `vector_only`（纯向量） | 97.2% | 100.0% | 98.6% | 0.0% | 0 | 0 | 6.27 ms |
| `hybrid_v1`（初版阈值 0.05） | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0 | 6.34 ms |
| `hybrid_v2`（BM25 + 软拒答） | 100.0% | 100.0% | 100.0% | 75.0% | 0 | 0 | 6.54 ms |
| **`hybrid_v3`（硬语义底线 0.60）** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0** | **0** | **6.32 ms** |
| `rrf`（倒数排名融合 k=60） | 97.2% | 100.0% | 98.6% | 62.5% | 0 | 0 | 6.36 ms |

### 2. 30 题留出盲测集（Held-out：先冻结题目、再标注、不改参数单次验收）

为检验真实泛化能力，另建 30 道调参从未见过的新题（13 道库内能答 + 17 道该拒答，含 7 道同行业擦边题与 4 道越权探测），Git 冻结留痕后再运行（详见 [docs/HELDOUT_REPORT.md](docs/HELDOUT_REPORT.md)）：

| 评测层级 | 库内命中 | 该拒答题拦截（17 题） | 内部泄露 | 暴露的真实边界 |
|---|---|---|---|---|
| **仅检索层（`hybrid_v3`）** | Top-1 **12/13（92.3%）**<br/>Top-5 **13/13** | **10/17（58.8%）** | 0 | 7 道同行业擦边题语义分在 `0.63～0.69`，与正经题最低分 `0.634`（H01）重叠，单靠阈值永远分不开 |
| **完整两级防线（检索 + 大模型把关）** | **13/13**（Top-5 救回 H01） | **17/17**（检索拦 10 + 大模型把关拦 7） | 0 | 首轮 8/30 次遇到跨境接口偶发报错触发降级，曾导致 H21 绕过把关（重试后通过）；现已为 `qa_engine.py` 补上自动重试并将彻底降级改为“未把关、仅列候选规矩供人工核对” |

> **代价与局限（诚实披露）**：远程调用 `gemini-embedding-001` 的跨境网络延迟均值为 **1444.5 ms**（P95 **2740.2 ms**），若用于 `<200 ms` 实时场景需接入查询缓存或本地/国内 Embedding 模型；留出集样本量仍偏小（13 题能答 / 17 题拒答），统计上不能宣称线上准确率 100%，切换模型或扩充语料后需重新收真实业务题校准。

---

## 快速开始

```bash
# 1. 复制环境变量模板并填入自己的 GEMINI_API_KEY（不填也可自动降级为纯关键词模式）
cp .env.example .env

# 2. 导入 55 条电商合规演示规则
python kb_store.py import data/ecommerce_compliance_rules.json --reset

# 3. 为规则生成 768 维语义向量（需配置 GEMINI_API_KEY）
python rag_engine.py index

# 4. 启动本地中文演示网页（浏览器打开 http://127.0.0.1:8765，推荐！）
python app.py

# 5. 或使用命令行单次检索 / 完整问答
python rag_engine.py query "脸上抹的精华能不能说像去美容院打了针一样补水？" --mode hybrid_v3 --scope public
python qa_engine.py "抖音的数据在哪里采集？" --mode hybrid_v3 --scope public

# 6. 编译双层权限隔离手册（输出到 compiled_wiki/）
python wiki_compiler.py compile

# 7. 复现 50 题开发集对比评测 / 30 题留出盲测集
python eval_benchmark.py
python eval_heldout.py
```

---

## 目录结构

```text
hybrid-kb-engine/
├── kb_store.py                          # SQLite 原子规则库（FTS5 + 版本取代 + 权限字段）
├── rag_engine.py                        # 零依赖混合检索（支持 6 种策略对比、拒答与降级）
├── qa_engine.py                         # 完整两级 RAG 问答（检索底线 + 大模型严据原文把关 + 重试与安全降级）
├── app.py                               # 纯标准库本地中文交互演示网页（http://127.0.0.1:8765）
├── wiki_compiler.py                     # 双层权限隔离手册编译器（双门禁防泄露 + 回滚）
├── eval_benchmark.py                    # 50 题开发集多策略对比评测脚本
├── eval_heldout.py                      # 30 题独立留出盲测集评测脚本
├── data/
│   ├── ecommerce_compliance_rules.json  # 55 条公开与模拟风控演示规则
│   ├── eval_questions.json              # 50 道开发集测试题
│   ├── heldout_questions.json           # 30 道盲写冻结的留出测试题
│   └── heldout_labels.json              # 运行前冻结的留出集标准答案
├── compiled_wiki/                       # 编译产出的对外/内部双层手册示例
└── docs/
    ├── EVAL_REPORT.md                   # 50 题开发集评测报告与 Badcase 调优记录
    ├── HELDOUT_REPORT.md                # 30 题独立留出盲测报告与降级漏洞复盘
    └── INTERVIEW_CARD.md                # 大白话面试复盘卡 + 面试官黑话对照表
```
