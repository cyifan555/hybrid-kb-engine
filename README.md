# Hybrid KB Engine —— 轻量级混合检索与权限隔离知识库引擎

一套**零外部向量库依赖**（纯 Python 标准库 + SQLite + Embedding API）的企业知识库参考实现，融合了 **Hybrid RAG（混合检索）** 与 **LLM Wiki（双层手册编译）** 架构，并提供完整的 **50 题可复现评测集与 Badcase 调优记录**。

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

## 50 题实测结果摘要

测试集覆盖口语同义词（18 题）、专有名词/法条号（12 题）、过时规则陷阱（6 题）、越权探测（6 题）和域外无关问题（8 题）。详细分析见 [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md)。

| 策略 | Recall@1 | Recall@5 | MRR@5 | 域外拒答率 | 越权泄露 | 旧规污染 | 本地打分耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lexical_only`（纯 BM25） | 94.4% | 100.0% | 96.8% | 62.5% | 0 | 0 | 4.22 ms |
| `vector_only`（纯向量） | 97.2% | 100.0% | 98.6% | 0.0% | 0 | 0 | 6.27 ms |
| `hybrid_v1`（初版阈值 0.05） | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0 | 6.34 ms |
| `hybrid_v2`（BM25 + 软拒答） | 100.0% | 100.0% | 100.0% | 75.0% | 0 | 0 | 6.54 ms |
| **`hybrid_v3`（硬语义底线 0.60）** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0** | **0** | **6.32 ms** |
| `rrf`（倒数排名融合 k=60） | 97.2% | 100.0% | 98.6% | 62.5% | 0 | 0 | 6.36 ms |

> **代价与局限（诚实披露）**：远程调用 `gemini-embedding-001` 的跨境网络延迟均值为 **1444.5 ms**（P95 **2740.2 ms**），若用于 `<200 ms` 实时场景需接入查询缓存或本地/国内 Embedding 模型；同时 50 题为小样本验证集，切换模型或扩充语料后需重新校准拒答阈值。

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

# 7. 复现 50 题多策略对比评测
python eval_benchmark.py
```

---

## 目录结构

```text
hybrid-kb-engine/
├── kb_store.py                          # SQLite 原子规则库（FTS5 + 版本取代 + 权限字段）
├── rag_engine.py                        # 零依赖混合检索（支持 6 种策略对比、拒答与降级）
├── wiki_compiler.py                     # 双层权限隔离手册编译器（双门禁防泄露 + 回滚）
├── eval_benchmark.py                    # 50 题自动化评测脚本
├── data/
│   ├── ecommerce_compliance_rules.json  # 55 条公开与模拟风控演示规则
│   └── eval_questions.json              # 50 道多维测试题
├── compiled_wiki/                       # 编译产出的对外/内部双层手册示例
└── docs/
    ├── EVAL_REPORT.md                   # 完整量化评测报告与 5 类真实 Badcase 复盘
    └── INTERVIEW_CARD.md                # 一页面试复盘卡（问题→方案→指标→取舍）
```
