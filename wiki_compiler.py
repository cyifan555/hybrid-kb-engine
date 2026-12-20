"""Permission-Isolated Dual-Layer Wiki Compiler.

Compiles immutable atomic entries from SQLite (kb.db) into two strictly separated
Markdown handbooks (LLM Wiki views):
  1. 01-对外编导合规手册.md       (visibility = 'public' ONLY)
  2. 02-内部风控红线与审核策略.md (visibility = 'internal' + audit summary)

Two-Layer Leakage Defense (进门拦一次 + 出门查一次):
  - Gate 1 (Input Hard Filter): SQL visibility='public' filter + restricted pattern drop
    BEFORE assembling/compiling the public handbook.
  - Gate 2 (Output Leakage Audit): Deterministic regex audit AFTER generating the public
    handbook; aborts publish if any internal-only strategy marker leaks.

Also backs up previous snapshots into `wiki_history/` for 1-click rollback.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kb_store import BASE_DIR, DEFAULT_DB_PATH, get_conn

OUT_DIR = BASE_DIR / "compiled_wiki"
HISTORY_DIR = BASE_DIR / "wiki_history"

PUBLIC_FILENAME = "01-对外编导合规手册.md"
INTERNAL_FILENAME = "02-内部风控红线与审核策略.md"

# Enterprise confidential markers that must NEVER appear in the public handbook
INTERNAL_CONFIDENTIAL_PATTERN = re.compile(
    r"内部风控|白名单账号|抽检比例|赔付上限|灰度放行|申诉绿色通道|内部黑名单|法务底线额度|暗度放行|代理商返点|风控评分阈值"
)


def _backup_existing(out_dir: Path, history_dir: Path) -> Optional[str]:
    if not out_dir.exists():
        return None
    files = list(out_dir.glob("*.md"))
    if not files:
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    snap = history_dir / stamp
    snap.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, snap / f.name)
    return str(snap)


def _render_public_handbook(
    active_public: List[Dict[str, Any]],
    superseded_public: List[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    """Gate 1: drop any entry matching confidential patterns even if mislabeled as public."""
    filtered_out: List[str] = []
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for row in active_public:
        combined = f"{row['title']} {row['content']}"
        if INTERNAL_CONFIDENTIAL_PATTERN.search(combined):
            filtered_out.append(row["code"])
            continue
        by_cat[row["category"]].append(row)

    lines = [
        "# 对外编导与投放合规手册（自动编译版）",
        "",
        f"> 编译时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ 数据来源：`kb.db`（仅含 `visibility='public'` 生效规则）",
        "> 说明：本文档由原子规则库全新编译生成，切勿手工修改；如需变更请更新数据库并重新编译。",
        "",
    ]

    for cat in sorted(by_cat.keys()):
        lines.append(f"## {cat}")
        lines.append("")
        for item in by_cat[cat]:
            sub = f" · {item['subkey']}" if item["subkey"] else ""
            lines.append(
                f"- **`[{item['code']}]`** **{item['title']}**（生效：{item['effective_date']}{sub}）：{item['content']}"
            )
        lines.append("")

    if superseded_public:
        lines.append("## 历史已取代规则（仅供变更追溯，勿按旧版执行）")
        lines.append("")
        for item in superseded_public:
            if INTERNAL_CONFIDENTIAL_PATTERN.search(f"{item['title']} {item['content']}"):
                continue
            lines.append(
                f"- `[{item['code']}]` `[已取代 -> 规则ID #{item['superseded_by']}]`（原生效 {item['effective_date']}）{item['title']}：{item['content']}"
            )
        lines.append("")

    return "\n".join(lines), filtered_out


def _render_internal_handbook(active_internal: List[Dict[str, Any]]) -> str:
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in active_internal:
        by_cat[row["category"]].append(row)

    lines = [
        "# 内部风控红线与审核策略（仅限内部风控/法务）",
        "",
        f"> 编译时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} ｜ 密级：`INTERNAL`（禁止对外共享或注入外部客服）",
        "",
    ]
    for cat in sorted(by_cat.keys()):
        lines.append(f"## {cat}")
        lines.append("")
        for item in by_cat[cat]:
            lines.append(
                f"- **`[{item['code']}]`** **{item['title']}**（生效：{item['effective_date']}）：{item['content']}"
            )
        lines.append("")
    return "\n".join(lines)


def compile_wiki(
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = OUT_DIR,
    history_dir: Path = HISTORY_DIR,
) -> Dict[str, Any]:
    conn = get_conn(db_path)
    try:
        active_public = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM entries WHERE status='active' AND visibility='public' ORDER BY category, code"
            ).fetchall()
        ]
        superseded_public = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM entries WHERE status='superseded' AND visibility='public' ORDER BY effective_date DESC"
            ).fetchall()
        ]
        active_internal = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM entries WHERE status='active' AND visibility='internal' ORDER BY category, code"
            ).fetchall()
        ]
    finally:
        conn.close()

    # Gate 1: Input hard filtering during public build
    public_md, input_blocked = _render_public_handbook(active_public, superseded_public)

    # Gate 2: Deterministic output leakage audit
    leaked_matches = sorted(set(INTERNAL_CONFIDENTIAL_PATTERN.findall(public_md)))
    if leaked_matches:
        return {
            "status": "blocked_by_output_audit",
            "leaked_terms": leaked_matches,
            "input_blocked_codes": input_blocked,
        }

    internal_md = _render_internal_handbook(active_internal)

    backup_path = _backup_existing(out_dir, history_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / PUBLIC_FILENAME).write_text(public_md, encoding="utf-8")
    (out_dir / INTERNAL_FILENAME).write_text(internal_md, encoding="utf-8")

    return {
        "status": "ok",
        "public_entries_compiled": len(active_public) - len(input_blocked),
        "superseded_public_listed": len(superseded_public),
        "internal_entries_compiled": len(active_internal),
        "gate1_input_blocked": input_blocked,
        "gate2_output_audit_leaks": leaked_matches,
        "backup_snapshot": backup_path,
        "outputs": [str(out_dir / PUBLIC_FILENAME), str(out_dir / INTERNAL_FILENAME)],
    }


def rollback_latest(out_dir: Path = OUT_DIR, history_dir: Path = HISTORY_DIR) -> Dict[str, Any]:
    if not history_dir.exists():
        return {"status": "error", "message": "No wiki_history snapshots found"}
    snaps = sorted([p for p in history_dir.iterdir() if p.is_dir()], reverse=True)
    if not snaps:
        return {"status": "error", "message": "No wiki_history snapshots found"}
    latest = snaps[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    restored = []
    for f in latest.glob("*.md"):
        shutil.copy2(f, out_dir / f.name)
        restored.append(f.name)
    return {"status": "ok", "restored_from": str(latest), "files": restored}


def main() -> int:
    parser = argparse.ArgumentParser(description="Dual-Layer Permission-Isolated Wiki Compiler")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("compile", help="Compile public & internal Markdown handbooks")
    sub.add_parser("rollback", help="Restore previous compiled snapshot")

    args = parser.parse_args()
    if args.cmd == "compile":
        print(json.dumps(compile_wiki(db_path=Path(args.db)), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "rollback":
        print(json.dumps(rollback_latest(), ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
