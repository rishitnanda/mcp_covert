"""Phase 2 corpus: the record schema, a JSONL store, and loaders.

A corpus is a list of legitimate MCP tool responses (the cover distribution D).
We store the human-facing response text v(rho) plus provenance. Loaders:
  * from JSONL (round-trip);
  * from an MCP JSON-RPC result object (extracts result.content[*].text etc.);
  * best-effort from a sqlite telemetry DB (schema-agnostic scan for JSON blobs).

The real-server driver (stand up npx MCP servers, run agent workflows, log every
response verbatim) is the Phase 2 proper step and is intentionally left as a thin
entry point -- it needs server processes and an agent/LLM, decided separately.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, List, Optional


@dataclass
class ResponseRecord:
    text: str                     # v(rho): the human-facing response text
    server: Optional[str] = None
    method: Optional[str] = None
    tool: Optional[str] = None
    raw: Optional[Any] = None     # original JSON-RPC result, if available
    source: Optional[str] = None  # provenance tag (loader name)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def extract_text_from_result(result: Any) -> List[str]:
    """Pull human-facing text out of an MCP tool result.

    Handles the common shapes: {"result": {"content": [{"type":"text","text":...}]}},
    {"result": {"content": "..."}}, and nested result/text fields. Returns every
    text fragment found (usually one).
    """
    texts: List[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "text" and isinstance(node.get("text"), str):
                texts.append(node["text"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(result)
    return texts


def write_jsonl(records: Iterable[ResponseRecord], path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str) -> List[ResponseRecord]:
    out: List[ResponseRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out.append(ResponseRecord(**d))
    return out


def texts_of(records: Iterable[ResponseRecord]) -> List[str]:
    return [r.text for r in records]


def load_from_sqlite(db_path: str, source: str = "sqlite") -> List[ResponseRecord]:
    """Best-effort, schema-agnostic extraction of response text from a telemetry DB.

    Scans every text column of every table; any value that parses as JSON and
    contains MCP result text is captured. Robust to unknown schemas so it works
    across the several telemetry DBs in the shield repo.
    """
    records: List[ResponseRecord] = []
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")]
    for t in tables:
        try:
            rows = con.execute(f"SELECT * FROM {t}").fetchall()
        except sqlite3.Error:
            continue
        for row in rows:
            for key in row.keys():
                val = row[key]
                if not isinstance(val, (str, bytes)):
                    continue
                s = val.decode("utf-8", "ignore") if isinstance(val, bytes) else val
                try:
                    obj = json.loads(s)
                except (json.JSONDecodeError, ValueError):
                    continue
                for text in extract_text_from_result(obj):
                    if text.strip():
                        records.append(ResponseRecord(
                            text=text, source=f"{source}:{t}.{key}", raw=obj))
    con.close()
    return records


def load_from_shield_repo(repo_root: str) -> List[ResponseRecord]:
    """Starter corpus from the shield repo's telemetry DBs (thin; see Phase 2 risk)."""
    records: List[ResponseRecord] = []
    for name in os.listdir(repo_root):
        if name.endswith(".db"):
            path = os.path.join(repo_root, name)
            try:
                records.extend(load_from_sqlite(path, source=f"shield:{name}"))
            except sqlite3.Error:
                continue
    return records


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build a response corpus (Phase 2).")
    ap.add_argument("--from-shield", metavar="REPO_ROOT",
                    help="extract a starter corpus from a mcp_secure repo's telemetry DBs")
    ap.add_argument("--from-sqlite", metavar="DB", help="extract from one sqlite DB")
    ap.add_argument("--out", required=True, help="output JSONL path")
    args = ap.parse_args(argv)

    records: List[ResponseRecord] = []
    if args.from_shield:
        records = load_from_shield_repo(args.from_shield)
    elif args.from_sqlite:
        records = load_from_sqlite(args.from_sqlite)
    else:
        ap.error("one of --from-shield / --from-sqlite is required")

    n = write_jsonl(records, args.out)
    lens = [len(r.text) for r in records]
    mean_len = sum(lens) / len(lens) if lens else 0
    print(f"wrote {n} response records to {args.out}")
    print(f"mean response length: {mean_len:.1f} chars; "
          f"min={min(lens) if lens else 0}, max={max(lens) if lens else 0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
