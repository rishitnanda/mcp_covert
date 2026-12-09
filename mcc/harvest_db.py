"""Harvest real DB query results as MCP tool responses (the `db_dump` domain).

A database MCP server answering `query` returns result sets as v(rho). We load a
REAL public tabular dataset (Titanic by default) into an in-memory sqlite DB, run a
battery of realistic SELECT queries, and render each result set the way an MCP sqlite
server does (a markdown table). Each rendered result becomes one legitimate
tool-response record in the shared schema.

Stdlib only (urllib + sqlite3 + csv). `tool="query"`, `method="database/query"` so
profile_domains.fine_domain tags it `db_dump`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
import urllib.request
from typing import List, Optional

from .corpus import ResponseRecord, write_jsonl

DEFAULT_CSV = ("https://raw.githubusercontent.com/datasciencedojo/datasets/"
               "master/titanic.csv")
TABLE = "passengers"


def _fetch_csv(url: str) -> List[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "mcc-corpus-harvester"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def _load_sqlite(rows: List[dict]) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    cols = list(rows[0].keys())
    coldef = ", ".join(f'"{c}" TEXT' for c in cols)
    con.execute(f"CREATE TABLE {TABLE} ({coldef})")
    placeholders = ", ".join("?" for _ in cols)
    con.executemany(
        f"INSERT INTO {TABLE} VALUES ({placeholders})",
        [[r.get(c, "") for c in cols] for r in rows],
    )
    con.commit()
    return con


def _render_table(headers: List[str], rows: List[tuple], max_rows: int = 25) -> str:
    """Render a result set as a markdown table (how an MCP sqlite server replies)."""
    shown = rows[:max_rows]
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in shown:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows)} rows total, {max_rows} shown)")
    else:
        lines.append(f"({len(rows)} row{'s' if len(rows) != 1 else ''})")
    return "\n".join(lines)


def _build_queries(con: sqlite3.Connection) -> List[str]:
    """Generate many DISTINCT realistic SELECT queries over the real columns."""
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({TABLE})")]

    def distinct_vals(col: str, limit: int = 12) -> List[str]:
        try:
            vals = [r[0] for r in con.execute(
                f'SELECT DISTINCT "{col}" FROM {TABLE} '
                f'WHERE "{col}" IS NOT NULL AND "{col}" != "" LIMIT {limit}')]
            return [v for v in vals if v is not None]
        except sqlite3.Error:
            return []

    def is_numeric(col: str) -> bool:
        try:
            rows = con.execute(
                f'SELECT "{col}" FROM {TABLE} WHERE "{col}" != "" LIMIT 30').fetchall()
            n = 0
            for (v,) in rows:
                float(v); n += 1
            return n >= 5
        except (ValueError, TypeError, sqlite3.Error):
            return False

    cat_cols = [c for c in cols if 0 < len(distinct_vals(c)) <= 8]
    num_cols = [c for c in cols if is_numeric(c)]
    projections = [["*"]]
    if len(cols) >= 5:
        projections += [cols[:3], cols[:5], [cols[0]] + cols[2:4], cols[1:4]]

    def sel_of(proj):
        return ", ".join(f'"{c}"' if c != "*" else "*" for c in proj)

    queries: List[str] = []
    orders = ["", f' ORDER BY "{cols[0]}"', f' ORDER BY "{cols[-1]}" DESC']
    limits = [10, 25, 50, 100]

    # 1. single categorical filter
    for col in cat_cols:
        for val in distinct_vals(col):
            safe = str(val).replace("'", "''")
            for proj in projections[:3]:
                for lim in limits:
                    queries.append(
                        f"SELECT {sel_of(proj)} FROM {TABLE} "
                        f'WHERE "{col}" = \'{safe}\' LIMIT {lim}')

    # 2. two-column AND filters (real value pairs that occur)
    for i, c1 in enumerate(cat_cols):
        for c2 in cat_cols[i + 1:]:
            for v1 in distinct_vals(c1, 6):
                for v2 in distinct_vals(c2, 6):
                    s1 = str(v1).replace("'", "''")
                    s2 = str(v2).replace("'", "''")
                    for lim in (10, 50):
                        queries.append(
                            f"SELECT * FROM {TABLE} WHERE "
                            f'"{c1}" = \'{s1}\' AND "{c2}" = \'{s2}\' LIMIT {lim}')

    # 3. numeric range filters
    for col in num_cols:
        for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 60), (60, 200)]:
            for lim in (10, 50):
                queries.append(
                    f'SELECT * FROM {TABLE} WHERE "{col}" != "" AND '
                    f'CAST("{col}" AS REAL) BETWEEN {lo} AND {hi} LIMIT {lim}')

    # 4. ordered / plain projections
    for proj in projections:
        for order in orders:
            for lim in limits:
                queries.append(f"SELECT {sel_of(proj)} FROM {TABLE}{order} LIMIT {lim}")

    # 5. aggregations
    for col in cat_cols:
        queries.append(
            f'SELECT "{col}", COUNT(*) AS n FROM {TABLE} GROUP BY "{col}" ORDER BY n DESC')
        for ncol in num_cols:
            queries.append(
                f'SELECT "{col}", AVG(CAST("{ncol}" AS REAL)) AS avg_{ncol} '
                f'FROM {TABLE} WHERE "{ncol}" != "" GROUP BY "{col}"')
        for col2 in cat_cols:
            if col2 != col:
                queries.append(
                    f'SELECT "{col}", "{col2}", COUNT(*) AS n FROM {TABLE} '
                    f'GROUP BY "{col}", "{col2}"')

    # dedup, preserve order
    seen = set()
    uniq = []
    for q in queries:
        if q not in seen:
            seen.add(q)
            uniq.append(q)
    return uniq


def harvest(csv_url: str, target: int) -> List[ResponseRecord]:
    rows = _fetch_csv(csv_url)
    print(f"loaded {len(rows)} rows, {len(rows[0])} columns from CSV")
    con = _load_sqlite(rows)
    queries = _build_queries(con)
    print(f"generated {len(queries)} distinct queries")
    records: List[ResponseRecord] = []
    for idx, q in enumerate(queries):
        if len(records) >= target:
            break
        try:
            cur = con.execute(q)
            headers = [d[0] for d in cur.description]
            result = cur.fetchall()
        except sqlite3.Error:
            continue
        if not result:
            continue
        text = f"Query: {q}\n\n" + _render_table(headers, result)
        records.append(ResponseRecord(
            text=text,
            server="sqlite:titanic",
            method="database/query",
            tool="query",
            raw={"jsonrpc": "2.0", "id": 1,
                 "result": {"content": [{"type": "text", "text": text}]}},
            source=f"db:titanic:q{idx}",
            extra={"query": q, "kind": "structured", "n_rows": len(result)},
        ))
    con.close()
    return records


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest DB query results as MCP responses.")
    ap.add_argument("--out", required=True, help="output corpus JSONL")
    ap.add_argument("--csv-url", default=DEFAULT_CSV)
    ap.add_argument("--target", type=int, default=500)
    args = ap.parse_args(argv)

    records = harvest(args.csv_url, args.target)
    n = write_jsonl(records, args.out)
    print(f"\nwrote {n} db-query records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
