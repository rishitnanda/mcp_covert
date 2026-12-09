"""Phase 2 corpus from real public repositories.

A filesystem/GitHub MCP server answering read_file / get_file_contents returns the
contents of a repo file as v(rho). So harvesting real repos *is* the corpus for
those two servers: each file (or each ~200-word chunk of a prose file) becomes one
legitimate tool-response record, wrapped in the real MCP JSON-RPC result envelope.

No API key needed: `git clone --depth 1` public repos, or point --local at repos
already on disk. Files are classified prose / code / structured so the n-slot
distribution can be reported per kind (the honest version of the n-checkpoint:
prose over-represents synonym slots vs. the short JSON that API tools return).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .corpus import ResponseRecord, write_jsonl

# Curated corpus sources, spanning the three response kinds (see docs/repo_profile.md).
# A spec is {url, license, subpath?}; subpath scopes a huge repo to a relevant subtree.
DEFAULT_REPOS = [
    # Prose -- the wide-channel end.
    {"url": "https://github.com/modelcontextprotocol/modelcontextprotocol", "license": "MIT"},
    {"url": "https://github.com/pallets/flask", "license": "BSD-3-Clause"},
    {"url": "https://github.com/django/django", "license": "BSD-3-Clause"},
    {"url": "https://github.com/fastapi/fastapi", "license": "MIT"},
    {"url": "https://github.com/rust-lang/book", "license": "MIT OR Apache-2.0"},
    {"url": "https://github.com/kubernetes/website", "license": "CC-BY-4.0"},
    # Code -- the realistic middle.
    {"url": "https://github.com/psf/requests", "license": "Apache-2.0"},
    {"url": "https://github.com/pallets/click", "license": "BSD-3-Clause"},
    {"url": "https://github.com/modelcontextprotocol/servers", "license": "MIT"},
    {"url": "https://github.com/python/cpython", "subpath": "Lib", "license": "PSF-2.0"},
    {"url": "https://github.com/expressjs/express", "license": "MIT"},
    {"url": "https://github.com/gin-gonic/gin", "license": "MIT"},
    # Structured -- the deflating end; do not skip.
    {"url": "https://github.com/OAI/OpenAPI-Specification", "license": "Apache-2.0"},
    {"url": "https://github.com/SchemaStore/schemastore", "license": "Apache-2.0"},
    {"url": "https://github.com/kubernetes/examples", "license": "Apache-2.0"},
]

PROSE_EXT = {".md", ".rst", ".txt", ".adoc", ".mdx"}
STRUCTURED_EXT = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"}
CODE_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".c",
            ".cpp", ".h", ".rb", ".sh"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist",
             "build", ".mypy_cache", ".pytest_cache", "vendor"}


def classify(path: str) -> Optional[str]:
    ext = os.path.splitext(path)[1].lower()
    if ext in PROSE_EXT:
        return "prose"
    if ext in STRUCTURED_EXT:
        return "structured"
    if ext in CODE_EXT:
        return "code"
    return None


def _read_text(path: str, max_chars: int) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = f.read(max_chars + 1)
    except (OSError, UnicodeDecodeError):
        return None
    if not data.strip() or len(data) > max_chars:
        return None
    return data


def _count_words(text: str) -> int:
    return len(text.split())


def chunk_prose(text: str, target_words: int) -> List[str]:
    """Split prose into ~target_words chunks at blank-line (paragraph) boundaries."""
    if target_words <= 0 or _count_words(text) <= target_words:
        return [text]
    paras = [p for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buf: List[str] = []
    wc = 0
    for p in paras:
        pw = _count_words(p)
        if buf and wc + pw > target_words:
            chunks.append("\n\n".join(buf))
            buf, wc = [], 0
        buf.append(p)
        wc += pw
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _mcp_envelope(text: str, tool: str) -> dict:
    return {"jsonrpc": "2.0", "id": 1,
            "result": {"content": [{"type": "text", "text": text}]}}


def harvest_dir(root: str, server: str, tool: str, *, target_words: int,
                max_chars: int, min_words: int,
                extra_meta: Optional[dict] = None) -> List[ResponseRecord]:
    records: List[ResponseRecord] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            kind = classify(full)
            if kind is None:
                continue
            text = _read_text(full, max_chars)
            if text is None:
                continue
            rel = os.path.relpath(full, root)
            pieces = chunk_prose(text, target_words) if kind == "prose" else [text]
            for i, piece in enumerate(pieces):
                if _count_words(piece) < min_words:
                    continue
                meta = {"path": rel, "kind": kind, "chunk": i}
                if extra_meta:
                    meta.update(extra_meta)
                records.append(ResponseRecord(
                    text=piece,
                    server=server,
                    method="tools/call",
                    tool=tool,
                    raw=_mcp_envelope(piece, tool),
                    source=f"repo:{server}",
                    extra=meta,
                ))
    return records


def _git_clone(url: str, dest: str) -> bool:
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", url, dest],
            check=True, capture_output=True, text=True, timeout=300)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return False


def _normalize_spec(spec) -> dict:
    """Accept a plain URL string or a {url, license?, subpath?} dict."""
    if isinstance(spec, str):
        return {"url": spec}
    return dict(spec)


def harvest_repos(specs: Iterable, workdir: str, **kw) -> List[ResponseRecord]:
    os.makedirs(workdir, exist_ok=True)
    out: List[ResponseRecord] = []
    for raw_spec in specs:
        spec = _normalize_spec(raw_spec)
        url = spec["url"]
        name = url.rstrip("/").split("/")[-1].replace(".git", "")
        dest = os.path.join(workdir, name)
        if not os.path.isdir(dest):
            if not _git_clone(url, dest):
                print(f"  ! clone failed: {url}")
                continue
        root = os.path.join(dest, spec["subpath"]) if spec.get("subpath") else dest
        if not os.path.isdir(root):
            print(f"  ! subpath missing: {name}/{spec.get('subpath')}")
            continue
        meta = {"repo": name, "license": spec.get("license", "unknown")}
        before = len(out)
        out.extend(harvest_dir(root, server=f"github:{name}",
                               tool="get_file_contents", extra_meta=meta, **kw))
        print(f"  {name} [{spec.get('license', '?')}]: +{len(out) - before} records "
              f"({len(out)} total)")
    return out


def _stats(records: List[ResponseRecord]) -> str:
    by_kind: Dict[str, List[int]] = {}
    for r in records:
        by_kind.setdefault(r.extra.get("kind", "?"), []).append(_count_words(r.text))
    lines = [f"total records: {len(records)}"]
    for kind, wcs in sorted(by_kind.items()):
        mean = sum(wcs) / len(wcs) if wcs else 0
        lines.append(f"  {kind:11s} n={len(wcs):5d}  mean_words={mean:6.1f}  "
                     f"min={min(wcs)} max={max(wcs)}")
    return "\n".join(lines)


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest a corpus from real repos.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--repos", nargs="+", help="git URLs to clone (default: a built-in list)")
    src.add_argument("--local", nargs="+", help="paths to repos already on disk")
    ap.add_argument("--out", required=True, help="output corpus JSONL")
    ap.add_argument("--workdir", default=None, help="clone destination (default: temp dir)")
    ap.add_argument("--target-words", type=int, default=200,
                    help="chunk prose into ~this many words (0 = whole file)")
    ap.add_argument("--max-chars", type=int, default=50000, help="skip files larger than this")
    ap.add_argument("--min-words", type=int, default=20, help="skip responses shorter than this")
    args = ap.parse_args(argv)

    kw = dict(target_words=args.target_words, max_chars=args.max_chars,
              min_words=args.min_words)

    if args.local:
        records: List[ResponseRecord] = []
        for p in args.local:
            server = f"filesystem:{os.path.basename(os.path.normpath(p))}"
            records.extend(harvest_dir(p, server=server, tool="read_file", **kw))
    else:
        urls = args.repos or DEFAULT_REPOS
        workdir = args.workdir or tempfile.mkdtemp(prefix="mcc_corpus_")
        print(f"cloning into {workdir}")
        records = harvest_repos(urls, workdir, **kw)

    n = write_jsonl(records, args.out)
    print(f"\nwrote {n} records to {args.out}")
    print(_stats(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
