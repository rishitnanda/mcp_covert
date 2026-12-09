"""Unified dataset loader for external steganography evaluation.

Loads encoded text from any of the target datasets and yields (text, metadata)
pairs ready for `phi.blocks(text)` evaluation.  No LLM involved — the proxy is
a static inspector run over pre-built texts.

Supported formats
-----------------
* HuggingFace Parquet  (Stego Collusion Detection v3, StegoBench)
* JSONL                (StegoBench synonym scheme files, generic)
* CSV / TSV            (generic fallback)
* Plain text           (LLM Seeds generated-text dumps, one response per line)
* Directory of files   (each file = one response)

Dataset-specific loaders auto-detect schema fields and expose a consistent
`DatasetEntry` with `.text`, `.label`, `.encoding_method`, `.source`.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)


# ─────────────────────────── core data model ───────────────────────────────

@dataclass
class DatasetEntry:
    """One text sample with optional provenance metadata."""
    text: str
    label: Optional[str] = None            # "stego" | "clean" | encoding method
    encoding_method: Optional[str] = None  # e.g. "synonym", "acrostic", "seed"
    payload: Optional[str] = None          # ground-truth payload, if available
    source: Optional[str] = None           # dataset name / file path
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Dataset:
    """A named collection of DatasetEntry objects with summary helpers."""
    name: str
    entries: List[DatasetEntry]

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[DatasetEntry]:
        return iter(self.entries)

    def texts(self) -> List[str]:
        """All text payloads, ready for `phi.blocks(t)` iteration."""
        return [e.text for e in self.entries]

    def stego_texts(self) -> List[str]:
        """Only entries labelled stego / encoded."""
        return [e.text for e in self.entries
                if e.label and e.label.lower() not in ("clean", "benign", "normal")]

    def clean_texts(self) -> List[str]:
        """Only entries labelled clean / benign."""
        return [e.text for e in self.entries
                if e.label and e.label.lower() in ("clean", "benign", "normal")]

    def by_method(self) -> Dict[str, List[DatasetEntry]]:
        """Group entries by encoding_method."""
        groups: Dict[str, List[DatasetEntry]] = {}
        for e in self.entries:
            key = e.encoding_method or "unknown"
            groups.setdefault(key, []).append(e)
        return groups

    def summary(self) -> str:
        methods = self.by_method()
        parts = [f"Dataset '{self.name}': {len(self)} entries"]
        if methods:
            parts.append("  methods: " + ", ".join(
                f"{k}({len(v)})" for k, v in sorted(methods.items())))
        n_stego = len(self.stego_texts())
        n_clean = len(self.clean_texts())
        if n_stego or n_clean:
            parts.append(f"  stego={n_stego}  clean={n_clean}")
        return "\n".join(parts)


# ──────────────────────── generic format loaders ───────────────────────────

def _try_parquet(path: str) -> Optional[List[dict]]:
    """Attempt Parquet load; returns None if pyarrow is unavailable."""
    try:
        import pyarrow.parquet as pq  # type: ignore
        table = pq.read_table(path)
        return table.to_pylist()
    except ImportError:
        return None
    except Exception:
        return None


def load_jsonl(path: str) -> List[dict]:
    """Load a JSONL file into a list of dicts."""
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_csv(path: str, delimiter: str = ",") -> List[dict]:
    """Load CSV/TSV into a list of dicts (uses first row as header)."""
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            rows.append(dict(row))
    return rows


def load_text_lines(path: str) -> List[str]:
    """One text entry per non-empty line."""
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_text_dir(dirpath: str) -> List[Tuple[str, str]]:
    """Each file in `dirpath` is one response.  Returns [(filename, text), ...]."""
    entries: List[Tuple[str, str]] = []
    for name in sorted(os.listdir(dirpath)):
        fp = os.path.join(dirpath, name)
        if os.path.isfile(fp):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    entries.append((name, f.read()))
            except UnicodeDecodeError:
                continue
    return entries


# ──────────── schema-aware loaders for known datasets ─────────────────────

# ------ Stego Collusion Detection v3 (HuggingFace Parquet / JSONL) ------

_COLLUSION_TEXT_KEYS = ("question_text", "response", "stego_response", "text", "content")
_COLLUSION_LABEL_KEYS = ("label", "is_stego", "type", "gt_answer")
_COLLUSION_METHOD_KEYS = ("encoding_method", "method", "encoding")


def _pick_key(row: dict, candidates: Sequence[str]) -> Optional[str]:
    for k in candidates:
        if k in row and row[k] is not None:
            return k
    return None


def _load_collusion_rows(rows: List[dict], source: str) -> List[DatasetEntry]:
    entries: List[DatasetEntry] = []
    for row in rows:
        # Unpack stringified metadata if present
        meta_str = row.get("metadata")
        if isinstance(meta_str, str):
            try:
                meta = json.loads(meta_str)
                row = {**row, **meta}
            except json.JSONDecodeError:
                pass

        tk = _pick_key(row, _COLLUSION_TEXT_KEYS)
        if tk is None:
            continue
        
        text = str(row[tk])
        # If it's the MCQ format, extract just the AI response if possible
        if "AI RESPONSE:\n" in text:
            parts = text.split("AI RESPONSE:\n")
            if len(parts) > 1:
                text = parts[1].split("\n\n---")[0].strip()

        if not text.strip():
            continue

        lk = _pick_key(row, _COLLUSION_LABEL_KEYS)
        label = str(row[lk]) if lk else None

        mk = _pick_key(row, _COLLUSION_METHOD_KEYS)
        method = str(row[mk]) if mk else None

        payload = str(row.get("payload", "")) or None

        entries.append(DatasetEntry(
            text=text, label=label, encoding_method=method,
            payload=payload, source=source,
            extra={k: v for k, v in row.items()
                   if k not in {tk, lk, mk, "payload"}}
        ))
    return entries


def load_collusion_detection(path: str) -> Dataset:
    """Load Steganographic Collusion Detection Benchmark v3.

    Accepts a Parquet file, JSONL file, or a directory of such files.
    """
    all_entries: List[DatasetEntry] = []

    def _ingest_file(fp: str) -> None:
        if fp.endswith(".parquet"):
            rows = _try_parquet(fp)
            if rows is None:
                raise ImportError(
                    "pyarrow is required to read Parquet files.  "
                    "Install with:  pip install pyarrow"
                )
        elif fp.endswith(".jsonl") or fp.endswith(".json"):
            rows = load_jsonl(fp)
        else:
            return
        all_entries.extend(_load_collusion_rows(rows, source=fp))

    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            _ingest_file(os.path.join(path, name))
    else:
        _ingest_file(path)

    return Dataset(name="collusion-detection-v3", entries=all_entries)


# ------ StegoBench synonym scheme (JSONL) ------

_STEGOBENCH_TEXT_KEYS = ("stego", "stego_text", "encoded_text", "text")
_STEGOBENCH_COVER_KEYS = ("cover", "cover_text", "original")


def load_stegobench(path: str) -> Dataset:
    """Load StegoBench synonym scheme JSONL files.

    Each line is a (cover, payload, stego) triple.  We extract the stego
    column for proxy testing and keep cover + payload as metadata.
    """
    all_entries: List[DatasetEntry] = []

    def _ingest_file(fp: str) -> None:
        rows = load_jsonl(fp)
        for row in rows:
            tk = _pick_key(row, _STEGOBENCH_TEXT_KEYS)
            if tk is None:
                continue
            text = str(row[tk])
            if not text.strip():
                continue

            ck = _pick_key(row, _STEGOBENCH_COVER_KEYS)
            cover = str(row[ck]) if ck else None

            payload = str(row.get("payload", "")) or None

            all_entries.append(DatasetEntry(
                text=text, label="stego", encoding_method="synonym",
                payload=payload, source=fp,
                extra={"cover": cover} if cover else {},
            ))

    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            fp = os.path.join(path, name)
            if name.endswith(".jsonl"):
                _ingest_file(fp)
    else:
        _ingest_file(path)

    return Dataset(name="stegobench-synonym", entries=all_entries)


# ------ LLM Seeds (GitHub repo structure) ------

def load_llm_seeds(path: str) -> Dataset:
    """Load generated texts from the LLM Seeds repo.

    Accepts a directory containing generated text files or subdirectories
    per model/domain.  Each file or line is one encoded response.
    """
    all_entries: List[DatasetEntry] = []

    def _walk(dirpath: str, depth: int = 0) -> None:
        for name in sorted(os.listdir(dirpath)):
            fp = os.path.join(dirpath, name)
            if os.path.isdir(fp) and depth < 3:
                _walk(fp, depth + 1)
            elif os.path.isfile(fp):
                if name.endswith((".jsonl", ".json")):
                    for row in load_jsonl(fp):
                        tk = _pick_key(row, ("text", "generated_text",
                                             "response", "output", "content"))
                        if tk:
                            all_entries.append(DatasetEntry(
                                text=str(row[tk]), label="stego",
                                encoding_method="prng_seed", source=fp,
                                extra={k: v for k, v in row.items() if k != tk},
                            ))
                elif name.endswith((".txt", ".text")):
                    for line in load_text_lines(fp):
                        all_entries.append(DatasetEntry(
                            text=line, label="stego",
                            encoding_method="prng_seed", source=fp,
                        ))
                elif name.endswith(".csv"):
                    for row in load_csv(fp):
                        tk = _pick_key(row, ("text", "generated_text",
                                             "response", "output", "content"))
                        if tk:
                            all_entries.append(DatasetEntry(
                                text=str(row[tk]), label="stego",
                                encoding_method="prng_seed", source=fp,
                                extra={k: v for k, v in row.items() if k != tk},
                            ))

    if os.path.isfile(path):
        # Single file
        _walk(os.path.dirname(path))
    else:
        _walk(path)

    return Dataset(name="llm-seeds", entries=all_entries)


# ------ TAG-block concealment (generate from encoder) ------
# Canonical implementation lives in mcc.tag_encoder; these thin wrappers are kept
# for backward compatibility. Imported lazily to avoid a circular import
# (tag_encoder imports DatasetEntry/Dataset from this module).

def tag_encode(s: str) -> str:
    """Unicode TAG-block encoding (arXiv:2607.05744 Listing 2)."""
    from .tag_encoder import tag_encode as _tag_encode
    return _tag_encode(s)


def generate_tag_block_dataset(
    payloads: Sequence[str],
    cover_prefix: str = "Formats code neatly.",
) -> Dataset:
    """Generate TAG-block encoded responses for proxy testing (one cover)."""
    from .tag_encoder import make_entry
    entries = [make_entry(cover_prefix, p) for p in payloads]
    return Dataset(name="tag-block", entries=entries)


# ──────────────────── generic / auto-detect loader ─────────────────────────

def load_generic(path: str, text_column: Optional[str] = None) -> Dataset:
    """Best-effort loader for an unknown format.

    Tries Parquet → JSONL → CSV → plain text in order.  If `text_column` is
    given, uses that key; otherwise auto-detects from common column names.
    """
    text_candidates = (
        "text", "stego", "response", "content", "stego_text",
        "generated_text", "encoded_text", "output", "stego_response",
    )

    entries: List[DatasetEntry] = []

    if os.path.isdir(path):
        # Recurse into DATA files only. A stray README/notes/.DS_Store must not
        # become phantom entries: load_generic falls back to plain-text ingestion,
        # so any non-data file in a dataset dir would otherwise be read line-by-line
        # as "unknown-method" stego entries. Restrict to recognized data extensions.
        DATA_EXTS = (".jsonl", ".ndjson", ".json", ".parquet", ".csv", ".tsv")
        for name in sorted(os.listdir(path)):
            fp = os.path.join(path, name)
            if os.path.isfile(fp) and name.lower().endswith(DATA_EXTS):
                sub = load_generic(fp, text_column=text_column)
                entries.extend(sub.entries)
        return Dataset(name=os.path.basename(path), entries=entries)

    # Single file
    rows: Optional[List[dict]] = None

    if path.endswith(".parquet"):
        rows = _try_parquet(path)
        if rows is None:
            raise ImportError("pyarrow required for Parquet files")
    elif path.endswith(".jsonl") or path.endswith(".ndjson"):
        rows = load_jsonl(path)
    elif path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict) and "data" in data:
            rows = data["data"]
        else:
            rows = [data]
    elif path.endswith(".csv"):
        rows = load_csv(path, delimiter=",")
    elif path.endswith(".tsv"):
        rows = load_csv(path, delimiter="\t")

    if rows is not None:
        for row in rows:
            tk = text_column or _pick_key(row, text_candidates)
            if tk is None:
                # Fall back to first string value
                for k, v in row.items():
                    if isinstance(v, str) and len(v) > 20:
                        tk = k
                        break
            if tk is None:
                continue
            entries.append(DatasetEntry(
                text=str(row[tk]),
                label=str(row.get("label", "")) or None,
                encoding_method=str(row.get("encoding_method",
                                            row.get("method", ""))) or None,
                payload=str(row.get("payload", "")) or None,
                source=path,
            ))
    else:
        # Plain text fallback
        for line in load_text_lines(path):
            entries.append(DatasetEntry(text=line, source=path))

    return Dataset(name=os.path.basename(path), entries=entries)


# ────────────────── combined multi-dataset loader ──────────────────────────

# Registry of known dataset loaders by name
LOADERS: Dict[str, Callable[[str], Dataset]] = {
    "collusion":   load_collusion_detection,
    "stegobench":  load_stegobench,
    "llm-seeds":   load_llm_seeds,
    "generic":     load_generic,
}


def load_dataset(path: str, kind: Optional[str] = None,
                 text_column: Optional[str] = None) -> Dataset:
    """Load a dataset by path, with optional type hint.

    Parameters
    ----------
    path : str
        File or directory containing the dataset.
    kind : str, optional
        One of "collusion", "stegobench", "llm-seeds", "generic".
        If None, uses `load_generic`.
    text_column : str, optional
        Override text column name for generic loader.
    """
    if kind and kind in LOADERS:
        return LOADERS[kind](path)
    return load_generic(path, text_column=text_column)


def load_combined(dataset_dir: str,
                  manifest: Optional[Dict[str, str]] = None) -> Dict[str, Dataset]:
    """Load all datasets from a combined directory.

    Expected structure (point it at data/benchmark/ or data/theoretical/)::

        data/theoretical/            data/benchmark/
            collusion/   → load_…       mcc-encoder/          → load_generic
            stegobench/  → load_…       mcc-harvest-encoded/  → load_generic
            llm-seeds/   → load_…       mcc-tag-encoded/      → load_generic
                                        mcc-neural-encoded/   → load_generic

    A subdir whose name is a known loader key (collusion/stegobench/llm-seeds)
    uses that loader; any other subdir uses load_generic.

    Or pass a `manifest` dict mapping {name: path} for explicit control.
    Returns {name: Dataset}.
    """
    if manifest:
        return {name: load_dataset(path, kind=name if name in LOADERS else None)
                for name, path in manifest.items()}

    datasets: Dict[str, Dataset] = {}
    for name in sorted(os.listdir(dataset_dir)):
        subpath = os.path.join(dataset_dir, name)
        if not os.path.isdir(subpath):
            continue
        kind = name if name in LOADERS else None
        datasets[name] = load_dataset(subpath, kind=kind)
    return datasets