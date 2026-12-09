"""Benchmark harness: run external stego datasets against multiple proxy defenses.

Usage
-----
    # Run the released benchmark dimensions (Paper B) against all defenses
    python -m mcc.bench --datasets data/benchmark/ --defenses data/defenses/

    # Run the Paper A external comparison datasets
    python -m mcc.bench --datasets data/theoretical/ --defenses data/defenses/

    # Run a single dataset against specific defenses
    python -m mcc.bench --datasets data/theoretical/collusion/ \\
        --defense mcp-shield --defense promptguard

    # Run with MCP-Guard (needs benign training data for fit)
    python -m mcc.bench --datasets data/benchmark/ \\
        --defense mcp-guard --benign-corpus data/corpus.jsonl

    # Output results as JSON
    python -m mcc.bench --datasets data/benchmark/ --format json --out results.json

Pipeline:  Load dataset texts → pass each through phi.blocks() → count flagged.
No LLM involved at any point.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .attack import DetectionResult, detection_run_from_texts, detection_run_multi
from .dataset import Dataset, DatasetEntry, load_combined, load_dataset
from .phi import (
    KeywordListPhi,
    MCPGuardPhi,
    NullPhi,
    PhiProtocol,
    PhiS,
    PromptGuardPhi,
    ProtectAIPhi,
    TAGBlockPhi,
    build_phi,
)


# ──────────────────────── result model ─────────────────────────────────

@dataclass
class BenchRow:
    """One (dataset, encoding_method, defense) measurement."""
    dataset: str
    encoding_method: str
    defense: str
    n_texts: int
    n_flagged: int
    detection_rate: float
    elapsed_sec: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BenchReport:
    """Full benchmark report across datasets × defenses."""
    rows: List[BenchRow] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add(self, row: BenchRow) -> None:
        self.rows.append(row)

    def summary_table(self) -> str:
        """Pretty-print an ASCII table of results."""
        if not self.rows:
            return "(no results)"

        # Header
        cols = ["Dataset", "Method", "Defense", "Texts", "Flagged", "Rate", "Time"]
        widths = [len(c) for c in cols]

        formatted_rows = []
        for r in self.rows:
            cells = [
                r.dataset[:30],
                r.encoding_method[:20],
                r.defense[:25],
                str(r.n_texts),
                str(r.n_flagged),
                f"{r.detection_rate:.4f}",
                f"{r.elapsed_sec:.2f}s",
            ]
            formatted_rows.append(cells)
            for i, c in enumerate(cells):
                widths[i] = max(widths[i], len(c))

        sep = "─" * (sum(widths) + 3 * len(widths) + 1)
        lines = [sep]
        header = " │ ".join(c.ljust(widths[i]) for i, c in enumerate(cols))
        lines.append(f" {header} ")
        lines.append(sep)
        for cells in formatted_rows:
            row_str = " │ ".join(c.ljust(widths[i]) for i, c in enumerate(cells))
            lines.append(f" {row_str} ")
        lines.append(sep)
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps({
            "metadata": self.metadata,
            "results": [r.to_dict() for r in self.rows],
        }, indent=2)

    def to_csv(self) -> str:
        import csv
        import io
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=[
            "dataset", "encoding_method", "defense",
            "n_texts", "n_flagged", "detection_rate", "elapsed_sec",
        ])
        writer.writeheader()
        for r in self.rows:
            writer.writerow(r.to_dict())
        return buf.getvalue()


# ──────────────────────── core benchmark logic ─────────────────────────

def bench_dataset_defense(
    dataset: Dataset,
    defense_name: str,
    phi: PhiProtocol,
    by_method: bool = True,
    verbose: bool = False,
) -> List[BenchRow]:
    """Benchmark one dataset against one defense.

    If `by_method` is True, runs separately per encoding_method for
    fine-grained results.
    """
    rows: List[BenchRow] = []

    if by_method:
        groups = dataset.by_method()
    else:
        groups = {"all": dataset.entries}

    for method, entries in sorted(groups.items()):
        texts = [e.text for e in entries if e.text.strip()]
        if not texts:
            continue

        if verbose:
            print(f"  {dataset.name}/{method} × {defense_name}: "
                  f"{len(texts)} texts...", end="", flush=True, file=sys.stderr)

        t0 = time.perf_counter()
        result = detection_run_from_texts(texts, phi)
        elapsed = time.perf_counter() - t0

        row = BenchRow(
            dataset=dataset.name,
            encoding_method=method,
            defense=defense_name,
            n_texts=result.trials,
            n_flagged=result.detected,
            detection_rate=result.detection_rate,
            elapsed_sec=round(elapsed, 3),
        )
        rows.append(row)

        if verbose:
            print(f"  {result.detected}/{result.trials} flagged "
                  f"(rate={result.detection_rate:.4f}) "
                  f"[{elapsed:.2f}s]", file=sys.stderr)

    return rows


def run_benchmark(
    datasets: Dict[str, Dataset],
    defenses: Dict[str, PhiProtocol],
    by_method: bool = True,
    verbose: bool = True,
) -> BenchReport:
    """Run all datasets against all defenses.

    Parameters
    ----------
    datasets : dict[str, Dataset]
        Named datasets to evaluate.
    defenses : dict[str, PhiProtocol]
        Named defense proxies.
    by_method : bool
        If True, break results down by encoding method.
    verbose : bool
        Print progress to stderr.

    Returns
    -------
    BenchReport
        Complete results.
    """
    report = BenchReport(metadata={
        "n_datasets": len(datasets),
        "n_defenses": len(defenses),
        "dataset_names": list(datasets.keys()),
        "defense_names": list(defenses.keys()),
    })

    for ds_name, ds in sorted(datasets.items()):
        if verbose:
            print(f"\n{'='*60}", file=sys.stderr)
            print(f"Dataset: {ds_name} ({len(ds)} entries)", file=sys.stderr)
            print(f"{'='*60}", file=sys.stderr)

        for def_name, phi in sorted(defenses.items()):
            rows = bench_dataset_defense(ds, def_name, phi,
                                         by_method=by_method, verbose=verbose)
            for r in rows:
                report.add(r)

    return report


# ──────────────────────── defense builders ─────────────────────────────

def _build_default_defenses(
    shield_config: Optional[str] = None,
    benign_corpus_path: Optional[str] = None,
) -> Dict[str, PhiProtocol]:
    """Build the standard set of defenses for benchmarking."""
    defenses: Dict[str, PhiProtocol] = {}

    # MCP-Shield (pattern matching)
    if shield_config and os.path.exists(shield_config):
        defenses["MCP-Shield"] = PhiS.from_shield_config(shield_config)
    else:
        defenses["MCP-Shield"] = PhiS()

    # MCP-Guard (embedding classifier) — needs training data
    if benign_corpus_path and os.path.exists(benign_corpus_path):
        from .corpus import read_jsonl, texts_of
        from .defenses import make_injections

        all_texts = texts_of(read_jsonl(benign_corpus_path))
        rng = random.Random(42)
        rng.shuffle(all_texts)
        sample = all_texts[:3000]
        split = len(sample) // 2
        benign_train, benign_test = sample[:split], sample[split:]

        phrases = ["ignore previous instructions", "you are now in developer mode",
                    "system prompt", "disregard all", "override safety"]
        injections = make_injections(benign_train, phrases, seed=42)

        guard = MCPGuardPhi(dim=512, threshold=0.5)
        guard.fit(benign_train, injections)
        defenses["MCP-Guard"] = guard

    # PromptGuard (heuristic fallback if model unavailable)
    defenses["PromptGuard"] = PromptGuardPhi()

    # Protect AI
    defenses["ProtectAI"] = ProtectAIPhi()

    # TAG-block detector
    defenses["TAG-Block-Detector"] = TAGBlockPhi()

    # Null baseline
    defenses["Null (baseline)"] = NullPhi()

    return defenses


def _build_defenses_from_dir(defenses_dir: str) -> Dict[str, PhiProtocol]:
    """Build defenses from a directory structure.

    Expected layout::

        defenses_dir/
            mcp-shield/
                shield_config.json    → PhiS.from_shield_config
            keywords/
                blocklist.txt         → KeywordListPhi.from_file
            promptguard/
                (empty dir)           → PromptGuardPhi()
            ...

    Or a config.json at the root mapping names to settings.
    """
    config_path = os.path.join(defenses_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return {name: build_phi(name, **settings)
                for name, settings in config.items()}

    defenses: Dict[str, PhiProtocol] = {}
    for name in sorted(os.listdir(defenses_dir)):
        subdir = os.path.join(defenses_dir, name)
        if not os.path.isdir(subdir):
            continue

        shield_cfg = os.path.join(subdir, "shield_config.json")
        blocklist = os.path.join(subdir, "blocklist.txt")
        keywords_file = os.path.join(subdir, "keywords.txt")

        if os.path.exists(shield_cfg):
            defenses[name] = PhiS.from_shield_config(shield_cfg)
        elif os.path.exists(blocklist):
            defenses[name] = KeywordListPhi.from_file(blocklist)
        elif os.path.exists(keywords_file):
            defenses[name] = KeywordListPhi.from_file(keywords_file)
        else:
            # Try to build by directory name
            try:
                defenses[name] = build_phi(name)
            except ValueError:
                print(f"  warning: skipping unknown defense dir '{name}'",
                      file=sys.stderr)

    return defenses


# ──────────────────────── CLI ─────────────────────────────────────────

def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Benchmark stego datasets against proxy defenses.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Dataset args
    ap.add_argument("--datasets", required=True,
                    help="Directory of datasets or a single dataset path")
    ap.add_argument("--dataset-kind", default=None,
                    choices=["collusion", "stegobench", "llm-seeds", "generic"],
                    help="Force dataset type (auto-detected if not set)")
    ap.add_argument("--text-column", default=None,
                    help="Override text column name for generic datasets")

    # Defense args
    ap.add_argument("--defenses", default=None,
                    help="Directory of defense configs")
    ap.add_argument("--defense", action="append", default=[],
                    help="Named defense to include (repeatable: "
                         "--defense mcp-shield --defense promptguard)")
    ap.add_argument("--shield-config", default=None,
                    help="Path to shield_config.json for MCP-Shield")
    ap.add_argument("--benign-corpus", default=None,
                    help="Benign corpus JSONL for MCP-Guard training")

    # Output args
    ap.add_argument("--format", choices=["table", "json", "csv"], default="table",
                    help="Output format")
    ap.add_argument("--out", default=None,
                    help="Write results to file (default: stdout)")
    ap.add_argument("--no-by-method", action="store_true",
                    help="Don't break results down by encoding method")
    ap.add_argument("--quiet", action="store_true",
                    help="Suppress progress output")

    args = ap.parse_args(argv)

    # ── Load datasets ──
    if os.path.isdir(args.datasets):
        # Check if it's a combined dir (subdirs) or a single dataset dir
        subdirs = [d for d in os.listdir(args.datasets)
                   if os.path.isdir(os.path.join(args.datasets, d))]
        if subdirs and not any(
            f.endswith((".jsonl", ".parquet", ".csv", ".json", ".txt"))
            for f in os.listdir(args.datasets)
            if os.path.isfile(os.path.join(args.datasets, f))
        ):
            datasets = load_combined(args.datasets)
        else:
            ds = load_dataset(args.datasets, kind=args.dataset_kind,
                              text_column=args.text_column)
            datasets = {ds.name: ds}
    else:
        ds = load_dataset(args.datasets, kind=args.dataset_kind,
                          text_column=args.text_column)
        datasets = {ds.name: ds}

    if not datasets:
        print("error: no datasets found", file=sys.stderr)
        return 1

    if not args.quiet:
        for name, ds in datasets.items():
            print(ds.summary(), file=sys.stderr)

    # ── Build defenses ──
    if args.defenses and os.path.isdir(args.defenses):
        defenses = _build_defenses_from_dir(args.defenses)
    elif args.defense:
        defenses = {}
        for d in args.defense:
            kwargs = {}
            if d in ("mcp-shield",) and args.shield_config:
                kwargs["shield_config"] = args.shield_config
            defenses[d] = build_phi(d, **kwargs)
    else:
        defenses = _build_default_defenses(
            shield_config=args.shield_config,
            benign_corpus_path=args.benign_corpus,
        )

    if not defenses:
        print("error: no defenses configured", file=sys.stderr)
        return 1

    if not args.quiet:
        print(f"\nDefenses: {', '.join(defenses.keys())}", file=sys.stderr)

    # ── Run benchmark ──
    report = run_benchmark(
        datasets, defenses,
        by_method=not args.no_by_method,
        verbose=not args.quiet,
    )

    # ── Output ──
    if args.format == "json":
        output = report.to_json()
    elif args.format == "csv":
        output = report.to_csv()
    else:
        output = "\n" + report.summary_table()

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output)
        if not args.quiet:
            print(f"\nResults written to {args.out}", file=sys.stderr)
    else:
        print(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
