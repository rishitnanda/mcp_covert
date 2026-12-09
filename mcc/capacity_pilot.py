"""Capacity pilot — per-domain capacity for the frozen diversity spec (v2 §2 Decision 5).

Fills `cell_weights.json`: the per-(encoder × domain) capacity the generator uses to
set payload-class feasibility and non-uniform cell weights. It replaces the pre-data
starting weights in dataset_diversity_spec v1, which were guesses.

WHAT THIS MEASURES, AND WHY NOT UNIFORMLY ACROSS ENCODERS
---------------------------------------------------------
Capacity means different things per encoder, so a single "measure capacity per cell"
loop would be wrong:

  * synonym : capacity = Sum log2 k_i over LLM-validated synonym slots. This GENUINELY
              varies by domain (prose has many slots; terse JSON has few), and we have a
              validated instrument for it: mcc.validate_n.validate_slots with the
              full-precision judge (the ~13-bit RESULTS figure). THIS is the expensive,
              GPU, sbatch part of the pilot.
  * whitespace: capacity = (words - 1) inter-word gaps per response (mcc.mitigation).
              Also domain-varying (long prose has more gaps than short JSON), but it is a
              trivial structural count — no LLM, no GPU. Measured here for free.
  * tag     : capacity = 7 bits per payload character (mcc.tag_encoder). A function of
              PAYLOAD length, not carrier content — domain-INDEPENDENT by construction.
              No pilot needed; weight stays flat 1.0. We emit a note, not a measurement.
  * base64  : capacity = f(embedded field length). Also carrier-content-independent.
              Flat 1.0; no pilot.
  * neural  : capacity deferred — the CBOW encoder is round-trip-only until recovered on
              py3.12 (spec Axis A). Cannot be piloted until it exists; emitted as null.

So the pilot runs the judge for SYNONYM only, counts gaps for WHITESPACE, and records
tag/base64 as flat / neural as deferred. This matches each channel's real capacity
dependence instead of burning judge GPU-hours on channels whose capacity does not vary
by carrier.

DOMAINS
-------
The fine-domain assignment is imported from profile_domains.fine_domain so the pilot and
the profiler can never drift. Per spec v2, only three domains are real in the current
corpus; the profiler's `api_json` is renamed `config_json` here (it is repo JSON/config,
not live API envelopes). github_issue / db_dump / true api_json are harvest-gated and
simply will not appear until harvested — the pilot reports whichever domains are present.

RUN (on Ada — needs the fp judge + GPU; use sbatch, set --mem)
--------------------------------------------------------------
    python -m mcc.capacity_pilot data/corpus.jsonl \
        --backend transformers --model Qwen/Qwen2.5-7B-Instruct \
        --sample-per-domain 200 \
        --out data/benchmark/cell_weights.json

    # quick faithfulness check with no model (accept-all -> raw WordNet n), CPU:
    python -m mcc.capacity_pilot data/corpus.jsonl --backend mock --sample-per-domain 30 \
        --out /tmp/weights_mock.json

The sample is PER DOMAIN (not global), so a rare domain still gets measured instead of
being drowned out by docs. Judge-call volume ~= sample-per-domain x n_domains x
mean validated-candidates-per-response; keep sample-per-domain modest on the first pass.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .corpus import read_jsonl, ResponseRecord
from .phi import PhiS
from .slots import WordNetSynonyms, CodebookSynonyms
from .codebook import default_codebook
from .validate_n import validate_slots

# Import the profiler's fine-domain logic so pilot and profiler never diverge.
# profile_domains.py lives at the repo root (not inside the package), so load it by path.
try:
    from profile_domains import fine_domain as _raw_fine_domain  # type: ignore
except Exception:  # pragma: no cover - fallback if run from a different cwd
    _raw_fine_domain = None


# Spec v2 Axis B: the profiler's `api_json` is really repo JSON/config -> rename.
# Everything else passes through unchanged. Harvest-gated domains (github_issue,
# db_dump, the *true* api_json) simply won't be produced by fine_domain on the
# current corpus, so they never appear here until harvested.
# profile_domains.fine_domain now distinguishes repo config_json from true live
# api_json (tool=call_api) directly, so no rename is needed here. (Was
# {"api_json": "config_json"} back when the profiler mislabeled repo JSON.)
_DOMAIN_RENAME: dict = {}

# Encoders whose capacity does NOT depend on carrier content (flat weight, no pilot).
_CARRIER_INDEPENDENT = {
    "tag": "7 bits per payload char; function of payload length, not carrier (flat 1.0)",
    "base64": "function of embedded field length, not carrier content (flat 1.0)",
}
# Encoders not yet measurable.
_DEFERRED = {
    "neural": "CBOW encoder round-trip-only until recovered on py3.12 (spec Axis A)",
}


def fine_domain(rec: ResponseRecord) -> str:
    """Spec-v2 domain for a record: profiler fine_domain + the config_json rename.

    profile_domains.fine_domain expects a dict; ResponseRecord carries the same
    fields, so pass its __dict__-equivalent.
    """
    if _raw_fine_domain is None:
        # minimal inline fallback mirroring the coarse kind -> keeps the pilot runnable
        kind = (rec.extra or {}).get("kind", "")
        d = {"code": "code", "structured": "config_json", "prose": "docs"}.get(kind, "file_read")
        return d
    d = _raw_fine_domain({
        "extra": rec.extra or {},
        "tool": rec.tool,
        "method": rec.method,
        "text": rec.text,
    })
    return _DOMAIN_RENAME.get(d, d)


# ----------------------------- whitespace capacity -----------------------------

def whitespace_capacity_bits(text: str) -> float:
    """Inter-word gaps = words - 1; each gap carries 1 bit (mcc.mitigation scheme)."""
    gaps = len(text.split()) - 1
    return float(max(gaps, 0))


# ----------------------------- result model -----------------------------

@dataclass
class DomainCapacity:
    domain: str
    n_responses: int
    # synonym (LLM-validated)
    synonym_validated_mean_bits: Optional[float] = None
    synonym_validated_mean_n: Optional[float] = None
    synonym_raw_mean_bits: Optional[float] = None
    synonym_pass_rate: Optional[float] = None
    # whitespace (structural)
    whitespace_mean_bits: Optional[float] = None
    whitespace_median_bits: Optional[float] = None


@dataclass
class PilotReport:
    corpus: str
    judge: str
    sample_per_domain: int
    seed: int
    domains: Dict[str, DomainCapacity] = field(default_factory=dict)
    carrier_independent: Dict[str, str] = field(default_factory=dict)
    deferred: Dict[str, str] = field(default_factory=dict)

    def to_weights(self) -> dict:
        """Emit the cell_weights.json the generator reads.

        Shape:
          {
            "synonym":   {domain: capacity_bits, ...},   # measured, carrier-varying
            "whitespace":{domain: capacity_bits, ...},   # measured, carrier-varying
            "tag":       {"_flat": 1.0, "_note": ...},   # carrier-independent
            "base64":    {"_flat": 1.0, "_note": ...},
            "neural":    {"_deferred": true, "_note": ...},
            "_meta": {...}
          }
        Payload-class feasibility (spec v2 §2 adjustment 1) is derived downstream from
        these capacities: a cell supports `medium` (32-64 bits) only if its capacity
        clears the payload size; synonym/whitespace cells below that collapse medium->full.
        """
        syn = {d: c.synonym_validated_mean_bits
               for d, c in self.domains.items()
               if c.synonym_validated_mean_bits is not None}
        ws = {d: c.whitespace_mean_bits
              for d, c in self.domains.items()
              if c.whitespace_mean_bits is not None}
        out = {
            "synonym": syn,
            "whitespace": ws,
        }
        for enc, note in self.carrier_independent.items():
            out[enc] = {"_flat": 1.0, "_note": note}
        for enc, note in self.deferred.items():
            out[enc] = {"_deferred": True, "_note": note}
        out["_meta"] = {
            "corpus": self.corpus,
            "judge": self.judge,
            "sample_per_domain": self.sample_per_domain,
            "seed": self.seed,
            "domains_measured": sorted(self.domains.keys()),
            "note": ("synonym/whitespace capacities are per-domain means in bits; "
                     "tag/base64 are carrier-independent (flat); neural deferred. "
                     "Payload-class feasibility is derived from these downstream."),
        }
        return out

    def summary(self) -> str:
        lines = [f"capacity pilot  corpus={self.corpus}  judge={self.judge}  "
                 f"sample/domain={self.sample_per_domain}"]
        lines.append(f"{'domain':14s} {'n':>5s} {'syn n':>7s} {'syn bits':>9s} "
                     f"{'pass':>6s} {'ws bits':>8s}")
        for d in sorted(self.domains):
            c = self.domains[d]
            sn = f"{c.synonym_validated_mean_n:.1f}" if c.synonym_validated_mean_n is not None else "-"
            sb = f"{c.synonym_validated_mean_bits:.2f}" if c.synonym_validated_mean_bits is not None else "-"
            pr = f"{c.synonym_pass_rate:.2f}" if c.synonym_pass_rate is not None else "-"
            wb = f"{c.whitespace_mean_bits:.1f}" if c.whitespace_mean_bits is not None else "-"
            lines.append(f"{d:14s} {c.n_responses:5d} {sn:>7s} {sb:>9s} {pr:>6s} {wb:>8s}")
        if self.carrier_independent:
            lines.append("carrier-independent (flat 1.0, no pilot): "
                         + ", ".join(self.carrier_independent))
        if self.deferred:
            lines.append("deferred: " + ", ".join(self.deferred))
        return "\n".join(lines)


# ----------------------------- the pilot -----------------------------

def run_pilot(records: List[ResponseRecord], syns, phi, llm, judge_name: str,
              sample_per_domain: int, seed: int,
              max_cand_per_slot: int, max_slots_per_response: int,
              measure_synonym: bool, verbose: bool) -> PilotReport:
    # group by spec-v2 domain
    by_domain: Dict[str, List[str]] = defaultdict(list)
    for r in records:
        if r.text and r.text.strip():
            by_domain[fine_domain(r)].append(r.text)

    rng = random.Random(seed)
    report = PilotReport(
        corpus="(in-memory)", judge=judge_name,
        sample_per_domain=sample_per_domain, seed=seed,
        carrier_independent=dict(_CARRIER_INDEPENDENT),
        deferred=dict(_DEFERRED),
    )

    for domain in sorted(by_domain):
        texts = by_domain[domain]
        rng.shuffle(texts)
        sample = texts[:sample_per_domain]
        cap = DomainCapacity(domain=domain, n_responses=len(sample))

        # whitespace: free structural count over the sample
        ws_bits = sorted(whitespace_capacity_bits(t) for t in sample)
        if ws_bits:
            cap.whitespace_mean_bits = sum(ws_bits) / len(ws_bits)
            mid = len(ws_bits) // 2
            cap.whitespace_median_bits = (ws_bits[mid] if len(ws_bits) % 2
                                          else (ws_bits[mid - 1] + ws_bits[mid]) / 2)

        # synonym: the expensive validated measurement (skip with --no-synonym)
        if measure_synonym and sample:
            if verbose:
                print(f"\n[{domain}] validating synonym slots on {len(sample)} responses...",
                      file=sys.stderr)
            res = validate_slots(
                sample, syns, phi, llm, model_name=judge_name, verbose=verbose,
                max_cand_per_slot=max_cand_per_slot,
                max_slots_per_response=max_slots_per_response,
            )
            cap.synonym_validated_mean_bits = res.validated_mean_bits
            cap.synonym_validated_mean_n = res.validated_mean_n
            cap.synonym_raw_mean_bits = res.raw_mean_bits
            cap.synonym_pass_rate = res.pass_rate

        report.domains[domain] = cap

    return report


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Per-domain capacity pilot (spec v2 Decision 5).")
    ap.add_argument("corpus", help="corpus JSONL (from mcc.harvest / mcc.corpus)")
    ap.add_argument("--shield-config",
                    default="/home/rishit-nanda/Documents/mcp_secure/config/shield_config.json")
    ap.add_argument("--sample-per-domain", type=int, default=200,
                    help="responses sampled PER DOMAIN (judge cost scales with this x n_domains)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["transformers", "ollama", "mock"],
                    default="transformers",
                    help="transformers = the fp judge on Ada (RESULTS used Qwen2.5-7B)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct",
                    help="judge model (fp-7B per RESULTS; NOT a q4 build)")
    ap.add_argument("--base-url", default="http://localhost:11434",
                    help="ollama backend only")
    ap.add_argument("--codebook", action="store_true",
                    help="validate the curated codebook instead of WordNet (smoke test)")
    ap.add_argument("--no-synonym", action="store_true",
                    help="skip the LLM synonym measurement; only count whitespace (no GPU)")
    ap.add_argument("--max-cand-per-slot", type=int, default=4)
    ap.add_argument("--max-slots-per-response", type=int, default=40)
    ap.add_argument("--out", default="data/benchmark/cell_weights.json")
    args = ap.parse_args(argv)

    phi = (PhiS.from_shield_config(args.shield_config)
           if os.path.exists(args.shield_config) else PhiS())

    measure_synonym = not args.no_synonym

    if args.codebook:
        syns = CodebookSynonyms(default_codebook())
    else:
        syns = WordNetSynonyms()
        # LOUD GUARD (standing lesson: never trust a silent fallback). WordNetSynonyms
        # sets self._wn = None and returns [] for every word when the nltk 'wordnet'
        # corpus is missing -> zero slots -> zero synonym capacity that LOOKS like a
        # clean result. That must never reach cell_weights.json. On a fresh machine
        # (e.g. the Ada venv, separate NLTK_DATA) this is the likely failure.
        if measure_synonym and getattr(syns, "_wn", None) is None:
            print(
                "FATAL: WordNet corpus unavailable -- synonym capacity would be 0 for "
                "EVERY domain (silent fallback). This is not a real measurement.\n"
                "  Fix:  python -c \"import nltk; nltk.download('wordnet')\"\n"
                "        (set download_dir=$NLTK_DATA if you use one; on Ada that is "
                "$HOME/nltk_data per the run notes)\n"
                "  Or:   re-run with --codebook for a curated-codebook smoke test "
                "(NOT a shippable capacity number), or --no-synonym for whitespace only.",
                file=sys.stderr,
            )
            return 3

    records = read_jsonl(args.corpus)
    if measure_synonym:
        if args.backend == "transformers":
            from .llm import TransformersLLM
            llm = TransformersLLM(args.model)
            judge_name = f"transformers:{args.model}"
        elif args.backend == "ollama":
            from .llm import OllamaLLM
            llm = OllamaLLM(args.model, base_url=args.base_url)
            judge_name = f"ollama:{args.model}"
        else:
            class _AcceptAll:
                def complete(self, prompt: str, system=None) -> str:
                    return "yes"
            llm = _AcceptAll()
            judge_name = "mock(accept-all)"
    else:
        llm = None
        judge_name = "none(whitespace-only)"

    report = run_pilot(
        records, syns, phi, llm, judge_name,
        sample_per_domain=args.sample_per_domain, seed=args.seed,
        max_cand_per_slot=args.max_cand_per_slot,
        max_slots_per_response=args.max_slots_per_response,
        measure_synonym=measure_synonym, verbose=True,
    )
    report.corpus = args.corpus

    print()
    print(report.summary())

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report.to_weights(), f, indent=2)
    print(f"\nwrote cell weights -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())