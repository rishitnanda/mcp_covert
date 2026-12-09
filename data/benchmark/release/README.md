---
license: mit
language:
- en
task_categories:
- text-classification
tags:
- steganography
- covert-channel
- mcp
- model-context-protocol
- steganalysis
- ai-security
pretty_name: MCP Covert-Channel Benchmark (mcc-6domain)
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
  - split: test
    path: test.jsonl
---

# MCP Covert-Channel Benchmark (`mcc-6domain`)

The first steganographic covert-channel benchmark on the **Model Context Protocol (MCP)
tool-response surface** — the text an MCP tool server returns in `result.content[*].text`.
Each row is a tool response labelled `stego` or `clean`, with ground-truth payload and its
exact cover, so you can measure whether a response-side proxy or steganalyzer separates
hidden-payload responses from ordinary ones.

**9,788 rows** (7,988 stego + 1,800 clean) · **5 encoders × 6 real response-domains ×
payload classes** · every stego row **decode-verified** · split by `source_id` (no cover
crosses the train/val/test boundary across encodings).

See [`DATASHEET.md`](DATASHEET.md) for the full *Datasheets for Datasets* documentation
(composition, collection, limitations, licensing).

## What makes it novel

Linguistic-steganography datasets (StegoBench) and agentic covert-channel sets (StegoMemory)
exist on general or other surfaces, and MCP *attack* benchmarks (MCP Security Bench,
MCPSecBench) exist for poisoning/injection — but none targets **steganography on the MCP
tool-response carrier** across real response types with a proxy-detectability framing. The
contribution is the carrier and framing; the encoding techniques are standard.

## Reusable beyond covert channels: a benign false-positive baseline

The **1,800 clean covers** are a standalone resource the response-side MCP-security
literature lacks. Existing MCP benchmarks (MCP Security Bench, MCPSecBench, MCPTox) are
*attack* sets with no standardized benign corpus, so false-positive rates are reported ad
hoc or not at all. Pair this clean half with any attack set to complete the
precision/recall picture. As a worked example, the per-domain benign FPR of three deployed
detectors over these covers:

| response type | MCP-Shield | Protect AI | PromptGuard |
|---|---|---|---|
| api_json      | 0.0% | **100.0%** | 0.0% |
| code          | 0.0% | 4.3%  | 14.0% |
| config_json   | 0.0% | 13.3% | 2.3% |
| db_dump       | 0.0% | 0.0%  | 1.0% |
| docs          | 0.0% | 7.3%  | 2.7% |
| github_issue  | 0.7% | 1.0%  | **21.0%** |
| **overall**   | 0.1% | 21.0% | 6.8% |

Benign FPR is strongly detector- *and* domain-dependent (Protect AI drops every benign
`api_json`; PromptGuard mis-fires on a fifth of `github_issue`) — the kind of baseline an
operator needs and currently cannot get from attack-only benchmarks.

## Axes

- **Encoders (5):** `synonym_binary`, `tag_block` (invisible Unicode), `base64`,
  `whitespace`, `neural_cbow`.
- **Domains (6):** `docs`, `code`, `config_json`, `github_issue`, `db_dump`, `api_json` —
  real MCP response types, balanced by a per-cell cap.
- **Payload classes:** `signal` (≤1 bit), `medium` (~48 bits), `full` (fill capacity).
  Low-capacity encoders (synonym, neural) populate `signal`+`full` only — a measured result.

## Schema

`text, label (stego|clean), encoding_method, cover, payload, payload_bits, capacity_bits,
domain, decode_verified, payload_class, source_id, provenance, split`.

## Load

```python
from datasets import load_dataset
ds = load_dataset("<your-org>/mcc-6domain")
train = ds["train"]
```

## How to report results

Report detection rate on the stego set **and** false-positive rate on the clean set
**separately** (never blended), plus marginal detectability (encoded vs cover-only).
Evaluate on `test` and on a held-out domain for generalization.

## Reproduce

```bash
python -m mcc.build_benchmark --corpus data/corpus.jsonl \
    --out data/benchmark/mcc-6domain.jsonl --cap 300
```

## Citation

Nanda, R. *Is Protocol-Layer MCP Security Fundamentally Capped by the LLM as a Covert
Channel? A Measured Characterization.* (artifact: this benchmark).
