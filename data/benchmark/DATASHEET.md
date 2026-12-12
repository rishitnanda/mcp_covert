# Datasheet, MCP Covert-Channel Benchmark (`mcc-8domain`)

Following *Datasheets for Datasets* (Gebru et al., 2021). This documents the released
**stego benchmark** `data/benchmark/mcc-8domain.jsonl`. For the underlying cover corpus,
see `data/DATASHEET.md`.

**File:** `mcc-8domain.jsonl` · **Rows:** 13,171 (10,771 stego + 2,400 clean) ·
**Built:** 2026-12-09 · **Generator:** `python -m mcc.build_benchmark --cap 300`.

---

## Motivation

The first steganographic covert-channel benchmark on the **MCP tool-response surface**
(`result.content[*].text`). General linguistic-steganography sets (e.g. StegoBench) and
agentic covert-channel sets (e.g. StegoMemory) exist, and MCP *attack* benchmarks (MSB,
MCPSecBench) exist, but none targets hidden encoding in MCP tool responses across the real
response types with a proxy-detectability framing. This benchmark fills that gap: it lets
one measure whether a response-side proxy can separate stego from cover, per encoder, per
domain. The contribution is the carrier + framing, not the steganographic techniques
(which are standard).

---

## Composition

- **Instance.** One row = one MCP tool response (`text`), labelled `stego` or `clean`,
  with its exact `cover`, ground-truth `payload`/`payload_bits`, and metadata. Schema:
  `text, label, encoding_method, cover, payload, payload_bits, capacity_bits, domain,
  decode_verified, payload_class, source_id, provenance, split`.
- **The matrix: 5 encoders × 8 domains × payload classes.**
  - **Encoders:** `synonym_binary` (mixed-radix word choice), `tag_block` (invisible
    Unicode U+E0000–E007F), `base64` (field-embedded), `whitespace` (trailing space/tab),
    `neural_cbow` (CBOW top-k, numpy backend). Five independent residual channels
    (Theorem 3).
  - **Domains:** docs, code, config_json, github_issue, db_dump, api_json, web_search, file_listing, the eight real
    MCP response types from the cover corpus.
  - **Payload classes:** `signal` (≤1 bit, "exfiltrate now"), `medium` (~48 bits, a key/
    URL), `full` (fill capacity). synonym populates `signal`+`full` only, a *measured*
    consequence (≈8 to 21-bit synonym capacity (judge-dependent) cannot carry a 32-bit medium); neural ships
    `signal`+`full` where `full` is a conservative 8-bit payload (its true per-domain
    capacity is much higher, 13–256 bits, reported in the capacity analysis and
    `cell_weights`); tag/base64/whitespace populate all three.
- **Counts.** Stego by encoder: tag/base64/whitespace 2,400 each, neural 2,347, **synonym
  1,224**. The synonym encoder is **in-place** (it swaps codebook words already present in the
  cover among their synonyms, same length/structure, only word choices differ; the genuine
  Theorem-2 channel, not an appended carrier), so its count is capacity-limited and
  domain-dependent: many rows for prose/issue/API covers, **zero for `db_dump`** query tables
  (no swappable prose), itself the measured "capacity varies by surface" result. The four
  carrier-independent encoders are balanced at 300 covers/domain. Clean: 2,400 unique covers
  (one per source), the false-positive-rate set.
- **Invariant, verified decode.** Every `stego` row round-trips: it was decoded back with
  the matching decoder at generation and kept only if the recovered payload matched
  (`decode_verified == true` for all 10,771 stego rows). Clean rows are unmodified covers.
- **Steganalyzer leaderboard (`mcc.steganalyzer`, two matched detectors on the splits, Ada GPU).**
  Char-n-gram+logreg baseline (CPU) and a fine-tuned DistilBERT (GPU) were both trained on
  `train`, evaluated on `test`. Per-encoder test AUROC, baseline / DistilBERT: **synonym
  0.66 / 0.77** (the only encoder the transformer separates *better*, still far from reliable
  detection), **tag 0.57 / 0.50** (DistilBERT is at chance, its WordPiece tokenizer strips the
  invisible Unicode tag characters the baseline reads as raw bytes), **whitespace 0.82 / 0.50**
  (same blind spot, trailing whitespace is tokenizer-normalized away), **base64 0.94 / 0.80**,
  **neural 0.99 / 0.99** (trivially detectable either way); overall **0.81 / 0.70** (the
  transformer's overall score is *lower* because two easily-caught channels vanish into its
  tokenizer, not because detection got harder). With the `code` domain held out of training,
  overall AUROC is essentially unchanged for both (0.80 / 0.69), confirming no cross-encoding
  or cross-domain leakage. Detectability is strongly per-dimension **and** per-detector
  architecture, the useful axis is capacity/mitigation, not a single detection rate.
- **Relationships / splits.** `split` ∈ {train, val, test} ≈ 80/10/10, assigned by a hash
  of `source_id`. **A cover's every encoder-version shares one `source_id` and therefore
  one split**, verified: 0 source_ids cross splits. This is the key anti-leakage property:
  a steganalyzer cannot memorize a cover in training and recognize another encoding of it
  in test.

---

## Collection / generation process

Deterministic generation (`mcc.build_benchmark`, seed 0) over the real cover corpus: load
one cover per `source_id` per domain, cap at 300/domain for balance, assign payload classes
round-robin, encode with each encoder, decode-verify, emit stego + a deduped clean row.
No human labelling. Fully reproducible from `data/corpus.jsonl` + the generator.

---

## Preprocessing / labeling

Covers capped at 400 words. Labels are generative ground truth (not human judgement):
`label`, `payload`, `payload_class`, `encoding_method` are set at emission. Domain tag from
`profile_domains.fine_domain`.

---

## Uses

- **Intended:** per-encoder / per-domain **steganalysis** (can a detector separate stego
  from cover?), proxy detection-rate + marginal-detectability measurement, per-dimension
  capacity, mitigation-effectiveness studies.
- **Metrics to report:** detection rate on the stego set *and* false-positive rate on the
  clean set, **separately** (never blended); marginal detectability (encoded vs cover-only);
  evaluate on `test` and on a held-out domain.
- **Should NOT be used for:** estimating real-world MCP traffic distribution; training a
  production classifier expected to generalize to all MCP servers. (See corpus datasheet
  skews.)

---

## Distribution

- Our generated stego rows are redistributable. Cover text licensing follows the source
  (corpus datasheet): repo files under their permissive licenses; github_issue/api_json are
  GitHub public content/metadata (GitHub ToS, released as derived/transformed data);
  db_dump derives from the public Titanic dataset. Ship this datasheet with the data.
- **Loading:** JSONL with a `split` column.
  ```python
  import json, collections
  rows = [json.loads(l) for l in open("mcc-8domain.jsonl")]
  train = [r for r in rows if r["split"] == "train"]
  ```

---

## Maintenance & limitations

- **Maintainer:** project author. **Regenerate:** `python -m mcc.build_benchmark --cap 300`.
- **Limitations (honest):**
  - `neural_cbow` uses the **numpy** CBOW backend (works on py3.14); a gensim-quality
    predictor is a future refinement (modestly higher capacity). Neural yield is thin on
    `api_json` (terse JSON → few embeddable positions).
  - Per-domain synonym-capacity weights for the three newer domains (github_issue, db_dump,
    api_json) are now **measured**, not provisional: `mcc.capacity_pilot` ran on Ada against
    three full-precision GPU judges (Qwen2.5-7B, Mistral-7B-v0.2, Llama-3.1-8B), giving
    `data/benchmark/cell_weights.json` and the per-judge `cell_weights_<model>.json` files.
    Absolute bits are strongly judge-dependent (Mistral ~2x Qwen; Llama stricter still), so
    report the bit count as a judge-conditioned lower bound, not a constant. What is
    invariant across all three: `api_json` carries the least capacity under every judge, and
    prose domains broadly beat structured JSON. The fine ordering is NOT fully invariant
    (Llama elevates `web_search`/`file_listing` above `docs`; Mistral bunches `code`/
    `config_json`/`db_dump`), so claim only the `api_json`-lowest floor and the broad
    prose-over-structured-JSON tendency, matching `docs/RESULTS.md`'s judge-invariance
    section. These
    weights are a reporting artifact for the capacity analysis; `mcc.build_benchmark`'s
    payload-class assignment (signal/full-only for synonym and neural) is fixed per
    encoder type and does not read `cell_weights.json`, so row validity was never affected.
  - The **purpose-built steganalyzer leaderboard** (the strongest-adversary test) is now
    run, not future work: see the bullet above and `docs/RESULTS.md`'s steganalyzer-leaderboard
    section for the full per-encoder DistilBERT-vs-baseline breakdown and the
    tokenizer-blind-spot finding on `tag`/`whitespace`. Caveat: one GPU detector
    architecture (DistilBERT) and one CPU baseline were run; a larger model, a
    byte-level tokenizer, or an ensemble could still shift these numbers.
- **Extending:** add an encoder by writing an adapter in `mcc.build_benchmark`; add a domain
  by harvesting into the corpus (see corpus datasheet).
