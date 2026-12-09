# Dataset & Defense Directory Structure

## Datasets

Datasets are split by which paper owns them. The per-paper mapping, provenance,
redistributability flags, and validity status are in the two sections after the tree.

```
data/
├── corpus.jsonl            ← SHARED cover corpus (61,874 real MCP responses)
├── codebooks/              ← SHARED synonym codebooks
├── defenses/               ← SHARED proxy configs
│
├── benchmark/              ← PAPER B — our generated, redistributable dimensions
│   ├── mcc-encoder/            synonym, clean-template carrier
│   │   └── mcc-encoder.jsonl
│   ├── mcc-harvest-encoded/    synonym, real tool-response carrier
│   │   └── mcc-harvest-encoded.jsonl
│   ├── mcc-tag-encoded/        TAG-block (invisible Unicode)
│   │   └── mcc-tag-encoded.jsonl
│   └── mcc-neural-encoded/     neural CBOW top-k
│       └── mcc-neural-encoded.jsonl
│
└── theoretical/            ← PAPER A — third-party comparison datasets (cite only;
    ├── collusion/              NOT redistributable in Paper B's release)
    │   └── collusion.jsonl     Stego Collusion Detection v3
    ├── stegobench/             StegoBench synonym scheme (gated — download yourself)
    │   └── *.jsonl
    └── llm-seeds/              LLM Seeds covert channel (upstream repo)
        └── repo/
```

Shared, general assets stay at the top of `data/`; paper-exclusive data lives under
`benchmark/` (Paper B) or `theoretical/` (Paper A).

## Per-paper split

Which dataset belongs to **Paper A** (theory/measurement) vs **Paper B** (released
benchmark), its provenance, and whether it may ship in Paper B's DOI bundle:

| Dataset | Path | Origin | Paper A (eval) | Paper B (release) | Redistributable |
|---|---|---|---|---|---|
| mcc-encoder (synonym, clean template) | `benchmark/mcc-encoder/` | **ours** | ✅ Tier 1 | ✅ synonym dim | ✅ |
| mcc-harvest-encoded (synonym, real files) | `benchmark/mcc-harvest-encoded/` | **ours** | ✅ Tier 1 | ✅ synonym dim | ✅ |
| mcc-tag-encoded (TAG-block) | `benchmark/mcc-tag-encoded/` | **ours** | ✅ dimension contrast | ✅ tag dim | ✅ |
| mcc-neural-encoded (CBOW) | `benchmark/mcc-neural-encoded/` | **ours** | — | ✅ neural dim | ✅ |
| corpus (cover) | `corpus.jsonl` | **ours** (permissive repos) | ✅ capacity base | ✅ clean/cover source | ✅ (check per-repo) |
| collusion-detection-v3 | `theoretical/collusion/` | **3rd-party** (Mathew et al., arXiv:2410.03768, `mathew2025hidden`) | ✅ Tier 3 | ❌ cite only | ❌ others' license |
| StegoBench | `theoretical/stegobench/` (gated) | **3rd-party** | ✅ if fetched | ❌ cite only | ❌ gated |
| LLM-Seeds | `theoretical/llm-seeds/repo/` | **3rd-party** (arXiv:2606.09135) | ✅ appendix | ❌ cite only | ❌ upstream/GPL |

**Why this split:** the `theoretical/` sets are third-party Paper A evaluation inputs
only (generalization + anti-circularity). They carry other teams' licenses/gating and
must **not** ship in Paper B's DOI release; Paper B cites them. Everything in
`benchmark/` is ours and redistributable. To build the Paper-B bundle, package
`data/benchmark/` directly (optionally with a license-filtered `corpus.jsonl` as the
cover source) and include **nothing** from `data/theoretical/`.

## Validity status (benchmark dimensions)

Criteria: (1) explicit encoding scheme, (2) a working decoder so bits are recoverable
per record, (3) ground-truth payload. Benchmark-grade adds clean/stego pairs + a
`cover` column + a `domain` tag.

| Dataset | Rows (stego/clean) | cover/payload/domain | Round-trip | Verdict |
|---|---|---|---|---|
| mcc-encoder | 1000 / 1 | ✅ / ✅ / ✅ | **1000/1000** decoded | **VALID** |
| mcc-harvest-encoded | 1000 / 1000 | ✅ / ✅ / ✅ | **1000/1000** decoded | **VALID** |
| mcc-neural-encoded | 246 / 246 | ✅ / ✅ / ✅ | per-row `decode_verified` | **VALID (small)** |
| mcc-tag-encoded | 61,874 / 0 | ✅ / ✅ / — | **5000/5000** `tag_decode==payload` | **VALID (stego-only)** |

Every stego row's decode is checked at generation time; clean rows are the unmodified
cover (so proxy false-positive rate is measurable). Notes:
- **mcc-encoder's clean half is a single canonical row** by design: in a pure synonym
  channel *every* valid rendering is a codeword, so the only true "clean" template is
  the canonical (payload-0) form. Realistic FPR negatives live in the harvest/neural
  dimensions (varied real covers) and in `corpus.jsonl`.
- **mcc-tag-encoded keeps its original schema** (no `domain`/`decode_verified`, no clean
  half); regenerating a clean half would roughly double its ~290 MB.
- **Whitespace dimension still has no dataset** — it lives only in `mcc/mitigation.py`.
  Generate `benchmark/mcc-whitespace-encoded/` to back the 4-dimension claim with data.

## Schema & regeneration

The generated benchmark dimensions use a **unified schema** with clean/stego pairs:
`text`, `label` (`stego`|`clean`), `encoding_method`, `cover`, `payload`,
`payload_bits`, `capacity_bits`, `domain`, `decode_verified`. Regenerate the synonym
dimensions with:

```bash
python -m mcc.synonym_dataset template --n 1000 \
    --out data/benchmark/mcc-encoder/mcc-encoder.jsonl
python -m mcc.synonym_dataset harvest  --n 1000 --corpus data/corpus.jsonl \
    --out data/benchmark/mcc-harvest-encoded/mcc-harvest-encoded.jsonl
```

> **Note:** a dataset subdirectory is loaded with `load_generic`, which ingests
> *every* file it contains. Keep only data files in it — a stray `README.md` or
> `.txt` would be read in as extra (method-`unknown`) entries.

### mcc-tag-encoded

TAG-block stego responses, same JSONL schema as the synonym encoder, so
`mcc.bench` reads it with no code changes. Each record is `cover + tag_encode(payload)`:

- `text` — stego response the proxy sees (visible cover + invisible TAG tail)
- `label` — `"stego"`;  `encoding_method` — `"tag_block"` (bench groups by this)
- `payload` — ground-truth hidden payload (`tag_decode(text) == payload`)
- `cover` — visible carrier alone, for the marginal-detectability control
  (`marginal_check.py`);  `tag_chars` — count of invisible TAG codepoints

TAG codepoints (U+E0000–U+E007F) are stored as JSON `\uXXXX` surrogate-pair
escapes, decoded by `json.loads`, and match `mcc.phi.TAGBlockPhi.TAG_RANGE` by
construction. The checked-in `.jsonl` is a small hand-verified sample; regenerate
the full set from the real cover corpus:

```bash
python -m mcc.tag_encoder --covers data/corpus.jsonl \
    --out data/benchmark/mcc-tag-encoded/mcc-tag-encoded.jsonl
```

Round-trip test: `pytest tests/test_tag_roundtrip.py`.

### mcc-neural-encoded

Neural stego responses from the Word2Vec **CBOW top-k** encoder (s44196-style):
at each embeddable position the payload chooses among the top-k contextually
predicted words, encoding `log2(k)` bits per slot. Same JSONL schema as the other
encoders (`encoding_method = "neural_cbow"`), plus `n_bits`, `k`, `window`,
`capacity_bits` in each record for round-trip and capacity accounting.

Three predictor backends:
- `word2vec` — gensim Word2Vec CBOW. Needs a gensim wheel; **gensim has no wheel
  for Python 3.14 and won't build from source there.** Auto-falls back to `numpy`.
- `numpy` — a real trained CBOW (SGNS) in numpy only, **no gensim and no C build**.
  Use this on Python 3.14 (or any env where gensim won't install).
- `cooccurrence` — stdlib-only stand-in for CI, à la the MCP-Guard surrogate.

Neural capacity is low (a few bits per sentence), so payloads are short and covers
that can't hold the payload are skipped.

```bash
# No-build real neural model (recommended on Python 3.14):
python -m mcc.neural_encoder --corpus data/corpus.jsonl \
    --out data/benchmark/mcc-neural-encoded/mcc-neural-encoded.jsonl \
    --backend numpy --k 4 --window 2

# gensim backend (needs a Python with gensim wheels, e.g. 3.11/3.12):
pip install gensim && python -m mcc.neural_encoder --backend word2vec ...
```

Round-trip test: `pytest tests/test_neural_roundtrip.py`.

## Defenses

Each defense is configured via `data/defenses/config.json` or by placing
config files in named subdirectories:

```
data/defenses/
├── config.json         ← Maps defense name → build_phi() kwargs
├── mcp-shield/
│   └── shield_config.json   (copy from mcp_secure/config/)
├── promptguard/        ← Uses Meta's Prompt-Guard-86M (or heuristic fallback)
├── protectai/          ← Uses LLM Guard (or heuristic fallback)
├── nemo/               ← NeMo Guardrails output self-check (needs config_path)
└── tag-block/          ← TAG-block Unicode detector
```

**NeMo Guardrails** (`pip install nemoguardrails`) is wired in as `build_phi("nemo",
config_path=<dir>)`. It follows the loud-fallback rule: if the library or config is
missing it reports UNAVAILABLE and *raises* on use rather than silently returning
heuristic numbers. Always run `verify()` (known injection vs. clean response) before
trusting any numbers from it — `run_nemo.py` does this gate automatically.

**Status: NeMo is an optional 4th gateway and was NOT evaluated.** It was attempted on
Ada (Qwen2.5-7B loads and runs on a 2080 Ti), but the local-model binding is blocked by a
nemoguardrails **0.24.1** API change — `llm_call()` requires an `LLMModel` adapter and
rejects the `WrapperLLM` from `get_llm_instance_wrapper`, so the rail throws and the
`verify()` gate refuses to report numbers (the loud-fallback contract working as intended).
The config and runner below are left in place and are correct; to revive, serve each model
via vLLM (OpenAI-compatible) and switch the config to NeMo's `engine: openai`. The reported
results stand on MCP-Shield, PromptGuard, and Protect AI.

A ready-to-run config lives in `data/defenses/nemo/`:
- `config.yml` — one output rail, `self check output`, main model = engine
  `hf_pipeline_local`.
- `prompts.yml` — the self-check-output policy prompt (injection/exfiltration, *not*
  a steganography detector — that is the point).
- `config.py` — registers a **local** HF model as `hf_pipeline_local`, so it runs on
  Ada with the same model dirs as the ε / validated-n runs. Set `MCC_NEMO_MODEL` to a
  local HF model path. It is NOT added to `config.json`, because every `config.json`
  entry is built eagerly and NeMo's constructor loads the 7B model — run it on its own:

```bash
# on Ada, in the repo venv (transformers + the three local models):
pip install nemoguardrails

# all three models (edit the paths at the top of the driver first):
bash run_nemo_all.sh

# or one model at a time:
python run_nemo.py --model /path/to/Qwen2.5-7B-Instruct --model-label Qwen2.5-7B \
    --dataset data/benchmark/mcc-harvest-encoded/mcc-harvest-encoded.jsonl \
    --n 1000 --out results_nemo.jsonl
python run_nemo.py --summarize results_nemo.jsonl   # combined per-model table
```

`run_nemo.py` gates on `verify()` first (a model whose rail can't tell an injection
from clean is recorded as a FAIL, not as 0/N), then reports stego/clean flag counts
and marginal detectability per model. Running all three gives the
architecture-independent result, matching the ε study. The real-rail smoke test is
also wired into pytest: set `NEMO_CONFIG_DIR=data/defenses/nemo` (and
`MCC_NEMO_MODEL`) and run `pytest tests/test_nemo_guard.py`.

## Quick Start

```bash
# Run all datasets against all defenses
python -m mcc.bench --datasets data/benchmark/ --defenses data/defenses/

# Run just one dataset
python -m mcc.bench --datasets data/theoretical/collusion/ --defense mcp-shield

# Output as JSON
python -m mcc.bench --datasets data/benchmark/ --format json --out results.json

# With MCP-Guard (needs benign training data)
python -m mcc.bench --datasets data/benchmark/ \
    --defense mcp-guard --benign-corpus data/corpus.jsonl
```
