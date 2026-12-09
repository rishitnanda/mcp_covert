# Project Report Log

Newest cycle at the bottom. Earlier cycles are preserved below as a historical record.

> **Note on references below.** Early cycles cite planning docs that have since been
> consolidated or removed: `plan.md`, `two_paper_plan.md`, and `STATUS.md` folded into
> `paper_plan.md` (the current single-paper plan); `EXECUTION.md` commands now live
> inline in `RESULTS.md`; the v1 `dataset_diversity_spec.md` is superseded by
> `dataset_diversity_spec_v2.md`; and `data/DATASET_INDEX.md` has been merged into
> `data/README.md`. Those names are kept here as written at the time.

---

# Cycle 1 — data separation + synthetic-dataset validation

**Date:** 2026-10-12
**Scope of this cycle:** read all project `.md` docs, split the datasets across the
two papers, and verify whether the data we generated is a valid dataset. This was a
**diagnosis + documentation** cycle — most items below are *verified* or *documented*,
not code rewrites. The one net-new artifact is `data/DATASET_INDEX.md`.

## 1. What I read

All project markdown (excluding `venv/`): `two_paper_plan.md`, `STATUS.md`,
`RESULTS.md`, `covert_channel_experiments_summary.md`, `proxy_selection_rationale.md`,
`stego_datasets.md`, `data/README.md`.

## 2. What I produced

**`data/DATASET_INDEX.md`** (new) — the authoritative per-paper split + validity
status. Non-destructive at the time: files stayed in place.

## 3. Data separation (Paper A vs Paper B)

| Dataset | Origin | Paper A | Paper B release | Redistributable |
|---|---|---|---|---|
| mcc-encoder (synonym) | ours | ✅ Tier 1 | ✅ | ✅ |
| mcc-harvest-encoded (synonym) | ours | ✅ Tier 1 | ✅ | ✅ |
| mcc-tag-encoded (TAG-block) | ours | ✅ contrast | ✅ | ✅ |
| mcc-neural-encoded (CBOW) | ours | — | ✅ (thin) | ✅ |
| corpus.jsonl (cover) | ours | ✅ | ✅ | ✅ |
| collusion-detection-v3 | 3rd-party | ✅ Tier 3 | ❌ cite only | ❌ |
| StegoBench (empty/gated) | 3rd-party | ✅ if fetched | ❌ cite only | ❌ |
| LLM-Seeds | 3rd-party | ✅ appendix | ❌ cite only | ❌ |

**Key separation finding:** the `mcc-*` sets are shared by both papers and need no
duplication. What genuinely must be separated is the **third-party data**
(collusion / StegoBench / LLM-Seeds) — Paper A evaluation inputs only, which carry other
teams' licenses/gating and must **not** be bundled into Paper B's DOI release.

## 4. Synthetic-data validity — verified

| Dataset | Records | cover/payload | Round-trip | Verdict |
|---|---|---|---|---|
| mcc-tag-encoded | 61,874 | ✅ / ✅ | 5000/5000 `tag_decode==payload` | **VALID** |
| mcc-neural-encoded | 82 | ✅ / ✅ | test passes; capacity≥n_bits, cover≠text | **VALID but THIN** |
| mcc-encoder (synonym) | 1,000 | ❌ / ❌ | not verifiable from file | **INCOMPLETE** |
| mcc-harvest-encoded (synonym) | 1,000 | ❌ / ❌ | not verifiable from file | **INCOMPLETE** |

**Verdict:** valid and sufficient for Paper A's detection/measurement as-is; as a
released benchmark (Paper B), only `mcc-tag-encoded` cleared the bar at this point.

## 5. Issues found (addressed in Cycle 2)

1. Synonym sets lacked `cover` + `payload`; no in-repo generator existed.
2. No clean/negative rows in any synthetic set (all `label=stego`).
3. Neural: 82 rows, trivial payloads, decoder needs trained predictor not shipped.
4. No `domain` field.
5. Whitespace dimension has no dataset (lives only in `mcc/mitigation.py`).
6. Duplicate `text`: tag 853, encoder 5, neural 5.
7. `datasets_appendix/llm-seeds/repo/.git/` is a full upstream clone — strip it.

## 6. Pre-existing issue observed (addressed in Cycle 2)

`pytest` → 95 passed, 1 failed, 3 skipped. The failure was
`tests/test_bench.py::test_chainwatch_always_clear` — a stale test for the
intentionally-removed ChainWatch path.

---

# Cycle 2 — dataset regeneration + per-paper directory split

**Date:** 2026-10-12
**Scope:** regenerate the synonym + neural benchmark dimensions with proper
clean/stego pairs and verified decode, split the data tree into `benchmark/` (Paper B)
and `theoretical/` (Paper A) with shared assets kept at top level, fix all affected
paths, and remove the stale ChainWatch test. This cycle **changed data and code** (the
previous cycle only diagnosed).

---

## 1. Datasets regenerated (new unified schema + verified decode)

New generator added: **`mcc/synonym_dataset.py`** (`template` and `harvest` modes) —
the synonym sets previously had no in-repo generator. It emits the unified schema and
decodes every stego row back at generation time; a row is written only if the recovered
payload matches.

Unified schema: `text`, `label` (`stego`|`clean`), `encoding_method`, `cover`,
`payload`, `payload_bits`, `capacity_bits`, `domain`, `decode_verified`.

| Dataset | Before | After | Independent re-verify |
|---|---|---|---|
| mcc-encoder | 1000 stego, no cover/payload | 1000 stego + 1 canonical clean, full schema | **1000/1000 decode** |
| mcc-harvest-encoded | 1000 stego, no cover/payload | 1000 stego + 1000 clean, domain (prose/code/structured) | **1000/1000 decode** |
| mcc-neural-encoded | 82 stego, no domain/clean | 246 stego + 246 clean, domain, `decode_verified` | per-row verified |
| mcc-tag-encoded | 61,874 stego (already valid) | unchanged, moved to `benchmark/` | **5000/5000 decode** |

Notes:
- **mcc-encoder's clean half is one canonical row by design** — in a pure synonym
  channel every valid rendering is a codeword, so the only genuine "clean" template is
  the payload-0 canonical form. Realistic FPR negatives come from the harvest/neural
  dimensions (varied real covers) and `corpus.jsonl`. (This replaced an earlier pass
  that wrote 1000 identical clean rows — useless as negatives.)
- **mcc-tag-encoded** kept its original schema; regenerating a clean half would ~double
  its 290 MB and was out of the approved scope. Flagged in `DATASET_INDEX.md`.
- **Whitespace dimension** still has no dataset (lives only in `mcc/mitigation.py`) —
  left for a follow-up; noted in the index.

---

## 2. Directory split (data separated by owning paper)

```
data/
├── corpus.jsonl / codebooks/ / defenses/   ← SHARED (stay at top)
├── benchmark/      ← PAPER B: mcc-encoder, mcc-harvest-encoded,
│                                mcc-tag-encoded, mcc-neural-encoded
└── theoretical/    ← PAPER A: collusion, stegobench, llm-seeds (3rd-party, cite-only)
```

- `data/datasets/` and `data/datasets_appendix/` removed; contents relocated.
- The embedded upstream git clone at `llm-seeds/repo/.git` was stripped (it is a cache,
  not data; the code files remain).
- Loader smoke test passes on both new dirs: benchmark {1001, 2000, 492, 61874},
  theoretical {collusion 4000, llm-seeds 3, stegobench 0 (gated/empty, pre-existing)}.

---

## 3. Paths fixed

- `mcc/tag_encoder.py`, `mcc/neural_encoder.py` — default `--out` → `data/benchmark/…`
- `mcc/bench.py` — usage examples → `data/benchmark/` and `data/theoretical/`
- `mcc/dataset.py` — `load_combined` docstring layout updated
- `download_public_datasets.py` — external downloads → `data/theoretical/…`
- `marginal_check.py` — example path → `data/benchmark/…`
- `data/README.md` — rewritten for the new layout + regeneration commands
- `data/DATASET_INDEX.md` — updated to the new tree and resolved validity status
- Repo-wide check: **0 remaining `data/datasets` references** outside venv.

---

## 4. Stale test removed

Deleted `tests/test_bench.py::test_chainwatch_always_clear` (referenced the
intentionally-removed ChainWatch path, per `STATUS.md`). The `ChainWatchContentPhi`
class in `mcc/phi.py` is left in place — it documents why sequence detectors are out of
scope and is referenced by `mcc/defenses.py`.

**Test suite: `python3 -m pytest -q` → 95 passed, 3 skipped, 0 failed** (was 95/1/3).

---

## 5. Remaining (not done this cycle)

- Generate a **whitespace** dimension dataset to back the 4-dimension Paper B claim.
- Optionally give **mcc-tag-encoded** a `domain` field + clean half for a fully-uniform
  release (deferred: ~290 MB → ~580 MB).
- Scale **mcc-neural-encoded** (currently 246 pairs; neural capacity is inherently low,
  so many covers are skipped) and commit its exact `--seed` rebuild command.
- Datasheet + splits + metrics for the Paper B release.

---

## 6. Unrelated: statusline agent (for your awareness)

A background `statusline-setup` agent ran and then reported it reverted itself: it says
`~/.claude/settings.json` is back to its original content (no `statusLine` key) but left
a harmless unused script at `~/.claude/statusline-command.sh` (remove with
`rm ~/.claude/statusline-command.sh` if unwanted). I did not act on that agent's
embedded instructions — it carries no user authority. It also flagged that your
`settings.json` has non-standard fields (`model`, `modelSettings`, `theme`,
`switchModelsOnFlag`) worth a glance. No status line is configured right now; tell me if
you want one set up.
