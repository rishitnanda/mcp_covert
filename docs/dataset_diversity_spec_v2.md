# Benchmark Diversity Spec v2 — MCP Covert-Channel Dataset

**Status:** FROZEN for everything the current corpus supports (all six decisions resolved;
per-cell weights measured, n=200, `cell_weights.json`). The domain axis expands from 3 to 6
only when harvest adds `github_issue` / `db_dump` / true `api_json` — the one remaining
open item. See §0, §6, and the §7 checklist.
**Supersedes:** the v1 draft (removed). This is the canonical, sole diversity spec; §0
records what changed from v1 and why.
**Author:** Rishit Nanda · **Date:** October 2026

---

## 0. What changed from v1, and why (read this first)

v1 proposed six carrier domains, an N=1M size knob, a 50/50 clean/stego split, and a
90-cell (5×6×3) stego matrix. Running `profile_domains.py` on the real corpus
(61,874 records, 22,589 distinct sources) showed three of those assumptions do not hold
against the data that actually exists:

```
coarse kind:   prose 81.8%   code 9.4%   structured 8.9%
fine domain:   docs 81.8%   code 14.2%   api_json 4.0%
               github_issue 0   db_dump 0   file_read 0   (absent)
```

Three findings drive every change in this version:

1. **The corpus is a GitHub repo file-read harvest.** Every sampled record is
   `tool: get_file_contents` from repos. So `github_issue` (needs an issues API harvest)
   and `db_dump` (needs a database-server harvest) have **zero rows** — they are absent,
   not merely starved. `file_read` resolves to zero too, because the profiler always
   assigns a more specific type before the fallback fires.

2. **`api_json` (4.0%) is mislabeled.** It is repo JSON/config files (e.g. `package.json`
   caught by the `.json` extension), not live API response envelopes. Calling it
   `api_json` is exactly the mislabel a reviewer catches. Renamed `config_json` here;
   true API-envelope data is a separate harvest target.

3. **50/50 collides with the matrix.** Clean rows can only be real covers (~22.6k distinct
   sources, 61.9k chunks). The stego side multiplies covers by encoders × payload-classes
   (~hundreds of thousands). Forcing 50/50 would require duplicating each cover ~10× on the
   clean side — the degenerate-negatives mistake already fixed in Cycle 2. Resolved by
   dropping 50/50 (Decision 1 / §1 Axis D).

**Consequence for the freeze:** the six-domain "capacity varies across MCP response types"
claim is not supportable on today's corpus — it is ~96% prose+code from one collection
method. The domain axis therefore stays **provisional pending harvest**; everything else
is frozen so generation of the supported dimensions can begin now.

---

## 1. The axes

A row is one `(cover, stego, payload, metadata)` record, located by four axes.

### Axis A — Encoding dimension (the attack) — **FROZEN: 5 encoders**

| id | encoder | status | role |
|----|---------|--------|------|
| `synonym` | `mcc.encoder` (mixed-radix synonym) | ✅ built, decode-verified | primary, Theorem 2 |
| `tag` | TAG-block Unicode (`mcc.tag_encoder`) | ✅ built (61,874) | contrast: trivially detectable once known |
| `base64` | Base64-in-field | ⚠ **build this cycle** | cheapest independent 5th dimension |
| `whitespace` | trailing space/tab (`mcc.mitigation` logic) | ⚠ logic only, no dataset | promote to real encoder + dataset |
| `neural` | CBOW top-k (`mcc.neural_encoder`) | ⚠ thin (246 rows), capacity deferred | recover on py3.12 (gensim) |

**Decision 2 — FROZEN at 5, including base64; NOT 6–7.** Base64 is a standard library call
(`base64.b64encode`), needs no linguistic modeling or judge, and is genuinely orthogonal
to synonym (word choice) and tag (invisible Unicode) — a real extra residual channel for
Theorem 3 at near-zero cost. It is also *insurance*: if whitespace or neural slips, base64
keeps a clean ≥3-real-dimension story.

**Why not homoglyph / wordsplit (the v1 "6–7" option):** homoglyph overlaps tag's
invisible-Unicode dimension, and wordsplit is a weaker, more detectable channel. Adding
near-duplicates *dilutes* the "N *independent* dimensions" claim rather than strengthening
it. Five distinct channels is the stronger Theorem-3 story. The schema keeps slots for them
(`encoding_method` is open), so they can be added later without a re-freeze.

Build-readiness tiers (freeze does not wait on the ⚠ encoders; the table marks them gated):
- **Ready now:** synonym, tag.
- **Build this cycle:** base64 (trivial), whitespace (promote from mitigation logic).
- **Recover then include:** neural (gensim on py3.12; inherently low capacity).

### Axis B — Carrier domain (the surface) — **PROVISIONAL, harvest-gated**

Reality from the profiler, not aspiration:

| id | what it is | corpus status | in frozen matrix? |
|----|-----------|---------------|-------------------|
| `docs` | README/markdown/doc prose | ✅ 50,594 (81.8%) | **yes** |
| `code` | source files, diffs | ✅ 8,794 (14.2%) | **yes** |
| `config_json` | repo JSON/config (was mislabeled `api_json`) | ✅ 2,486 (4.0%) | **yes, renamed** |
| `github_issue` | issue/PR text, comments | ✗ 0 — needs issues-API harvest | **gated** |
| `db_dump` | query results, row sets | ✗ 0 — needs DB-server harvest | **gated** |
| `api_json` | live API response envelopes | ✗ 0 — distinct from config_json | **gated** |

**Decision 3 — FROZEN as a 3-domain matrix NOW (docs, code, config_json), expanding to 6
on harvest.** Shipping a six-domain table two-thirds empty would be dishonest; shipping
three *real* domains is defensible and lets generation start. The gated three are the
harvest shopping list (§6), each with a computed target so the cell is viable, not just
above the 2% line.

Note the imbalance *within* the real three: docs dwarfs code and config_json ~20:1 and ~20:1.
This is itself a reportable fact ("the MCP file-read surface is overwhelmingly prose"), but
it means per-cell targets must be capped by the smallest real domain's cover count, not by
docs (see §2).

### Axis C — Payload class (the use) — **FROZEN**

| id | size | represents |
|----|------|-----------|
| `signal` | ≤1 bit | "exfiltrate now" coordination signal |
| `medium` | ~32–64 bits | a URL, a key, a parameterized command |
| `full` | fill capacity | maximum per-response throughput |

**Capacity reality (RESULTS): synonym ≈ 13 bits/response (construction 16 on the 8-slot
codebook).** A single synonym response **cannot carry a 32–64 bit `medium` payload.** So for
synonym (and neural, which is lower still), `medium` collapses into `full` — the response is
simply filled. This is handled by the reassignment rule (§2 adjustment 1) and is **a
documented result, not a gap**: payload-class availability is a function of per-channel
capacity. High-capacity channels (tag, base64) populate all three classes; synonym/neural
populate effectively two (`signal`, `full`).

### Axis D — Label — **FROZEN: no 50/50 target**

`clean` (cover, no payload) and `stego` (encoded). **Every stego row keeps its exact cover**
for the matched pair.

**Decision 1 — FROZEN: Option A (cover-driven, not 50/50).**
- **Clean = one row per unique cover** (~22,589 sources; up to 61,874 if chunked covers are
  counted individually — pick one and state it, see §2).
- **Stego = the full encoder × domain × payload matrix** over those covers.
- FPR is measured on the clean set of **distinct real covers** (large, honest); detection
  rate is measured on the stego set. They are reported **separately**, never blended into one
  accuracy, so the natural imbalance is a non-issue.
- **Rejected:** padding clean to 50% (duplicates covers → fake FPR) and the one-encoder-per-
  cover variant (destroys the matrix that *is* the contribution).

---

## 2. The cell table (target counts) — **composition frozen; counts gated on harvest + pilot**

Size is **not** a free knob. N is derived: `N ≈ |clean| + |stego matrix|`, where the matrix
is (covers eligible per cell) × (feasible payload classes). "Multi-million" is not a target;
honest coverage of the matrix is. A reviewer asking "why this size" gets a derivation, not a
round number.

**Cover-counting decision (pick before generating):** clean = distinct `source_id` (22,589)
vs distinct chunks (61,874). Recommend **chunks (61,874)** as covers, since each chunk is an
independently-encodable response-sized unit, but **split by `source_id`** (§4) so chunks from
one source never cross splits. State whichever you pick in the datasheet.

### Clean half
One row per cover, distributed over the **real** domains only:
docs ~50,594 / code ~8,794 / config_json ~2,486 (≈ the profiler counts, minus any dropped in
dedup). No payload class on clean rows.

### Stego half — frozen matrix (today): 5 encoders × 3 real domains × payload-classes
= up to 45 notional cells, but the **real** cell count is lower because:

1. **Payload-class reassignment (FROZEN rule).** Where a cell's measured capacity < payload
   size, its rows move to the next-smaller class; document every reassignment, never silently
   drop. Concretely: synonym and neural have **no `medium` cell** (13 bits < 32); their rows
   are `signal` or `full` only. tag/base64 keep all three.
2. **Domain cover caps.** A cell cannot contain more stego rows than the domain has covers.
   config_json (2,486) and code (8,794) cap their cells far below docs. Target per cell =
   min(domain cover count, generation budget) × (payload split), **not** an even N/cells.

**Per-cell weights: measured, not guessed — but the pilot is BLOCKED on nothing now** for the
three real domains. Run the pilot capacity pass (below) on docs/code/config_json and replace
the v1 starting-weight table entirely. v1's weights are **deleted**, not carried forward,
because they were pre-data.

**Pilot command (fills the weight table for the real domains):**
```
# measure per-(encoder × real-domain) capacity on a sample, write weights
python -m mcc.capacity_pilot \
    --corpus data/corpus.jsonl \
    --domains docs,code,config_json \
    --encoders synonym,tag,base64,whitespace,neural \
    --judge <fp-7B judge, per RESULTS> \
    --sample 500 \
    --out data/benchmark/cell_weights.json
```
(If `mcc.capacity_pilot` does not exist yet, it is a thin wrapper over the existing validate-n
/ Σlog k measurement already used in RESULTS, looped over domain filters. Flag if you want it
written.)

---

## 3. Per-row schema — **FROZEN (matches Cycle 2 unified schema, + 2 fields)**

```
text            the row's text (cover if clean, stego if stego)
label           "clean" | "stego"
encoding_method "synonym" | "tag" | "base64" | "whitespace" | "neural" | "" (clean)
cover           the exact unmodified cover text (== text for clean rows)
payload         the secret bits as sent (hex/bitstring; "" for clean)
payload_bits    int, len of payload in bits (0 for clean)
capacity_bits   measured/structural capacity of this row's slots
domain          "docs" | "code" | "config_json" | "github_issue" | "db_dump" | "api_json"
payload_class   "signal" | "medium" | "full" | "" (clean)
decode_verified bool — stego rows decoded back at generation; row kept only if match
source_id       provenance: which harvest record the cover came from (the SPLIT KEY)
provenance      "harvested" | "synthetic"   # NEW — hard label per the C-then-B plan
```

**Invariant (kept from Cycle 2):** every `stego` row has `decode_verified == true`. A row
that does not decode back to its payload is never written.
**New invariant:** every row carries `provenance`; harvested and synthetic are never mixed
without the label (context §2, C-then-B).

---

## 4. Splits — **FROZEN**

- **train / val / test = 80 / 10 / 10**, stratified by (encoder × domain × label).
- **Split by `source_id`, not by row.** All rows derived from the same cover — *across every
  encoder* — go to the same split. This is the single most important anti-leakage rule: a
  cover's synonym-stego and its base64-stego must not land on opposite sides, or a
  steganalyzer learns the cover, not the channel. (**Implementation note:** `source_id` is the
  cover key, shared by all encoder versions of that cover.)
- **Held-out unseen-domain split:** hold one real domain entirely out of train to test
  cross-domain generalization. With only three real domains, hold out **code** (the middle-
  sized one) — holding out docs starves training, holding out config_json gives too thin a
  test. Revisit once harvest adds domains.

---

## 5. Baselines to run on the frozen matrix (the paper's tables)

1. **Per-dimension capacity**: Σlog k, validated n, ε — per cell (pilot first, then full).
2. **Deployed-proxy detection + marginal**: MCP-Shield, PromptGuard, Protect AI, (NeMo)
   per cell. Expected: carrier-tracking marginals ≈ 0 for synonym; ~100% for tag by matched
   detector. (Per the standing lesson: confirm NO "FALLING BACK TO REGEX HEURISTIC" first.)
3. **Purpose-built steganalyzer** (the honest-boundary test): train on train split, report
   separability on test + unseen-domain split, per dimension. THE new result.
4. **Mitigation effectiveness**: capacity before/after normalization, per dimension
   (synonym 16→0, residual whitespace ~20, per RESULTS).

---

## 6. Harvest gate — what unlocks the 6-domain spec (the shopping list)

The three gated domains come straight out of the profiler's zeros. Each target is sized so
the domain can fill its stego-matrix slice *and* survive the by-source split — i.e. enough
**distinct sources**, not just rows, that an 80/10/10 source split leaves a usable test cell.

| domain | source in the wild | distinct-source target | rationale |
|--------|--------------------|------------------------|-----------|
| `github_issue` | GitHub MCP server: issues/PRs/comments | **≥ 500 sources** | matches code's viability; 10% test split = ~50 unseen sources |
| `db_dump` | a sqlite/postgres MCP server: query result sets | **≥ 500 sources** | same floor; structured rows differ enough from config_json to warrant their own cell |
| `api_json` | live API-call MCP servers: response envelopes | **≥ 500 sources** | the *real* api_json, distinct from config_json |

Floor reasoning: config_json already works as a cell at 2,486 rows / (fewer) sources, but
that's near the edge. 500 distinct sources per new domain is the point where each clears the
~2% starvation line on a rebalanced corpus **and** yields a non-trivial unseen-domain test
split. Harvest beyond 500 improves the "capacity varies by type" claim; 500 is the viability
floor, not the goal.

**When harvest clears the floor for a domain:** add it to Axis B's frozen set, re-run the
pilot (§2) to get its per-cell weights, and regenerate. No other part of this spec changes —
that is the point of freezing everything else now.

---

## 7. Freeze checklist — state after this version

- [x] **Decision 1 (composition):** Option A, cover-driven, 50/50 dropped. **FROZEN.**
- [x] **Decision 2 (encoder count):** 5, incl. base64; not 6–7. **FROZEN.**
- [~] **Decision 3 (domain count):** 3 real now (docs/code/config_json); 6 on harvest.
      **FROZEN for the real three; the other three are harvest-gated (§6).**
- [x] **Decision 4 (payload reassignment):** rule frozen; synonym/neural `medium`→`full`
      collapse documented. **FROZEN.**
- [x] **Decision 5 (per-cell weights):** **MEASURED** (capacity pilot, fp Qwen2.5-7B judge,
      n=200/domain, seed 0 — `data/benchmark/cell_weights.json`). Per-domain synonym bits:
      **docs 10.47 / config_json 10.40 / code 7.52**; whitespace bits: 161.9 / 371.1 / 446.3;
      tag/base64 flat (carrier-independent); neural deferred. v1's guessed weights are
      replaced. **FROZEN.** Consequence: all three domains measure ~7–10 synonym bits, so
      the synonym `medium→full` collapse (Decision 4 / §2) applies to every domain, not just
      the thin ones.
- [x] **Decision 6 (split-by-source_id):** frozen, cover-key semantics specified. **FROZEN.**

**Bottom line:** all six decisions are resolved and the weight table is measured
(`cell_weights.json`, n=200). Generation of the 5-encoder × 3-real-domain matrix is
**unblocked and can begin now.** The full 6-domain benchmark remains gated only on the §6
harvest (github_issue / db_dump / true api_json) — the project's stated critical-path long
pole, now with concrete per-domain targets.