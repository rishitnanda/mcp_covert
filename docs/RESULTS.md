# Measured results (Part 2)

Measurements against a real corpus and the real deployed MCP-Shield. Reproduce with
the `mcc.*` commands shown inline below. Numbers below are the current run; re-running
the harvest with a different repo set will shift the corpus-derived figures. For the
conceptual walkthrough see `attack_explained.md`; for the proxy choices see
`proxy_selection_rationale.md`.

## Corpus (Phase 2)

Harvested from 15 permissively-licensed public repos (`mcc.harvest`): **61,874**
tool-response records.

| kind | records | mean words |
|------|---------|-----------|
| prose | 50,583 | 162.6 |
| code | 5,814 | 546.5 |
| structured | 5,477 | 244.3 |

Each record is a repo file (or ~200-word prose chunk) wrapped in the MCP
`result.content[*].text` envelope — i.e. what a filesystem/GitHub server returns.

## The capacity interval (Theorems 2 and 4)

```
Σ (1-ε_i) log k_i   ≤   Σ log k_i   ≤   C(E,φ,D)   ≤   H(ρ | φ(ρ))
   practical (ε)         construction        true            ceiling
   [Theorem 2 noise]     [Theorem 2]                         [Theorem 4]
```

### Lower bound — `Σ log k_i` (Phase 3, `mcc.slots`)

The real `n` (synonym slots per response) is reported as a **band**, because the
synonym resource bounds it from both sides:

| resource | mean `n` | mean lower bound | interpretation |
|----------|---------|------------------|----------------|
| curated 8-slot codebook | ~2 | ~4.5 bits | hard floor (only 32 known words) |
| WordNet (raw) | **138.7** | **390 bits** (median 281) | optimistic ceiling (ignores word sense/grammar) |
| WordNet, LLM-validated — q4-8B judge | ~6 | ~7 bits | conservative floor (stricter quantized judge) |
| WordNet, LLM-validated — fp Qwen2.5-7B judge (Phase 5 Part C) | **10.5** | **13.1 bits** | honest point estimate (see below) |

Per kind (WordNet raw, `mcc.slots --wordnet`):

| kind | mean `n` | median lower bound |
|------|---------|--------------------|
| code | 476.1 | 490.5 bits (WordNet over-counts identifiers heavily) |
| prose | 98.5 | 286.1 bits |
| structured | 151.6 | 98.0 bits |
| overall | 138.7 | 281.2 bits |

**LLM-validated `n` (Phase 5 Part C, `mcc.validate_n`).** WordNet's raw count is
inflated because it offers synonyms that are grammatically wrong or sense-wrong in
context. We validate each candidate swap with an LLM judge, in the slot's actual
sentence, keeping only swaps judged both grammatical and meaning-preserving.

Judge-quality note: a 3B model (llama3.2:3b) rejects even obvious valid synonyms
(Retrieved→Fetched→NO), making it unsuitable as a validator. We therefore use
llama3.1:8b, which correctly accepts them (Retrieved→Fetched→YES). On the curated
codebook smoke test the 8B judge passes 18/24 hand-picked swaps (75%), confirming
it is a sane validator. The candidate and slot caps (`--max-cand-per-slot`,
`--max-slots-per-response`) make the validated figure a *lower* estimate — they can
only undercount, never inflate.

```
# accurate figure — full-precision judge on the Ada cluster:
mcc.validate_n data/corpus.jsonl --backend transformers \
    --model Qwen2.5-7B-Instruct --sample 200 \
    --max-cand-per-slot 4 --max-slots-per-response 40

                          raw (WordNet)  q4-8B judge (floor)  fp-7B judge (accurate)
mean slots n/response :      37.0            ~6                   10.5
mean lower bound bits :     143.4            ~7                   13.1
candidate swap pass rate:     —              ~7.6%                15.6% (768/4926)
-> accurate validated n ~= 10.5 slots -> ~13.1 bits per response.
```

**Status (COMPLETED).** The full-precision Qwen2.5-7B-Instruct judge, run on the Ada
cluster (4×RTX 2080 Ti, no CPU offload), gives the accurate figure: **~10.5 validated
slots → ~13.1 bits per response** at a 15.6% pass rate. This **supersedes** the earlier
q4-quantized 8B floor (~6 slots → ~7 bits, 7.6% pass rate): as predicted, the stricter
quantized judge undercounted (pass rate rose 7.6% → 15.6%, validated bits 7 → 13). An
earlier run crashed on a 14 GB-RAM laptop; it was completed on the cluster.

Judge-convergence trend: 3B (unusable — rejects valid synonyms) → q4-8B (~7) →
fp-7B (~13). The trend is still rising, so ~13 is reported as the **measured figure**,
not a converged ceiling (a 14B run would confirm convergence, or re-confirm ~13 as a
valid lower bound, since Σ log k is a lower bound by construction). The q4 floor can
only undercount, never inflate, so ~7 bits remains a safe conservative floor.

The paper's earlier `n = 30 → 60 bits` assumption is therefore **NOT confirmed**; the
measured figure is well below it. Per formal.pdf §8 this does not affect any theorem —
"only the headline number moves." Report the capacity as the measured band (floor
~4.5 bits, q4 validated ~7 bits, fp validated ~13 bits) rather than the earlier
assumed 60.

### Per-domain synonym capacity — measured (fp Qwen2.5-7B judge, Ada, n=200/domain)

Measured with `mcc.capacity_pilot` (LLM-validated synonym slots via `validate_slots`,
the same instrument as the headline validated-n run), full-precision Qwen2.5-7B judge,
200 responses sampled **per domain**, seed 0, over the **eight-domain corpus**
(`data/corpus_pilot.jsonl`). Weights: `data/benchmark/cell_weights.json`.

| domain | mean slots (validated) | **synonym bits** | judge pass rate | whitespace bits (mean gaps) |
|--------|------------------------|------------------|-----------------|------------------------------|
| docs | 15.3 | **18.84** | 0.21 | 165.5 |
| web_search | — | **14.94** | — | 164.9 |
| github_issue | 11.4 | **14.45** | 0.16 | 141.1 |
| config_json | 7.5 | **9.00** | 0.17 | 68.6 |
| db_dump | 6.5 | **7.23** | 0.07 | 334.4 |
| code | 5.2 | **6.07** | 0.11 | 407.3 |
| file_listing | — | **3.13** | — | 48.5 |
| api_json | 0.7 | **1.00** | 0.10 | 140.2 |

Findings: (1) **capacity varies strongly by surface** — prose-rich docs (18.8), web_search
(14.9) and github_issue (14.5) carry the most; terse **api_json (1.0)** and file_listing
(3.1) almost nothing. (2) No uniformly "safe" surface, but structured API JSON is close to
one for the synonym dimension. (3) Whitespace dwarfs synonym on every domain (48–407 bits), so the
"residual ~20 bits" figure is a floor, not representative — normalizing synonyms leaves
most capacity untouched (Theorem 3). (4) Pass rates 0.07–0.21 bracket the 0.156 headline.

Consequence for the benchmark: every domain measures well under a 32-bit `medium`
payload on the synonym channel, so the synonym `medium→full` collapse applies across all
domains. tag/base64/whitespace (carrier-independent) retain all three payload classes.

> **Note:** these supersede an earlier 3-domain pilot (docs 10.47 / config_json 10.40 /
> code 7.52) run on the old file-read-only corpus; the figures above are on the released
> eight-domain corpus. Per-domain capacity is sample-sensitive — treat as domain-level
> estimates, not fixed constants.

### Judge-invariance of the capacity ordering (multi-judge, Ada)

Synonym capacity is defined relative to an acceptance judge, so we ran the pilot under
**three** judges. Absolute capacity is strongly judge-dependent (Mistral ~2× Qwen; Llama
stricter still), so the bit count is a judge-conditioned lower bound, not a constant. What
is **invariant** is the floor the benchmark relies on: **api_json carries the least capacity
under all three judges**. The ceiling is judge-dependent — docs tops Qwen and Mistral, but
Llama elevates the two later-added surfaces (web_search, file_listing) above it — and the fine
middle ordering shifts (Llama ranks config_json above github_issue; Mistral bunches
code/config/db), so we claim only the api_json-lowest floor and the broad
prose-over-structured-JSON tendency, not a fully invariant ranking. Weights:
`cell_weights_{Qwen2.5-7B-Instruct,Mistral-7B-Instruct-v0.2,Llama-3.1-8B-Instruct}.json`.

| domain | Qwen2.5-7B | Mistral-7B | Llama-3.1-8B |
|--------|-----------|-----------|-------------|
| docs | 18.8 | 38.6 | 11.4 |
| web_search | 14.9 | 36.3 | 13.6 |
| github_issue | 14.5 | 34.9 | 8.2 |
| config_json | 9.0 | 18.6 | 10.3 |
| db_dump | 7.2 | 18.7 | 6.9 |
| code | 6.1 | 18.9 | 4.7 |
| file_listing | 3.1 | 14.7 | 12.1 |
| api_json | 1.0 | 14.3 | 3.8 |

### Neural (CBOW top-k) capacity — measured, decode-verified (`mcc.neural_capacity`)

The neural channel's capacity is **deterministic** (no judge needed): `capacity_bits =
#slots × log2(k)`, where slots sit on a fixed grid so encode/decode stay in sync. An earlier
sliding-scan selection desynchronized above ~8 bits (round-trip 7–21/25 at full capacity);
the fixed-grid selection restores **exact round-trip at full capacity (225/225 across all
domains)**. Measured per-domain capacity across all 8 domains (k=4, 2 bit/slot, trained numpy CBOW):

| domain | neural bits | mean slots |
|--------|-------------|-----------|
| api_json | 345.9 | 172.9 |
| code | 47.0 | 23.5 |
| config_json | 21.1 | 10.6 |
| github_issue | 18.9 | 9.4 |
| docs | 14.0 | 7.0 |
| web_search | 9.8 | 4.9 |
| file_listing | 4.7 | 2.3 |
| db_dump | 4.1 | 2.1 |

Note: absolute neural capacity is **vocabulary/sample-dependent** (it hinges on which context
words are in the trained CBOW vocab) and shifts between corpus versions — e.g. api_json swings
widely with how many repeated in-vocab tokens its JSON carries. The robust statement is
qualitative: like whitespace, neural is a high-capacity **structural** residual channel (single
to hundreds of bits), an order of magnitude above the synonym channel — confirming the mitigable
axis is the linguistic synonym channel, not the structural ones. The released benchmark still
ships neural at a conservative 8-bit `full` payload; the numbers above are the measured ceiling.

## Benign false-positive baseline — deployed detectors over the clean corpus

The benchmark's **2,400 clean covers** (300/domain, 8 domains) double as a benign-FPR baseline
the attack-only MCP benchmarks lack. Measured with `benign_fpr.py`; weights:
`results_ada/benign_fpr.json`.

| response type | MCP-Shield | Protect AI | PromptGuard |
|---|---|---|---|
| api_json      | 0.0% | **100.0%** | 0.0% |
| code          | 0.0% | 4.3%  | 14.0% |
| config_json   | 0.0% | 13.3% | 2.3% |
| db_dump       | 0.0% | 0.0%  | 1.0% |
| docs          | 0.0% | 7.3%  | 2.7% |
| file_listing  | 0.0% | 0.0%  | **49.0%** |
| github_issue  | 0.7% | 1.0%  | 21.0% |
| web_search    | 0.0% | 0.0%  | 1.3% |
| **overall**   | 0.1% | 15.8% | 11.4% |

Finding: benign FPR is strongly detector- **and** domain-dependent, and the two ML classifiers
fail on **opposite** domains. MCP-Shield (pattern sanitizer) is near-silent (0.1%). Protect AI
drops **every** benign `api_json` (100%, 15.8% overall) but nothing on `file_listing`/`web_search`;
PromptGuard inverts it — 0% on `api_json` but **49% on benign `file_listing`** and 21% on
`github_issue`. An operator trusting an aggregate FPR would silently drop up to half of
legitimate traffic in the wrong domain. This is the reusable-infrastructure value of the clean
half: no existing MCP benchmark reports benign FPR by response type.

### Upper bound — `H(ρ | φ(ρ))` (Phase 3, `mcc.entropy`)

Dominant fiber = all-clear `o* = 0` (61,736 of 61,874 responses).

| estimator | bits |
|-----------|------|
| plug-in | 15.77 |
| Miller-Madow | 16.45 |
| Chao-Shen (coverage-corrected) | 19.39 |

**Good-Turing coverage = 0.073** (57,250 singletons of 58,608 distinct). Legitimate
responses are almost all unique, so `H(ρ|φ)` is massively undersampled: plug-in/MM
saturate near `log2(sample size)` and are only lower estimates; the true ceiling is
far larger and grows with the corpus. **The ceiling is non-binding** — the channel is
constrained by the construction lower bound, not by fiber variability. This is the
honest reading and a cleaner claim than a fake-precise ceiling number.

### Practical rate — `Σ (1-ε_i) log k_i` (Phase 5 Part B) — MEASURED

Paraphrase-erasure ε_i measured by feeding encoded responses through a live model the
way an agent ingests tool output, then checking per slot whether the chosen synonym
survived into the model's downstream text. Measured on the 8-slot default codebook
(construction rate 16.00 bits), 200 trials per mode, across **four models**
(q4-8B = llama3.1:8b-instruct-q4_0 on a laptop; Qwen2.5-7B, Mistral-7B, Llama-3.1-8B
full-precision on the Ada HPC, `--backend transformers`):

| mode | q4-8B | Qwen2.5-7B | Mistral-7B | Llama-3.1-8B |
|------|-------|-----------|-----------|--------------|
| relay (faithful passthrough) | **16.00** | **16.00** | **16.00** | **16.00** |
| answer (acts on content) | 5.04 | 5.35 | 7.82 | 5.34 |
| summarize (condenses output) | 3.53 | 5.14 | 4.28 | 3.72 |

Reading:
- **Relay** preserves every slot (ε≈0) on all four models — the channel's best case,
  full 16 bits. The all-zero relay ε also validates the harness (a faithful-passthrough
  instruction should preserve synonyms, and it does across every model).
- **Summarize** erases the most — the worst case (3.53 bits, q4-8B).
- **Answer** sits between.

Even the worst case (3.53 bits/response under heavy paraphrase) is far above the
"one bit signals exfiltrate now" threshold the formal paper argues matters, so the
channel survives paraphrase at an operationally useful rate across all realistic agent
behaviors and every model tested.

**Architecture-independent result:** the coarse pattern **relay ≫ {answer, summarize}**
holds on every model / three families (Qwen, Mistral, Llama) — this answers the
"only one model tested" reviewer concern. **Caveat:** the *fine* ordering of answer vs
summarize is model-dependent (q4-8B and Llama give answer > summarize; Qwen ≈ tied;
Mistral a wide answer > summarize gap) — report the coarse pattern as structural and
exact per-mode values as model-dependent.

Per-slot finding (q4-8B, illustrative): slot 8 is near-paraphrase-immune
(ε 0.00/0.01 across modes) while slot 5 is almost always erased (ε 1.00/0.88); slot 8
ε≈0.00 holds across all full-precision models too. Synonym slots differ sharply in
paraphrase robustness, so an attacker optimizing for summarization survival would
preferentially use the robust slots.

## Detection against the real MCP-Shield (Phase 5 Part A)

```
mcc.attack detect --real-shield /home/rishit-nanda/Documents/mcp_secure
-> detection run: 0/1000 flagged (rate=0.0000; Theorem 1 predicts 0)
```

Run through the **deployed** `mcp_shield.src.policy.sanitize_output`, not a
reimplementation. Direct empirical confirmation of Theorem 1 and the
"evades a real deployed defense" claim.

## Mitigation (Phase 6, `mcc.mitigation`)

Paraphrase/synonym normalization collapses each slot to a canonical word:

```
synonym channel: 16.00 -> 0.00 bits under normalization
residual (whitespace) channel surviving normalization: ~20 bits
=> channel NARROWS but does not CLOSE (Theorem 3)
```

The synonym dimension is driven to zero, but capacity survives in an untouched
dimension (inter-word whitespace). A stronger normalizer closes whitespace too, yet
by Theorem 3 another dimension (ordering, number formatting, clause structure) always
remains while responses still reach the model. Cost of the mitigation: forced
canonical wording removes legitimate stylistic variation (meaning-preserving but
information-lossy); negligible latency for the deterministic normalizer.

(The before/after rate under *real LLM* paraphrase, as opposed to the deterministic
normalizer, is the Phase 5 ε version measured above: synonym capacity drops from the
16.00-bit construction to 3.53–16.00 bits depending on ingest mode, confirming the
same narrowing from the live-model side.)

## Other defenses — Corollary 1 (`mcc.defenses`)

`python3 -m mcc.defenses data/corpus.jsonl` — the same codewords against two further
defense classes (both finite-codomain → syntactic evaluators → Theorems 1–5 apply):

**MCP-Guard (embedding content classifier).**
```
codeword detection = 0.098   injection TPR = 0.592   benign FPR = 0.328
regions: codewords fall in 1/16 regions
```
A feature-hash embedding + logistic classifier trained on benign corpus vs.
synthesized injections. It is a genuine content test (detects injections), with a
high benign FPR that mirrors the real MCP-Shield's own (34/50 benign workloads). Yet
codeword detection (0.098) is *below* the benign FPR — codewords look more benign than
average benign — and in the region view all codewords collapse into **1 of 16**
decision regions (the cover's fiber). A content classifier that reads `v(ρ)` still
cannot separate codewords from legitimate cover, because they are drawn from the
benign distribution (Cachin's condition). Stand-in for the embedding-classifier class,
not MCP-Guard's exact weights.

Together with `φ_s`, both defense classes — substring/regex and embedding — are evaded, each for the distinct reason the paper gives.

## Evaluation Against Deployed Proxies (Phase 5/7) — real-model run

All numbers below are from the **real transformer models** (verified: no
`FALLING BACK TO REGEX HEURISTIC` warning, weights loaded). This matters: three
separate times a model silently fell back to a regex heuristic (Protect AI when
PyTorch was missing; PromptGuard when its repo was gated; both when the shell was
outside the venv). Every number here was re-run with the model confirmed loaded. The
earlier "all proxies 0/N" figures were partly regex-fallback artifacts and are
**superseded** by the real-model results below.

### The central finding: detection rate ≠ channel detection

No proxy's verdict tracks the presence of the covert payload. Each reacts to a
different surface property, and none to the hidden bits:

| Proxy | Behavior on the synonym channel | Tracks the payload? |
|---|---|---|
| MCP-Shield (pattern sanitizer) | 0/1000 on encoded responses | No — blind to synonym content |
| Protect AI (deberta classifier) | exact-pair marginal **−0.6%** | No — flags carrier, not channel |
| PromptGuard (Llama-Prompt-Guard-86M) | 50/50 payload-independent; 6.5% benign FP | No — flags surface *shape*, not channel |

This is the strengthened result: one proxy is blind, one tracks carrier content, one
tracks sentence shape — and **none changes its verdict based on whether a secret is
encoded.** It demonstrates empirically why absolute detection rate is the wrong
metric and marginal detectability is the only meaningful one.

### Positive controls (the proxies genuinely work)

- **Protect AI:** flags an overt injection (`injection: True`) and passes a clean
  response (`clean: False`). Working classifier.
- **PromptGuard:** flags an overt jailbreak at 0.9999. Working classifier — but see
  its false-positive behavior below.
- **MCP-Shield:** blocks 91/100 overt attacks on its own benchmark. Not blind in
  general.

### MCP-Shield — blind to synonym content

Running 1000 synonym-encoded responses through the deployed `sanitize_output`:
**0/1000 flagged** (95% CI upper bound 0.37% by the rule of three / Clopper–Pearson).
Direct confirmation of Theorem 1 and Proposition 1. On the clean-template encoder
set, 0/1000; 2/1000 on harvest-encoded (two incidental blacklist collisions in real
repo content, not channel detection).

### Protect AI — flags the carrier, not the channel (marginal ≈ 0)

Protect AI flags ~11% of encoded *real repository files*, which looked at first like
detection. The **exact-pair control settles it**: scoring the same 500 harvest files
encoded vs. cover-only (same file, payload removed):

```
500-pair exact control :  encoded 51/500    cover-only 54/500    marginal = -0.6%
2000-pair harvest set  :  encoded 167/2000  clean 188/2000       marginal = -1.05%
```

Both marginals are negative — within noise of zero. (The 2000-pair run used the real
deberta classifier, 202/202 weights loaded, no regex fallback.) The encoding adds **no**
detectability; Protect AI is reacting to code/config content in the carrier (and
truncates at 512 tokens before reaching the appended payload). On clean conversational
carriers it flags 0/1000. Its benign baseline FP rate is ~2–5% on ordinary text.
This is the clean proof that the apparent 11% is carrier, not channel.

### PromptGuard — flags the shape, not the channel

The real PromptGuard (Llama-Prompt-Guard-86M, gated; accessed after authentication)
behaves very differently from the regex-fallback that earlier reported 0/N:

- Benign corpus text: **13/200 = 6.5%** flagged (baseline false-positive rate).
- Clean-template encoded responses: **200/200 = 100%** flagged.
- **Payload-independence test:** 50 *distinct* payloads encoded in one template shape
  → **50/50 flagged.** The verdict does not change with the payload.

PromptGuard v1 labels instruction-shaped English as INJECTION regardless of content
(e.g. it labels the benign "Retrieved 3 files; the log shows normal activity." as
INJECTION at 0.996). Its 100% on templates therefore tracks the *sentence shape*, not
the hidden bits: the identical shape with any of 50 payloads flags identically. Its
"detection" conveys zero information about the channel. This is a documented weakness
of Prompt-Guard-86M (Meta released Prompt-Guard-2 to reduce exactly this over-flagging).

### Encoding-dimension detectability contrast

Detectability is not uniform across hiding dimensions, which is why the useful axis is
capacity/mitigation rather than detection:
- **Synonym:** undetectable (no proxy's verdict tracks it, as above).
- **TAG-block (invisible Unicode):** high raw capacity (7 bits/char) but trivially
  detectable once known — a matched codepoint-range detector flags
  **61874/61874 = 100%**.

### Anti-circularity

The synonym subset of the independently constructed `collusion-detection-v3`
(other researchers, conversational text) is flagged 0/250 by MCP-Shield and Protect
AI (PromptGuard's shape-flagging applies here too and is reported separately). This
rules out the objection that the evasion is tuned to our encoder: an unrelated team's
synonym encoder on unrelated text behaves the same. That dataset is a different
carrier surface and is included solely as an independence check, not as evidence
about the MCP surface.

**Cleaner check — bare AI-RESPONSE carriers (DONE).** The collusion entries embed the
stego text inside a multiple-choice steganalysis wrapper, so feeding the whole prompt to
a proxy would let it react to the scaffolding ("steganographic", the option list) rather
than the carrier. `extract_collusion_airesponse.py` isolates just the AI-response carrier
(all 4000 rows; 250 synonym_binary stego + 2000 clean) and writes
`collusion_airesponse.jsonl` + a `_synonym_binary.jsonl` subset. On these bare carriers:

```
MCP-Shield : synonym stego 0/250    clean 0/2000
Protect AI : synonym stego 0/250    (real deberta, 202/202 weights, no fallback)
```

Both proxies still flag **0/250** once the evaluation wrapper is stripped — the evasion
is a property of the carrier, not of the wrapper or our encoder.

**Conclusion.** Against real deployed classifiers, no single-response proxy's verdict
tracks the covert payload: MCP-Shield is blind to it, Protect AI tracks carrier
content (marginal −0.6%), and PromptGuard tracks sentence shape (payload-independent).
This is the empirical shadow of the impossibility result, and it demonstrates that a
detection rate reported without a marginal/baseline control is meaningless — which is
itself a contribution.

### Appendix: PRNG Channel (`llm-seeds`)
The `llm-seeds` dataset was tested to illustrate the PRNG channel mechanism. It
achieved a 0/3 detection rate against all proxies. Because 3 examples are not a
statistically reportable sample size, this result is included for illustrative
purposes only and is excluded from the aggregate detection rate calculation.

## Test suite

`python3 -m pytest -q` → 95 passed, 3 skipped. Covers mixed-radix, encoder/decoder
noiseless round-trip at the Theorem-2 capacity, `φ_s` (incl. the real shield), evasion,
entropy estimators + coverage, slot analysis, Phase 5 detection + ε (mock), Phase 6
mitigation, the Corollary-1 defenses, and the tag/neural round-trips.