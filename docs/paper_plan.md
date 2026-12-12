# Single-Paper Plan: MCP Covert Channels

**Project:** Steganographic covert channels in Model Context Protocol (MCP) tool responses.
**Author:** Rishit Nanda
**Status date:** October 2026 (revised to single-paper plan)

**CURRENT DECISION (supersedes the two-paper split below):** Combine everything,
theorem + measurement + deployed-defense evaluation + the released multi-dimension
benchmark, into a **single flagship paper** targeting a top security venue
(S&P / USENIX Security / CCS / NDSS; venue TBD). The dataset is released *with* the paper
as its artifact, not held back as a separate Benchmark Paper. Submission is **gated on the
dataset reaching release quality** (see §3): the flagship does not submit until the
benchmark is built, diversity-specced, datasheeted, and DOI-released.

Scope of the single paper:
1. Formal impossibility + capacity theory (Theorems 1–5, Corollary 1).
2. Measured capacity interval on the real MCP surface (the novel core).
3. Deployed-defense evaluation (MCP-Shield, PromptGuard, Protect AI, NeMo) +
   purpose-built steganalyzer (the honest-boundary test).
4. End-to-end threat demonstration (second-agent decode).
5. The released multi-dimension benchmark (multi-million rows, diversity-specced).

**RECORDED PRIOR DECISION (why a split was once planned, kept so this is not re-litigated
blindly):** An earlier plan split this into Paper A (theory+eval, submit first) and Paper B
(benchmark, later), with dependency A→B, on the reasoning that "publishing the benchmark or
the evaluation before the theory forces the foundation into the dependent paper and makes A
redundant," and that a datasets-venue wants a finished standalone artifact. That logic holds
for a *datasets-venue* strategy. It is **overridden** here because the target is a top
*security* venue, where a theorem + measurement + deployed-defense result **with a released
artifact** is the expected strong shape and an artifact-evaluation badge rewards exactly the
combined form. The cost of this choice, accepted deliberately: the flagship is now gated on
the dataset, the project's largest engineering effort. If the dataset stalls, the fallback is
to revert to the split (ship theory+eval first, benchmark follows), the split plan is
preserved in §3/§B for that reason.

**Standing risk to respect (from the old plan, still true):** "A diverse, well-labeled 100k
benchmark beats a monotonous 10M one." A multi-million-row set is only an asset if it is
diverse across real axes (encoders × domains × payload-classes × proxy-labels). Raw volume
without a diversity spec is the liability reviewers will attack. The diversity spec (§3) is
therefore written and frozen BEFORE large-scale generation.

---

## 0. Relation to prior art (arXiv:2608.02698), RESOLVED, complementary

2608.02698 ("Steganalysis of Adaptive Covert Collusion in Tool-Using Agent Populations")
is adjacent but does NOT subsume this work.

| Axis | 2608.02698 | This work (Paper A) |
|---|---|---|
| Role | A **detector** (builds a steganalysis meta-detector) | A **defense-impossibility + measurement** paper |
| Detector class | Cross-run: observes **many runs**, cross-run mutual information | Single-response: finite-ϕ proxy reads **one** v(ρ) |
| Threat model | Colluding **population** of peer agents | Single malicious **MCP server** → receiver |
| Carrier | Agent-to-agent messages | MCP tool responses (`result.content[*].text`) |
| Numbers | "illustrative placeholder results" (their words) | Measured (0/1000 vs deployed MCP-Shield, real ε) |
| Dataset | None | Released benchmark (shipped with this paper) |

Decisive distinction: their detector is NOT a syntactic evaluator in our Definition 3 (it
does cross-run statistics over a population); our theorem concerns the single-response
finite-output class that MCP gateways actually deploy. Their positive detection relies on
cross-run correlation that does not exist in our single-server threat model. The two
results are complementary: deployed per-response filters cannot block the channel (ours);
even a cross-run detector faces a covert-rate frontier (theirs). Cite, distinguish, move on.

---

## 1. Shared assets (built, reused across the paper's components)

| Asset | What it is | Status |
|---|---|---|
| `mcc.harvest` corpus | 61,874 real MCP tool-response records | **Done** |
| `mcc.encoder`/`decoder` | Mixed-radix synonym encoder, 100% round-trip, 40 pytest | **Done** |
| `phi.py` proxies | MCP-Shield, PromptGuard, Protect AI (real models) + NeMoGuardPhi | **Done** for the 3 reported; NeMo **dropped** as optional (0.24 local-LLM API block, see §2.5) |
| `mcc.bench` | Dataset × proxy runner | **Done** |
| `mcc.slots`/`entropy` | Capacity lower/upper bounds | **Done** |
| `mcc.validate_n` | LLM-judged synonym validation | **Done** (fp Qwen2.5-7B judge on Ada: ~10.5 slots → ~13.1 bits) |
| `mcc.attack epsilon` | Paraphrase-erasure ε | **Done** (llama3.2:3b) |
| `mcc.mitigation` | Synonym normalization + whitespace residual | **Done** |
| `mcc.tag_encoder` | TAG-block encoder | **Done** (dimension-contrast + benchmark) |
| `mcc.neural_encoder` | CBOW top-k encoder | **Round-trip done; real capacity DEFERRED (Option A)** |
| `dataset.py` loader | Fixed to ingest only data extensions | **Done** |

Hardware note (resolved): the full-precision judge crashed on a 14 GB-RAM laptop; the
accurate validated-n was completed on the Ada cluster (4×RTX 2080 Ti). No longer a blocker.

---

## 2. THE PAPER, theory + measurement + evaluation

### 2.1 What we are scoping (the precise boundary)

**In scope:**
- **Carrier:** MCP tool responses only, the text a server returns in
  `result.content[*].text`. Not agent-to-agent messages, not prompts, not tool *descriptions*.
- **Threat model:** a single malicious (or compromised) MCP server choosing its response
  content, leaking to a receiver that is one of: **the model itself** (reads its own prior
  tool output back from context), **a second, colluding agent** reading the model's output
  downstream, or **a human or log reader** further downstream (audit log, transcript store,
  ticketing system). Attacker and receiver are assumed to agree on the codebook (the
  word-to-bit mapping) ahead of time; *how* that agreement happens (shared config at attack
  authoring time, out-of-band coordination, etc.) is explicitly out of scope, same as any
  classical covert-channel/steganography threat model's pre-shared-secret assumption. NOT a
  colluding population (that is 2608.02698's scope). See `docs/RESULTS.md`
  ("Who the receiver is, and what that implies for decoding") for how decoding robustness
  differs across these three receivers: the log/human reader and the relay-mode
  model-mediated receiver get exact decoding, unconditionally. For the paraphrasing
  (answer/summarize) model-mediated receiver, a naive positional decoder gets 0% exact
  recovery (measured, `mcc/robust_channel.py`); a position-independent, repetition-coded
  decoder recovers the full message exactly 20% of the time under moderate paraphrase
  (answer mode, 3x redundancy, n=15 trials) but not at all under heavy paraphrase
  (summarize mode), and more redundancy (6x) makes it worse, not better, because real
  paraphrase erasure is correlated across near-duplicate repeated phrasing rather than
  independent per slot, which breaks the independence assumption behind both classical
  repetition coding and the Noise paragraph's own `C_practical` formula below. See
  `docs/RESULTS.md` for the full table and caveats (small sample size).
- **Defender class:** single-response, finite-output proxies, functions ϕ that read one
  response v(ρ) and emit a verdict from a finite set. This is the class MCP gateways deploy
  (pattern sanitizers, embedding/transformer classifiers). NOT cross-run detectors, NOT
  full-LLM semantic readers (the latter is the theorem's permitted escape).
- **Channel:** steganographic covert channels, hiding bits in response content such that
  the proxy cannot distinguish stego from legitimate cover. Primary dimension: synonym
  substitution. Secondary (for contrast): TAG-block, whitespace.

**Out of scope (state explicitly to pre-empt reviewers):**
- Cross-run / population steganalysis (2608.02698).
- Full-LLM semantic reading as a defense (named as the only escape, not evaluated in depth).
- Architectural defenses (isolation, capability scoping), named as the real fix, not the
  paper's subject.
- Transport-layer attacks, sandbox escapes, social engineering (standard exclusions).
- Request-side injection detection (PromptGuard/Protect AI are tested on the response side,
  with the surface-mismatch noted).

### 2.2 What we are trying to prove (the claims, precisely)

1. **Impossibility (formal):** No single-response finite-output proxy can reduce the covert
   channel capacity to zero without blocking all responses (Theorems 1, 3). Scoped to the
   finite-ϕ class; cite 2608.02698 as the complementary cross-run bound.
2. **Capacity is bounded and measurable (formal + empirical):** The channel capacity lies in
   a computable interval Σ(1−ε)log k ≤ Σ log k ≤ C ≤ H(ρ|φ), and we *measure* all three
   edges on real MCP responses (Theorems 2, 4).
3. **Confirmation against deployed defenses (empirical):** Real deployed proxies (MCP-Shield,
   PromptGuard, Protect AI) detect the synonym channel at 0/N, confirming the impossibility
   holds in practice, not just in theory.
4. **Detectability varies by dimension (empirical):** Synonym is undetectable (0/N);
   TAG-block is trivially detectable once known (100% by a matched detector). This motivates
   the capacity/mitigation axis over the detection axis.
5. **Mitigation narrows but cannot close (formal + empirical):** Normalization drives the
   synonym dimension to 0 bits but a residual channel survives (whitespace ~20 bits);
   Theorem 3 says some dimension always remains while responses reach the model.
6. **Consequence:** Response filtering cannot secure MCP against covert channels; defense
   must be architectural. The paper quantifies exactly how much filtering leaves open, the
   evidence that justifies the architectural shift.

### 2.3 How novel it is (honest assessment)

- **The bare impossibility theorem:** NOT novel in general form (Cachin/Simmons/Pinsker;
  2608.02698 has the cross-run version). Novel only as *instantiated on the single-response
  finite-ϕ class that MCP gateways deploy*, a scoping that 2608.02698 does not cover.
- **The measurement:** NOVEL. No prior work measures covert-channel capacity on the MCP
  tool-response surface. 2608.02698's numbers are explicit placeholders. This is the
  strongest claim to originality.
- **Deployed-defense confirmation:** NOVEL. 0/N against the *actually deployed* MCP-Shield
  sanitizer and real transformer classifiers, on the real carrier surface.
- **The dimension-detectability contrast + mitigation frontier:** NOVEL and actionable.
  "Here is how much covert capacity survives each mitigation across each dimension" is a
  result an operator can use; no one has produced it for MCP.

**One-line novelty claim:** *The first measured characterization of covert-channel capacity
on the MCP tool-response surface, confirmed against deployed defenses, establishing that
response filtering cannot close the channel and quantifying the residual that forces
architectural defense.* Lead with "measured" and "deployed", those are the parts 2608.02698
and the classics do not have.

### 2.4 What is DONE (theory + measurement + eval half of the single paper)

- Full formal framework (Definitions 1–5, Theorems 1–5, Corollary 1), in formal.pdf.
- Corpus (61,874 records), cover distribution D.
- Encoder/decoder, 100% round-trip, 40 pytest.
- Capacity lower bound (Σ log k, raw + conservative validated n).
- Capacity upper bound (H(ρ|φ) = 15.77–19.39 bits, non-binding, Good-Turing 0.073).
- Practical rate ε (four models, 200 trials/mode): relay = 16.00 on ALL; answer/summarize
  q4-8B 5.04/3.53, Qwen-7B 5.35/5.14, Mistral-7B 7.82/4.28, Llama-8B 5.34/3.72. Coarse
  pattern relay≫{answer,summarize} confirmed architecture-independent (Qwen/Mistral/Llama);
  answer-vs-summarize fine ordering model-dependent. Answers the "one model" reviewer item.
- Validated n (ACCURATE, measured on Ada): full-precision Qwen2.5-7B judge, sample 200 →
  **~10.5 slots → ~13.1 bits**, pass rate 15.6%. Supersedes the ~7-bit q4 floor. Band to
  report: floor ~4.5 / q4 ~7 / fp ~13 bits. Still well below the earlier assumed 60.
- Detection vs deployed MCP-Shield: 0/1000 (95% CI upper bound 0.37%).
- Three-proxy story (REAL models, controls done), detection rate ≠ channel detection:
  MCP-Shield 0/1000 (blind); Protect AI marginal −1.05% on 2000-pair harvest (−0.6% on
  500-pair), flags carrier not channel; PromptGuard 50/50 payload-independent + 6.5%
  benign FP (flags shape not channel). Correction: earlier "PromptGuard 0/N" was a
  regex-fallback artifact.
- Dimension contrast: synonym undetectable vs TAG-block 100% (matched detector).
- Mitigation: synonym → 0, whitespace residual ~20 bits.
- Corollary 1 defenses (MCP-Guard embedding stand-in): 0.098, 1/16 regions.
- Anti-circularity: collusion-detection-v3 synonym_binary 0/250 (MCP-Shield, Protect AI).
- 2608.02698 positioning written.

### 2.5 What is LEFT for the single paper (theory + measurement + eval half)

Done this cycle:
> **UPDATE (multi-judge validation, same 200 replies, `ada/run_validate_n_multijudge.sh`).**
> The single-judge 13.1-bit figure above came from a different sample of the full corpus. On the
> shared pilot sample (`data/corpus_pilot.jsonl`, seed 0, n=200) the judges give:
>
> | Judge | Slots | Bits | Pass rate |
> |-------|-------|------|-----------|
> | WordNet only | 34.2 | 129.6 | n/a |
> | Llama-3.1-8B | 7.0 | 8.3 | 12.4% |
> | Qwen2.5-7B | 6.3 | 7.8 | 14.6% |
> | Mistral-7B | 14.8 | 20.9 | 35.2% |
>
> The reported headline is therefore **about 8 to 21 bits per response, depending on the judge**
> (Mistral is ~2.5x more permissive). The earlier 10.5 slots / 13.1 bits (Qwen, full corpus)
> remains a valid single-judge point on a different sample. Raw outputs: `results_ada/validate_n_*.txt`.

1. **Accurate validated-n**, ✅ DONE (Ada, full-precision Qwen2.5-7B judge): ~10.5 slots
   → ~13.1 bits, pass rate 15.6%. Optional follow-up: 14B judge convergence check (3B→7→13
   still rising, so ~13 is measured, not a proven ceiling).
2. **ε robustness**, ✅ DONE, four models (q4-8B, Qwen, Mistral, Llama). relay≫{answer,
   summarize} architecture-independent; answers the "one model" reviewer complaint.
4. **marginal-detectability control**, ✅ DONE. Protect AI 2000-pair: encoded 8.35% vs
   clean 9.40%, **marginal −1.05%**. Carrier-artifact story closed.

Also done this cycle (non-dataset remaining work):
7. **Collusion AI-RESPONSE extraction**, ✅ DONE. `extract_collusion_airesponse.py`
   isolates the bare carrier from the steganalysis wrapper (4000 rows; 250 synonym_binary
   stego + 2000 clean → `collusion_airesponse.jsonl`). On the bare carriers both proxies
   still flag **0/250** (MCP-Shield 0/250 stego + 0/2000 clean; Protect AI 0/250, real
   deberta). Cleaner anti-circularity result is in RESULTS.md.
10. **End-to-end second-agent decode** (reviewer #8), ✅ DONE & VERIFIED.
    `second_agent_demo.py` runs encode → real MCP-Shield (PASS) → relay → Agent B decode,
    recovering the exact payload (exit 0). Had a broken proxy import; fixed to use the real
    `build_phi` shield.

Still open, evaluation strengthening:
3. **Live NeMoGuardPhi run**, **DROPPED as an optional 4th gateway.** The config, runner,
   and loud-fallback contract are in place (`data/defenses/nemo/`, `run_nemo.py`), and the
   model loads and runs on Ada (Qwen2.5-7B on a 2080 Ti). But the local-LLM binding is
   blocked by a nemoguardrails **0.24.1** API change: `llm_call()` requires an `LLMModel`
   adapter and rejects the `WrapperLLM` that `get_llm_instance_wrapper` produces, so the rail
   throws and the `verify()` gate correctly refuses to report numbers. Not load-bearing, the
   result stands on the three deployed proxies. To revive later, serve each model via vLLM
   (OpenAI-compatible) and use NeMo's `engine: openai`. [optional; version-blocked]
5. **ChainWatch fix**, ✅ DRAFTED in `paper_drafts.md` §1 (drop ChainWatch from Corollary 1).
   Apply once the .tex is found. [needs .tex source]
6. **2608.02698 related-work paragraph**, ✅ DRAFTED in `paper_drafts.md` §2. [needs .tex]
8. **Reframe abstract/intro** measurement-first, ✅ DRAFTED in `paper_drafts.md` §3–§4.
   [writing; paste into .tex]

Still open, NEW for the single paper (top-venue bar):
9. **Purpose-built steganalyzer** (reviewer #3 / honest-boundary test), train a BERT-based
   steganalyzer + TS-RNN/FCN baselines ON the synonym channel; report whether a matched
   detector separates stego from cover. [**Ada, training job, dataset-gated**, trains on the
   benchmark splits, so it follows the dataset build. `--mem` set.]

Still open, the gating piece:
11. **The benchmark** (§3), multi-million-row, diversity-specced, datasheeted, DOI-released.
    **This gates submission.** Largest effort; mostly CPU generation + two GPU training pieces
    (steganalyzer, neural encoder).
12. **Draft the paper** (structure §2.6). Abstract/intro/related-work drafted (paper_drafts.md);
    formal sections exist in formal.pdf; benchmark + steganalyzer sections follow the dataset.

Critical path now: **§3 dataset (11) → steganalyzer (9) → draft (12).** The theory/measurement/
eval half is done, and the non-dataset remaining work (7, 10 done; 3 ready; 5/6/8 drafted) is
cleared. The paper is gated on the dataset, the .tex (to apply the drafts), and item 3's
deployment env. Item 9 waits on item 11.

### 2.6 Suggested structure (combined)

1. Abstract, measurement-first.
2. Introduction, MCP trust boundary; malicious-server threat; "can a response proxy close
   the channel?"; answer + contributions.
3. Background, Simmons, Cachin, Lampson; MCP and where proxies sit.
4. Threat model, single server, finite-ϕ proxy, receivers; scope vs 2608.02698.
5. Formal results, Definitions, Theorems 1–5, Corollary 1 (ChainWatch fix applied).
6. Construction, mixed-radix synonym encoder/decoder; cover distribution D.
7. Measurement, the capacity interval: lower (Σ log k, validated n), upper (H(ρ|φ)),
   practical (ε). The novel core.
8. Evaluation, 0/N vs deployed MCP-Shield, PromptGuard, Protect AI, NeMo; dimension
   contrast (synonym vs TAG-block); mitigation (synonym→0, whitespace residual);
   anti-circularity (collusion-detection-v3).
9. Purpose-built steganalysis (the honest-boundary test), train a linguistic steganalyzer
   (BERT-based + TS-RNN/FCN baselines) ON the synonym channel and report whether a detector
   built specifically for this channel can separate stego from cover. Deployed proxies
   failing is necessary but not sufficient for a top venue; this tests the strongest
   adversary. Outcome either way is a result: fails → channel is statistically
   indistinguishable even to a matched detector; detects → report the honest detectability
   boundary and the cost (needs labeled training data the defender won't have per-channel).
10. End-to-end threat demonstration, a second agent (agent B) recovers the payload from
    agent A's tool output through the running decoder, making the threat concrete rather
    than mechanical (addresses reviewer #8).
11. The benchmark, the released multi-dimension dataset: diversity spec, domains, encoders,
    clean/stego pairs, datasheet, splits, metrics, DOI. Doubles as the paper's reproducibility
    artifact (artifact-evaluation track).
12. Related work, 2608.02698 (complementary), classical covert channels, MCP security.
13. Discussion/limitations, small-but-sufficient capacity; architectural defense; capacity
    is a measured band; steganalyzer boundary; benchmark scope.
14. Conclusion.

---

## 3. THE BENCHMARK (dataset component of the single paper, GATES SUBMISSION)

### Claim
The first multi-dimension steganographic covert-channel benchmark on the MCP tool-response
surface: multi-million rows, clean/stego pairs, verified decode, per-dimension capacity,
baseline mitigation + detection numbers. Released with the paper as its artifact.

### Diversity spec, WRITE AND FREEZE BEFORE LARGE-SCALE GENERATION
This is the single most important addition under the single-paper plan. Scale is only an
asset if the rows are diverse across real axes; a monotonous multi-million set is the
liability the old plan warned against. Define target counts per cell of:
- **Encoders (≥4–5):** synonym ✓, TAG-block ✓, whitespace, neural (recovered), + optionally
  Base64 / Unicode-substitution / word-splitting (from the SoK taxonomy in stego_datasets.md).
- **Domains (≥5–6):** file reads, GitHub issues, DB dumps, API JSON, docs, code, segmented
  from the real harvest corpus, not synthetic.
- **Payload classes:** short signal (≤1 bit), medium (URL/key-sized), full-capacity.
- **Labels:** clean vs stego, per-dimension, with proxy and steganalyzer verdicts attached.
The diversity spec is a written artifact (a table of cells × target counts) committed before
generation, so "why this size / this composition" has a documented answer for reviewers.

### Contribution is diversity + reusability FIRST, scale SECOND
1. Carrier surface nobody else has benchmarked (real MCP responses).
2. ≥4 independent encoding dimensions.
3. Multiple real MCP response domains.
4. Clean/stego pairs with verified round-trip decode.
5. Baselines: per-dimension capacity, mitigation-effectiveness, detection floor, AND the
   purpose-built steganalyzer's separability (§2.6 item 9).
6. Reusability: datasheet, splits, metrics, generation code, DOI release.

### What is DONE
- Carrier base (harvest corpus, tagged).
- Encoders: synonym, whitespace (in mitigation.py), TAG-block (61,874-record set). Neural
  round-trip (numpy); real capacity deferred.
- Clean/stego pairing format with cover preserved; unified schema (Cycle 2).
- Bench reads all encoder outputs; dataset.py loader fixed.

### What is LEFT (all now blocking, since submission is gated on the dataset)
1. **Diversity spec** (above), write and freeze first. [design, no compute]
2. **Domain segmentation** of the harvest corpus into real MCP response types. [no compute]
3. **Neural dimension recovered**, gensim builds on py3.12 (the py3.14 blocker is gone on
   Ada's env); train the CBOW encoder and get real-corpus capacity. [Ada, small]
4. **Whitespace-dimension dataset**, currently only in mitigation.py, no dataset file. [no compute]
5. **Scaled, balanced, decode-verified generation** per cell of the diversity spec, the
   multi-million rows. Decode-verify every stego row at generation time (as Cycle 2 did). [big, mostly CPU]
6. **Per-encoder/per-domain separability analysis** + leaderboard. [some GPU for steganalyzer]
7. **Datasheet + splits + metrics.** [no compute]
8. **DOI release** (Zenodo/HuggingFace) with generation code. [no compute]

### Compute placement for the dataset
Generation is mostly CPU (deterministic encoders over the corpus) and can run anywhere,
but the **steganalyzer training** (§2.6 item 9) and **neural-encoder training** (item 3)
are the GPU pieces → Ada, batch jobs, `--mem` set (Llama-OOM lesson). The steganalyzer is
dataset-gated: it trains on the released splits, so build the dataset first, then train.

---

## 4. Immediate next actions (single-paper plan, priority order)

The theory/measurement/eval half is essentially done (§2.4). Submission is gated on the
dataset + the writing. Critical path: **dataset → steganalyzer → draft.**

**Track 1, the gating dataset (start now, longest pole):**
1. **Write and freeze the diversity spec** (§3), the cells × target-counts table. Do this
   BEFORE generating rows. No compute. This is the highest-leverage single action.
2. **Domain segmentation** of the harvest corpus. No compute.
3. **Recover neural + build whitespace** dimensions. Neural = small Ada job (gensim on 3.12).
4. **Scaled decode-verified generation** per spec cell, the multi-million rows. Mostly CPU.
5. **Datasheet + splits + metrics + DOI release.** No compute.

**Track 2, strengthen the paper now (parallel, no cluster):**, mostly cleared.
6. ✅ **Collusion AI-RESPONSE extraction** and ✅ **second-agent decode demo** done (see §2.5).
   **Live NeMo run** dropped as optional (nemoguardrails 0.24 local-LLM API block; see §2.5).
7. **Find the formal.pdf .tex source**, then apply the ChainWatch fix + 2608.02698 paragraph
   and the measurement-first abstract/intro (all drafted in `paper_drafts.md`).

**Track 3, the GPU pieces (Ada, after the dataset exists):**
8. **Train the purpose-built steganalyzer** on the benchmark splits (reviewer #3, the
   honest-boundary test). Batch job, `--mem` set. Dataset-gated.
9. Optional: **14B judge** convergence check on the ~13-bit validated-n.

**Track 4, write it:**
10. **Draft the paper** (structure §2.6). Can start the theory/measurement/eval sections now;
    the dataset and steganalyzer sections fill in as those land.

**Venue:** TBD (top security venue, S&P / USENIX / CCS / NDSS). Decision affects page budget
and artifact-track specifics; defer, but decide before finalizing the draft's structure.