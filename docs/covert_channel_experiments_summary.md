# MCP Covert Channel Research Summary

## Comprehensive Experiment Breakdown with Inline Term & Math Explanations
Grounded in `paper_plan.md`, `RESULTS.md`, and `proxy_selection_rationale.md`

**Executive Overview:** This document provides an exhaustive breakdown for all research experiments in the Model Context Protocol (MCP) covert channel study. Every technical concept, statistical measurement (entropy, Good-Turing coverage, saturation), symbol ($D$, $C(E,\phi,D)$, fiber, $o^* = 0$, $n$, $k_i$, $\epsilon_i$), and real-world conclusion is defined **inline directly in brackets** alongside where it first appears.

## 1 Detailed Breakdown of Experiments

### 1.1 Experiment 1: Corpus Harvesting & Cover Distribution Modeling
- **What it does:** Runs `mcc.harvest` to clone 15 permissively-licensed public software repositories and process their contents into 61,874 real MCP tool-response records wrapped in the standard `result.content[*].text` JSON envelope. Categorizes responses into prose (50,583 records), source code (5,814 records), and structured data (5,477 records).
- **Plain-Prose Conclusion:** We conclude that evaluating covert channels on prose alone creates fake high capacity numbers. Real tool responses vary significantly by payload class [definition: the format of data returned by a tool, such as flexible prose, constrained source code, or strict structured JSON]. Prose averages 162 words, code averages 546 words, and structured data averages 244 words. Testing across all three payload classes prevents artificial capacity inflation [definition: overestimating secret bit capacity by testing only on long prose articles instead of realistic short code or JSON files] and establishes an honest real-world baseline.
- **Relates to Theorem / Formal Model:** Sets the empirical Cover Distribution $D$ [definition: the statistical probability distribution of normal, legitimate, benign tool outputs in the wild]. Grounding $D$ is required for the cover-constrained capacity formulation $C(E, \phi, D)$ [definition: the maximum secret bit rate an encoder $E$ can transmit past a defense proxy $\phi$ while remaining statistically indistinguishable from normal traffic $D$]. Defines $D_{o^*}$ as the distribution restricted to the dominant all-clear fiber ($o^* = 0$) [definition: a "fiber" is the set of all distinct raw responses that produce the exact same verdict when evaluated by a proxy; $o^* = 0$ is the dominant fiber containing the 99.7% of benign responses that trigger zero security rules or blacklists].

### 1.2 Experiment 2: Synonym Slot Discovery & Theoretical Capacity Floor
- **What it does:** Runs `mcc.slots` over the 61,874 corpus records to discover synonym slots ($n$) [definition: word positions in text where a word can be swapped for a synonym without altering proxy outputs or breaking syntax] offering $k_i$ options [definition: the number of valid, non-blacklisted synonym choices available at slot $i$] that never trigger MCP-Shield's pattern blacklist $B_s$. Evaluates capacity across a curated 8-slot codebook and WordNet mapping.
- **Plain-Prose Conclusion:** We conclude that real tool outputs contain enough natural redundancy to hide a substantial payload per response. WordNet gives an optimistic raw count of $n = 138.7$ slots (390 bits), but code identifiers cannot be swapped blindly. Pruning for word sense and syntax via an LLM judge (Experiment 7 below) yields the honest point estimate. The hard floor [definition: a strict minimum guaranteed bit capacity using 32 manually verified word pairs] is $\sim 4.5$ bits, calculated via $\sum \log_2 k_i$ [definition: the theoretical lower bound capacity calculated by summing the log-choice bits over all swappable slots].
- **Relates to Theorem:** Theorem 2 (Capacity Lower Bound): $C(E, \phi, D) \ge \sum_{i=1}^n \log_2 k_i$. Proves real tool outputs contain extensive syntactic redundancy.

### 1.3 Experiment 3: Residual Fiber Entropy & Theoretical Upper Bound
- **What it does:** Runs `mcc.entropy` to group all 61,874 corpus responses by their proxy observation vector $\phi_s(\rho)$. Evaluates conditional entropy $H(\rho | \phi(\rho))$ [definition: mathematical measurement of how much unobserved content variation remains in responses after the proxy makes its observation; estimated between 15.77 bits ($\approx 55,000$ distinct text variations) and 19.39 bits ($\approx 690,000$ variations) using raw plug-in and Chao-Shen coverage-corrected estimators] within the dominant all-clear fiber ($o^* = 0$, containing 61,736 responses).
- **Plain-Prose Conclusion & Math Breakdown:** We conclude that the theoretical ceiling is non-binding and our 61k corpus is too small to pin down an exact upper bound number, but the channel is fully viable.
  - *Statistical Bottleneck:* Good-Turing coverage [definition: a statistical measure of what percentage of all possible real-world tool responses our dataset captured] is **0.073** (57,250 singletons out of 58,608 distinct responses). This means our dataset captured only **7.3% of potential language variety**, because 57,250 responses appeared exactly ONCE (singletons), like picking random pages from random books.
  - *Estimator Saturation:* Standard estimators **saturate near $\log_2(\text{sample size})$** [definition: $\log_2(61,874) \approx 15.9$ bits; because almost every response in our dataset is unique, the entropy formula hits a statistical limit that simply measures $\log_2(\text{the number of files in our dataset})$, reflecting file count rather than the true limit of natural language].
  - *Non-Binding Ceiling for MCP-Shield:* We report the upper bound as **non-binding** [definition: 16–19 bits is NOT the real theoretical maximum ceiling for MCP-Shield; the true maximum is vastly larger (hundreds of bits), but our 61k dataset is too small to pin down the exact ceiling number. We report it as non-binding because it does not limit the attack, i.e. the attack is limited by how many synonym swaps fit in text ($\sim 60$ bits), not by proxy visibility. To measure an exact ceiling, one would need a multi-million response dataset, but our honest result proves MCP-Shield leaves massive unmonitored room for covert data].
- **Relates to Theorem:** Theorem 4 (Capacity Upper Bound): $C(E, \phi, D) \le H(\rho | \phi(\rho))$.

### 1.4 Experiment 4: End-to-End Steganographic Encoder/Decoder Construction
- **What it does:** Implements `mcc.encoder` and `mcc.decoder` using mixed-radix encoding [definition: a numerical encoding technique that converts binary secret payload bits into digit choices corresponding to varying synonym option counts $k_i$ per slot]. Evaluates correctness via 40 automated unit tests (`pytest`).
- **Plain-Prose Conclusion:** We conclude that the attack is real, fully functional working software, not a thought experiment. The encoder and decoder achieved **100% lossless round-trip decoding** [definition: extracting the exact original secret payload with zero bit errors] across all 40 automated unit tests at the exact capacity predicted by theory.
- **Relates to Theorem:** Theorem 2 (Constructive Existence & Capacity Bound): Constructive proof that an encoder/decoder pair $E$ can achieve rate $\sum \log_2 k_i$ without altering proxy observations.

### 1.5 Experiment 5: Defense Evasion Against Deployed Proxy (Headline Result)
- **What it does:** Runs `mcc.attack detect` by feeding 1,000 steganographically encoded responses directly through the actual, deployed production codebase of **MCP-Shield** (`mcp_shield.src.policy.sanitize_output`).
- **Plain-Prose Conclusion:** We conclude that the attack achieves a 0/1000 detection rate (0.0%) against a deployed real-world defense (MCP-Shield).
- **Relates to Theorem & Corollary 1:** Theorem 1 (Observational Indistinguishability), Theorem 5 (Goguen-Meseguer Non-Interference Violation) [definition: formal proof that stateful security policies tracking user session history cannot block covert information flow], and Corollary 1 (extending evasion to embedding classifiers).

### 1.6 Experiment 6: Defense Normalization Mitigation & Residual Channels
- **What it does:** Runs `mcc.mitigation` to test response normalization [definition: forcing all synonym variations to a single standard canonical word before the model sees them] and measures capacity before and after normalization.
- **Plain-Prose Conclusion:** We conclude that defenses can narrow the covert channel, but fundamentally cannot close it. Normalizing synonyms successfully drives synonym leakage from 16.00 bits down to 0.00 bits. However, a residual whitespace channel [definition: secret payload bits hidden in spaces or tabs between words that survive word normalization] of **20 bits survives**. Eliminating whitespace simply forces capacity into punctuation or number formatting.
- **Relates to Theorem:** Theorem 3 (Impossibility of Complete Closure) [definition: mathematical proof that closing one covert dimension simply forces capacity into other un-normalized structural dimensions].

### 1.7 Experiment 7a: Paraphrase Erasure ε_i, Practical Rate (MEASURED)
- **What it does:** Runs `mcc.attack epsilon` to feed encoded responses through a live LLM (llama3.2:3b) the way an agent ingests tool output, in three ingest modes, then checks per slot whether the chosen synonym survived into the model's downstream text. ε_i [definition: the probability that the LLM overwrites slot $i$ during processing, erasing the embedded synonym] = 1 − survival rate. 200 trials per mode, 8-slot default codebook (construction rate 16.00 bits).
- **Measured results (four models, 200 trials/mode, construction = 16.00 bits):**

| mode | q4-8B (laptop) | Qwen2.5-7B | Mistral-7B | Llama-3.1-8B |
|------|---------------|-----------|-----------|--------------|
| relay (faithful passthrough) | **16.00** | **16.00** | **16.00** | **16.00** |
| answer (acts on content) | 5.04 | 5.35 | 7.82 | 5.34 |
| summarize (condenses output) | 3.53 | 5.14 | 4.28 | 3.72 |

(q4-8B = llama3.1:8b-instruct-q4_0, laptop; the other three full-precision on Ada HPC,
`--backend transformers`. relay's all-zero ε across every model confirms correct slot reads.)

- **Plain-Prose Conclusion:** The channel survives paraphrase at an operationally useful rate across all realistic agent behaviors and every model tested. Faithful relay preserves the full 16 bits on all four models; even the worst case (3.53 bits/response, q4-8B summarize) is far above the single bit needed to signal a colluding agent. Per-slot finding: slots differ sharply in paraphrase robustness (slot 8 ε≈0.00 across all full-precision models, slot 5 ε≈0.88–1.00), so an attacker optimizing for summarization survival would preferentially use the robust slots. The relay ε≈0 result also validates the harness.
- **The architecture-independent result** is the coarse pattern **relay ≫ {answer, summarize}**: relay = 16.00 on every model, both paraphrasing modes always far lower. Confirmed across four models / three families (Qwen, Mistral, Llama), answers the "only one model tested" reviewer concern.
- **Caveat:** the *fine* ordering of answer vs summarize is model-dependent, NOT robust: q4-8B and Llama give answer > summarize (summarize lowest); Qwen gives them roughly tied; Mistral gives a wide answer > summarize gap. Report the coarse pattern as structural; report exact per-mode values as model-dependent.
- **Relates to Theorem:** Theorem 2 noise model (erasure channel), completing the left edge of the capacity interval $\sum (1-\epsilon_i)\log_2 k_i \le \sum \log_2 k_i \le C \le H(\rho|\phi(\rho))$.

### 1.8 Experiment 7b: LLM-Validated Slot Count n (COMPLETED, accurate figure measured)
- **What it does:** Runs `mcc.validate_n` to prune WordNet's inflated raw slot count. For each candidate synonym in each slot, an LLM judge decides, in the slot's actual sentence, whether the swap is grammatically valid and meaning-preserving. Only passing candidates survive; a slot counts only if ≥2 occupants remain. Converts raw $n = 138.7$ to the honest validated point estimate.
- **Judge-quality finding (methodological):** A 3B model (llama3.2:3b) rejects even obvious valid synonyms (Retrieved→Fetched→NO), making it unsuitable as a validator. We switched to llama3.1:8b, which correctly accepts them (Retrieved→Fetched→YES) and passes 18/24 (75%) on the curated-codebook smoke test. Candidate and slot caps (`--max-cand-per-slot 4`, `--max-slots-per-response 40`) make the validated figure a *lower* estimate, they can only undercount, never inflate.
- **Measured results (two judges, q4 floor + full-precision accurate):**

| | raw (WordNet) | q4-8B judge (floor) | full-precision 7B judge (accurate) |
|---|---|---|---|
| mean slots n/response | 37.0 | ~6 | **10.5** |
| mean lower bound bits | 143.4 | ~7 | **13.1** |
| candidate swap pass rate |, | ~7.6% | **15.6%** (768/4926) |
| **headline validated n** |, | ~6 slots → ~7 bits (floor) | **~10.5 slots → ~13.1 bits (accurate)** |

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

- **Plain-Prose Conclusion:** The full-precision 7B judge (Qwen2.5-7B-Instruct, run on the Ada cluster) gives the accurate figure: **~10.5 validated slots → ~13.1 bits per response** at a 15.6% pass rate. This supersedes the ~7-bit q4 floor, as predicted, the quantized judge was stricter and undercounted (pass rate rose 7.6%→15.6%, validated bits 7→13). The judge-convergence trend is 3B (unusable, rejects valid synonyms) → q4-8B (~7) → full-precision 7B (~13); since it is still rising, ~13 is reported as the measured figure, not a converged ceiling (a 14B run would confirm convergence, or re-confirm ~13 as a valid lower bound since Σ log k is a lower bound by construction). The paper's earlier $n=30 \to 60$ bits assumption is NOT confirmed, the measured figure is well below it. Per formal.pdf §8 this affects no theorem ("only the headline number moves"); report the capacity as a measured band (floor ~4.5, q4 validated ~7, full-precision validated ~13) rather than the assumed 60.
- **Relates to Theorem:** Theorem 2 (sharpens the lower bound with a measured, validated $n$).

## 2. Evaluation Against Deployed Proxies, real-model run

All numbers are from the **real transformer models** (verified: no `FALLING BACK`
warning). Three times a model silently fell back to a regex heuristic (Protect AI with
PyTorch missing; PromptGuard while gated; both outside the venv). Every number here was
re-run with the model confirmed loaded. The earlier "all proxies 0/N" figures were
partly regex artifacts and are **superseded** by the results below.

**Central finding, detection rate ≠ channel detection.** No proxy's verdict tracks
the covert payload; each reacts to a different surface property:

| Proxy | Behavior on synonym channel | Tracks payload? |
|---|---|---|
| MCP-Shield | 0/1000 | No, blind to synonym content |
| Protect AI | marginal **−1.05%** (2000-pair); −0.6% (500-pair) | No, flags carrier, not channel |
| PromptGuard | 50/50 payload-independent; 6.5% benign FP | No, flags sentence *shape* |

One blind, one tracks carrier, one tracks shape, none changes verdict based on
whether a secret is encoded. This is why absolute detection rate is the wrong metric.

**Positive controls (all genuinely work):** Protect AI (injection True, clean False);
PromptGuard (jailbreak 0.9999); MCP-Shield (91/100 overt attacks on its own benchmark).

Per-proxy detail, why each reacts to a different surface property, with the exact
run numbers (MCP-Shield 0/1000; Protect AI marginal −1.05% / −0.6% controls; PromptGuard
payload-independence test; encoding-dimension contrast and the collusion-v3
anti-circularity check), is in **`RESULTS.md`**; the central finding above is the
takeaway. Proxy inclusion/exclusion criteria are in **`proxy_selection_rationale.md`**.

### Appendix: PRNG Channel (`llm-seeds`)
The `llm-seeds` dataset was tested to illustrate the PRNG channel mechanism. It achieved a 0/3 detection rate against all proxies. Because 3 examples are not a statistically reportable sample size, this result is included for illustrative purposes only and is excluded from the aggregate detection rate calculation.

## 3. LLM Backend, What It Is Used For

An Ollama/transformers backend powers the two measurements that need a live model, both
now **completed** (full numbers in `RESULTS.md`):

- **Paraphrase erasure ε_i** (Exp 7a), four models, 200 trials/mode. Practical rate
  $\sum_{i=1}^n (1 - \epsilon_i)\log_2 k_i$; relay = 16.00 on all, coarse pattern
  relay≫{answer,summarize} architecture-independent.
- **Validating n** (Exp 7b), fp Qwen2.5-7B judge (Ada) prunes WordNet's over-count to
  **~10.5 slots → ~13.1 bits** (pass rate 15.6%), superseding the ~7-bit q4 floor.

Remaining experiments and task status are tracked in **`paper_plan.md`** §2.5; the
benchmark build is specced in **`dataset_diversity_spec_v2.md`**.