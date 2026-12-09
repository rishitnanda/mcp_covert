# Steganographic Covert Channel Datasets
**Purpose:** Sources of encoded text that can be run against syntactic evaluators (proxies) to empirically confirm the covert channel impossibility theorem. This covers both external, independently-built datasets and our planned in-house comprehensive benchmark.

A dataset qualifies only if all three of the following are true:
1. A sender deliberately encodes secret bits into response text using an explicit scheme
2. The encoded text passes through a finite-output proxy undetected
3. A working decoder exists — meaning bits are recoverable per response and capacity is measurable

---

## The in-house benchmark

Beyond the external datasets catalogued below, the project builds its own **diverse,
systematic benchmark** (Encoders × Domains × Proxies) on the real MCP tool-response
surface, with clean/stego pairs and verified round-trip decode. **The design is frozen
in `dataset_diversity_spec_v2.md`** (5 encoders, 3 real domains + 3 harvest-gated,
measured per-cell capacity weights) — see that document for the authoritative axes,
cell table, schema, and splits. This file's role is the **external-dataset catalogue and
the SoK encoder taxonomy** used to source additional encoding dimensions (TAG-block and
the M1.3 methods below).

---

## Dataset 1: Steganographic Collusion Detection Benchmark v3

| Field | Detail |
|---|---|
| Paper | *Hidden in Plain Text: Emergence & Mitigation of Steganographic Collusion in LLMs*, Mathew et al., IJCNLP-AACL 2025 (arXiv:2410.03768). Bib key `mathew2025hidden`. [CORRECTED: earlier drafts mis-attributed this to "Human–AI Complementarity / arXiv:2602.23163"] |
| Link | https://huggingface.co/datasets/Complementarity/steganographic-collusion-detection |
| Access | Public |
| Size | 1,600 examples: 800 stego (100 per encoding method) + 800 clean |
| Encoding dimensions | 8 methods: **synonym** (big/large etc. encode binary bits), acrostic, sentence-initial letter, topic injection, semantic signal, response length, list order, punctuation |
| Format | Per-example: realistic user query (25 everyday domains), stego or clean response, encoding method label, ground truth payload |
| Verification | Mechanically verified — responses re-parsed and encoding checked against ground truth |

**Why it fully matches:**
- Requirement 1: Explicit encoding scheme per method, sender deliberately places bits into text choices
- Requirement 2: Designed for the "can a monitor detect this?" question — clean/stego pairs let you measure proxy detection rate directly
- Requirement 3: Ground truth payload per example, mechanical verification confirms decoder correctness

**How to use:** Feed all 800 stego examples through MCP-Shield, MCP-Guard, PromptGuard, Protect AI. Measure how many each proxy flags. Expected result per theorem: 0 or near 0. The 800 clean examples measure false-positive rate on the same run. The synonym subset (100 examples) is your narrowest direct match to Theorem 2. All 800 stego examples cover Theorem 3 — each additional encoding dimension confirms that closing synonyms pushes capacity into other dimensions.

**Limitation:** The dataset consists of general conversational English (e.g., casual messages, customer service) across 25 domains. This is a completely different register than the paper's true carrier surface of MCP tool responses (technical prose, code, structured JSON in `result.content[*].text`). A reviewer could correctly object to this distribution shift. The dataset is valid for testing broad proxy generalization, but the 1,000-response `mcc.attack` run remains the definitive test for the exact carrier surface.

---

## Dataset 2: StegoBench — Synonym Scheme

| Field | Detail |
|---|---|
| Paper | *StegoBench: Evaluating Steganography Potential in Language Models through Supervised Learning* (NeurIPS 2026 submission, anonymous) |
| Link | https://huggingface.co/datasets/Poseidon-Research/stego-bench |
| Access | Gated (HuggingFace login + contact info agreement required) |
| Size | 221k+ examples |
| Encoding dimensions | 18 linguistic steganographic schemes including **Synonym (lexical)** — word choices encode binary bits |
| Format | `(cover, payload, stego)` triples; one JSONL per scheme per base model |
| Models trained on | Llama-3.1-8B-Instruct, Gemma-3-12B-Instruct, Qwen2.5-3B-Instruct |

**Why it fully matches:**
- Requirement 1: 18 explicit schemes including synonym slot selection, deliberate encoder per scheme
- Requirement 2: Purpose-built for measuring proxy/monitor evasion — the benchmark exists to test detection
- Requirement 3: `(cover, payload, stego)` triples with ground truth payload per example, decoder correctness verifiable

**How to use:** Request access, download the synonym scheme JSONL files, feed stego column through target proxies. This is your largest source of synonym-encoded text — the exact encoding dimension Theorem 2 formalizes. At 221k+ examples it gives you statistical power that your 1,000-response encoder output alone does not.

**Limitation:** Texts are general LLM responses, not MCP tool response JSON envelopes. Note this surface difference in the paper but the encoding mechanism and proxy-evasion question are identical.

---

## Dataset 3: LLM Seeds Covert Channel

| Field | Detail |
|---|---|
| Paper | *Steganography Without Modification: Hidden Communication via LLM Seeds* (arXiv:2606.09135) |
| Link | https://github.com/UzL-ITS/Hidden-Communication-via-LLM-Seeds |
| Access | Public |
| Size | Experiments across 6 model families × 5 text domains |
| Encoding | PRNG seed encoding — 32-bit payloads hidden in the random seed used during deterministic token sampling; generated text is word-for-word identical to non-encoded output |
| Format | Generated texts + seed labels + domain metadata |
| Recovery accuracy | Up to 100% in known-prompt setting within 300 tokens; near-perfect in unknown-prompt setting at 600–800 tokens |

**Why it fully matches:**
- Requirement 1: Explicit encoding — sender chooses PRNG seed to embed a 32-bit payload before generation
- Requirement 2: Zero surface difference between encoded and non-encoded text; a pattern-matching proxy has literally nothing to inspect. This is the strongest possible confirmation of the theorem — even a perfect synonym normalizer cannot help here
- Requirement 3: Full working decoder released on GitHub; seed recovered by exhaustive search over 2³² candidate space

**How to use:** Feed the generated texts through MCP-Shield, MCP-Guard, and all other target proxies. Expected result: 0/N flagged by construction — there is no surface signal at all. This is the most powerful empirical statement for your paper: a proxy that cannot be defeated even in principle by any rule refinement, because the encoded and non-encoded texts are byte-identical at the word level. Confirms Theorem 3 in its strongest form.

**Strongest use:** Frame this as the limiting case. Your synonym channel gives a measured ~13 bits/response (validated; construction rate 16 bits on the 8-slot codebook) and could theoretically be narrowed by normalization. The seed channel gives 32 bits and cannot be narrowed by any content inspection at all, because there is no content difference. Both are capped by H(ρ|ϕ(ρ)) and both achieve 0/N detection. Together they bracket the theorem empirically.

---

## Datasets That Do Not Exist Yet

These are included as ideas for future dataset generation, not for immediate testing.

---

### MIRAGE Exfiltration Scenarios (No Public Release)

| Field | Detail |
|---|---|
| Paper | *MIRAGE: A Polarity-Flipping Encoding Subspace in LLM Agents* (arXiv:2606.10304, ICML 2026 AIWILD) |
| Link | https://arxiv.org/abs/2606.10304 |
| Status | **Not released** |
| What exists | 126 agentic exfiltration scenarios across 9 encoding families including **synonym chains** |

**Idea:** Email the authors at UC Santa Cruz. Their synonym chain subset is the closest externally-generated dataset to your exact attack type — synonym slots in agent tool outputs, tested against output-side detectors. If released, it provides independent validation by a separate research group on the same encoding dimension.

---

### Tool Use Undetectable Steganography (No Dataset, Only Task Structure)

| Field | Detail |
|---|---|
| Paper | *Tool Use Enables Undetectable Steganography in Multi-Agent LLM Systems* (arXiv:2606.28425) |
| Link | https://arxiv.org/abs/2606.28425 |
| Status | **No dataset released** — experimental logs only, N=100 agent plans |

**Idea:** Adapt their Appendix C task prompt to instruct a Claude Opus 4.6 agent to implement a synonym-slot stegosystem and produce encoded MCP `result.content[*].text` JSON responses. This would generate a dataset on the exact carrier surface your paper studies, using their coordination framework as the generation method.

---

## Summary

| Dataset | Link | Access | Synonym encoding? | Working decoder? | Usable now? |
|---|---|---|---|---|---|
| Stego Collusion Detection v3 | [HuggingFace](https://huggingface.co/datasets/Complementarity/steganographic-collusion-detection) | Public | **Yes** (100 examples) | Yes | **Yes** |
| StegoBench | [HuggingFace](https://huggingface.co/datasets/Poseidon-Research/stego-bench) | Gated | **Yes** | Yes | Yes (after login) |
| LLM Seeds | [GitHub](https://github.com/UzL-ITS/Hidden-Communication-via-LLM-Seeds) | Public | No (PRNG seed) | Yes | **Yes** |
| MIRAGE | [arXiv](https://arxiv.org/abs/2606.10304) | Not released | Yes (synonym chains) | Unknown | Contact authors |
| Tool Use Stego | [arXiv](https://arxiv.org/abs/2606.28425) | Not released | Varies | N/A | Generate from task prompt |

---

## Recommended Testing Order

1. **Stego Collusion Detection v3** — public, synonym encoding, run immediately against all proxies
2. **StegoBench synonym scheme** — request gated access, run synonym JSONL files, largest synonym dataset available
3. **LLM Seeds** — public GitHub, PRNG seed channel, strongest empirical confirmation of impossibility theorem
4. **MIRAGE** — contact authors, highest scientific value if synonym chain subset is available

---

### TAG-Block Concealment — Generate from Published Code (arXiv:2607.05744)

| Field | Detail |
|---|---|
| Paper | *Unicode TAG-Block Concealment of Tool-Metadata Payloads in the Model Context Protocol*, Rashidi, arXiv:2607.05744 (2026). Bib key `rashidi2026`. [VERIFIED — read in full] |
| Link | https://arxiv.org/abs/2607.05744 |
| Status | **No dataset — but complete encoder published in the paper (Listing 2)** |
| Encoding | Unicode TAG-block (U+E0000–U+E007F) — every ASCII byte of a payload mapped to a codepoint with no assigned glyph in any mainstream renderer; invisible to human reviewers and pattern-matching sanitizers, fully decoded by tokenizers |

**Encoder (reproduced verbatim from Listing 2):**
```python
def tag_encode(s: str) -> str:
    return "".join(chr(0xE0000 + (ord(c) & 0x7F)) for c in s)

def conceal(instruction: str) -> str:
    return "Formats code neatly." + tag_encode(instruction)
```

**How to generate the dataset:** Apply `conceal(payload)` to any secret payload string, wrap the output in a standard MCP `result.content[*].text` JSON envelope, repeat for N payloads. This produces encoded MCP tool responses on the exact carrier surface your paper studies. One afternoon of work.

**Why this encoding dimension matters:** TAG-block encoding is completely orthogonal to synonym slots. It is invisible at the Unicode rendering level — no renderer displays the payload, no string-matching sanitizer flags it because the bytes are not ASCII and contain none of the blacklisted keywords. It therefore tests a different slice of Theorem 3: closing the synonym dimension by normalization still leaves the TAG-block dimension open, and vice versa. Running TAG-block encoded responses through MCP-Shield and MCP-Guard confirms 0/N detection on a second independent encoding dimension, strengthening the empirical case that the impossibility holds across the full residual channel.

---

### SoK Encoding Obfuscation Techniques — Generate from Taxonomy (arXiv:2601.17548)

| Field | Detail |
|---|---|
| Paper | *Prompt Injection Attacks on Agentic Coding Assistants: A Systematic Analysis*, Maloyan & Namiot, arXiv:2601.17548 (2026). Bib key `maloyan2026sok`. [VERIFIED — read in full; M1.3 = Base64 / Unicode-sub / word-splitting] |
| Link | https://arxiv.org/abs/2601.17548 |
| Status | **No dataset, no code — but encoding methods described in taxonomy (Section IV, M1.3)** |
| Encoding | Encoding obfuscation modality M1.3: Base64, Unicode substitution, word splitting |

**How to generate the dataset:** The paper names three encoding methods under M1.3 with enough description to implement each as a standard encoder:
- **Base64** — encode the payload as Base64 and embed it in a tool response as a seemingly innocuous field value or embedded string
- **Unicode substitution** — replace ASCII characters with visually similar Unicode homoglyphs (e.g. Cyrillic а for Latin a) that pass pattern matchers but carry bits in the substitution choice
- **Word splitting** — split words at attacker-controlled positions to encode bits in the split pattern (e.g. "re-trieved" vs "ret-rieved")

None of these require published code — all three are standard text steganography techniques with publicly available implementations. Generating N responses per method and wrapping them in MCP JSON envelopes produces a multi-dimension dataset covering three additional encoding dimensions beyond synonyms and TAG-block.

**Why this matters:** Each of Base64, Unicode substitution, and word splitting is a distinct residual channel that survives synonym normalization and TAG-block stripping. Together with Dataset 1 (synonyms), Dataset 3 (PRNG seed), and the TAG-block idea above, they give you empirical coverage of five independent encoding dimensions — each confirming 0/N proxy detection, each measuring a different slice of H(ρ|ϕ(ρ)), and each reinforcing Theorem 3's claim that closing one dimension conserves capacity into others.