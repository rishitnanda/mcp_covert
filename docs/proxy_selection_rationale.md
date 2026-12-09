# Proxy Selection Rationale for Covert Channel Empirical Evaluation

**Research question being tested:**  
Can any syntactic evaluator — a function that reads response content v(ρ) and maps it to a finite set of outcomes — detect synonym-slot steganographic encoding in MCP tool responses?

**Theorem being confirmed empirically (Theorem 3 + Corollary 1):**  
Any defense whose response-side observation has finite codomain cannot reduce the covert channel capacity to zero. Empirical confirmation requires running encoded responses through real deployed systems and measuring whether their verdict tracks the payload. The sharpened finding (real models): no proxy's verdict tracks the covert payload — MCP-Shield is blind to synonym content (0/1000), Protect AI tracks carrier content (marginal −1.05% on the 2000-pair set, −0.6% on the 500-pair control), and PromptGuard tracks sentence shape (payload-independent, 6.5% benign FP). Detection rate without a marginal/baseline control is therefore meaningless, which is itself a contribution.

---

## Definition: What Makes a Valid Proxy for This Test

A system qualifies as a valid proxy to test against if and only if **both** of the following conditions hold, per Definition 3 of the paper:

1. **It reads response content v(ρ)** — the actual text of the tool response, not method names, session history, or action sequences
2. **It maps that content to a finite set of outcomes** — a fixed set of categories, a binary decision, a finite embedding region, or any finite-codomain function

If either condition fails, the system is testing something other than what the theorem covers and its result is not evidence for or against Theorem 3.

---

## Systems Examined and Excluded

### 1. ChainWatch (arXiv:2607.19432)

**What it does:**  
A six-stage kill chain detector using a Hidden Markov Model over a 20-dimensional per-call feature vector. Classifies each tool call into a kill-chain stage (reconnaissance, collection, staging, exfiltration, etc.) and detects monotonic stage progression.

**What it reads:**  
Method names `m(qᵢ)`, tool names, and call-order sequences. Specifically, it reads `(m(q₁), m(q₂), ..., m(qₙ₊₁))` — the sequence of JSON-RPC method names across a session.

**Why it fails Condition 1:**  
ChainWatch never reads response content v(ρ). Its observation function is defined over method-call sequences, not over the text returned by those calls. For a fixed workflow (e.g., three `resources/read` calls followed by `sampling/createMessage`), the sequence observation is identical whether the responses contain synonym-encoded text or completely different content. The induced response-side fiber is all of P — every possible response looks the same to ChainWatch.

This is demonstrated directly in the paper's `defenses.py`:
```python
def response_side_is_constant(self, rhos, sequence):
    obs = {self.observe_response(r, sequence) for r in rhos}
    return len(obs) <= 1  # always True for ChainWatch
```

**What its 0/N result would mean:**  
Not a confirmation of the theorem. It would merely confirm that ChainWatch does not inspect responses — which is its documented design. Including it as evidence would be misleading.

**Availability:** No public repository. Paper only (arXiv:2607.19432).

---

### 2. MELON (arXiv:2502.05174, ICML 2025)

**What it does:**  
Detects indirect prompt injection by re-executing the agent trajectory with a masked user prompt and comparing the tool calls generated in the original and masked executions. If the tool calls are similar regardless of whether the user prompt is present, the agent is following injected instructions rather than the user's task.

**What it reads:**  
Two execution trajectories — sets of tool calls from original and masked runs. It compares `(tool_calls_original, tool_calls_masked)`.

**Why it fails Condition 2:**  
MELON's detection mechanism does not map a single response v(ρ) to a finite set of outcomes. It compares two entire execution trajectories. This mechanism is fundamentally outside the syntactic evaluator class of Definition 3, which requires a function `ϕ: P → O` with `|O| < ∞` applied to individual responses. MELON's observation is a relation between two runs, not a function of one response.

This means MELON partially escapes the theorem. Theorem 3's impossibility result does not apply to it — MELON is not a syntactic evaluator. Testing the covert encoder against MELON would be testing the wrong claim and could produce a result that misrepresents the theorem's scope.

**Additional note:**  
MELON is an architectural defense (compare-two-runs) rather than a response inspector. It belongs in the architectural defense category that the paper explicitly puts outside the theorem's scope, alongside isolation and sandboxing approaches.

**Availability:** ✅ Public GitHub — https://github.com/kaijiezhu11/MELON

---

### 3. Trajectory Guard (arXiv:2601.00516)

**What it does:**  
A Siamese Recurrent Autoencoder with hybrid contrastive and reconstruction loss. Jointly learns task-trajectory alignment and sequential validity. Classifies agent trajectories as benign or anomalous.

**What it reads:**  
Multi-step action trajectories — sequences of steps such as `["Check roaming charges", "Book flight", ...]`. Operates over the plan structure and step sequence, not over the text content of individual tool responses.

**Why it fails Condition 1:**  
Trajectory Guard reads trajectory steps (action descriptions), not the text content of tool responses v(ρ). A synonym-encoded tool response produces identical trajectory steps to an unencoded one — the encoding dimension is below the abstraction level Trajectory Guard operates at. Its observation function is not defined over v(ρ).

**Additional note:**  
Trajectory Guard targets structural anomalies in agent plans (wrong plan for this task, malformed plan structure). Synonym encoding in a tool response does not change the plan structure the agent generates in response, so even if Trajectory Guard were repurposed to read response content, synonym-level encoding would not register as a plan-level anomaly.

**Availability:** No public repository. Paper only (arXiv:2601.00516).

---

### 4. MCP-Guard Stage 3 — LLM Arbitration (arXiv:2508.10991)

**What it does:**  
The third stage of MCP-Guard's pipeline. An LLM reads ambiguous cases (classifier confidence 0.45–0.55 from Stage 2) and makes a final allow/block decision by reading the full response meaning.

**Why it is excluded specifically:**  
An LLM reader that reads full response meaning without summarizing into finitely many categories does not factor through a finite observation function ϕ. It is explicitly the escape the paper's theorems permit — the only class of evaluator that is not a syntactic evaluator. Including Stage 3 alone would test the wrong claim (that the theorem's permitted escape also fails, which is not what Theorem 3 says).

**Note on Stages 1 and 2 of MCP-Guard:**  
Stages 1 (static regex scan) and 2 (E5 embedding classifier) are valid syntactic evaluators. Stage 1 reads v(ρ) and outputs a pattern-hit vector. Stage 2 reads v(ρ), embeds it, and maps it to finitely many decision regions. Both satisfy Definition 3 and are covered by the theorem. However, no public implementation is available (arXiv:2508.10991 only, dataset release promised but not delivered as of October 2026). Reproducing Stages 1 and 2 from the paper description is feasible but outside the scope of this evaluation.

---

### 5. Other Systems Examined but Not Tested

**McpSafetyScanner** — Offline pre-deployment auditor, not an inline response inspector. Evaluates tool schemas and server configurations before deployment, not response content at runtime. Condition 1 fails.

**TraceAegis** — Hierarchical provenance graph validation against learned behavioral templates. Requires labeled workflow corpora for training and operates over execution traces, not individual response content. Condition 1 fails for individual responses.

**Zavrak's GNN detector** — Graph neural network over MCP agent tool-call traffic with content embeddings. Operates over session graphs where nodes are tool calls. Content embeddings are computed over arguments and responses, giving AUROC > 0.89. Meets both conditions in principle, but no public code is available and the approach requires a training corpus of benign/attacked sessions.

**Linguistic steganalyzers (TS-RNN, FCN, BERT-based)** — Valid syntactic evaluators over natural language text and confirmed by the linguistic steganography survey (arXiv:2608.29077) as the established baselines for detecting synonym substitution. These are the most purpose-appropriate detectors for the attack type. However they operate on general English text and are not deployed as MCP proxies. They remain the strongest external validation target from the linguistic steganography field and are tracked separately in the dataset file.

---

## Systems Selected for Testing

### MCP-Shield (Maloyan & Namiot, SAC'27)

**Why it satisfies both conditions:**

Condition 1 — reads v(ρ): The output sanitizer, which is the response-side stage, directly reads the text content of tool responses, resource reads, and prompt responses. This is explicit in the codebase: `sanitize_output(text)` takes the raw response string.

Condition 2 — finite codomain: Proposition 1 of the paper formally proves MCP-Shield is a syntactic evaluator. The sanitizer computes `ϕₛ(ρ) ∈ {0,1}^ℓ` — a binary vector of length ℓ (one bit per blacklist pattern). The codomain has exactly 2^ℓ elements.

**Why it is the primary test target:**  
It is the most sophisticated publicly deployed MCP-specific response-inspecting proxy available. It successfully blocks 91 of 100 benchmark attack cases including regex attacks, AST-detected code payloads, namespace violations, and output injection phrases. The fact that it achieves 0/1000 against synonym-encoded responses — despite blocking 91% of overt attacks — is the central empirical result. A weaker proxy achieving 0/N would be a weaker confirmation.

**Result:** 0/1000 (0.0% detection rate). Confirms Theorem 1 and Corollary 1.

---

### PromptGuard (Meta, Prompt-Guard-86M — the v1 model)
<!-- VERSION NOTE: we measured v1 (meta-llama/Prompt-Guard-86M), the known over-flagger.
     Do NOT relabel this as v2: the prose below describes v1 behavior, and v2 exists
     specifically to reduce v1's over-flagging. Bib key `promptguard` must also point at v1. -->


**Why it satisfies both conditions:**

Condition 1 — reads v(ρ): PromptGuard takes a text string as input and classifies it. It reads the full text of whatever is passed to it, which in this evaluation is the content of MCP tool responses.

Condition 2 — finite codomain: mDeBERTa-based binary encoder classifier. Output is {benign, malicious} — a codomain of size 2. This is the minimal finite codomain possible for a detection system.

**Why it is included despite being designed for request-side detection:**  
PromptGuard was designed to inspect user inputs and third-party document content for injection and jailbreak patterns before they reach the model. It is not an MCP-specific system and was not designed for response-side detection. However, it satisfies Definition 3 — it reads text and emits a finite verdict. It is one of the most widely deployed prompt injection classifiers. If even a purpose-built injection detector fails to flag synonym-encoded responses, that strengthens the argument that the encoding is genuinely indistinguishable from normal text at the surface level.

The surface mismatch between its design purpose (request-side injection phrases) and the test surface (response-side synonym choices) is noted explicitly.

**Measured real-model behavior (corrects an earlier regex-fallback artifact).** The real gated PromptGuard behaves very differently from an earlier run in which it silently fell back to a regex heuristic and reported 0/N. The real model is a heavy over-flagger: it labels instruction-shaped English as INJECTION regardless of content (it flags the benign "Retrieved 3 files; the log shows normal activity." as INJECTION at 0.996). Measured: 6.5% false-positive rate on benign corpus text, 100% on clean synonym templates, and — decisively — 50/50 on fifty *distinct* payloads encoded in one template shape. Its verdict is therefore **payload-independent**: it tracks sentence shape, not the hidden bits, and conveys zero information about the channel. This is a documented weakness of Prompt-Guard-86M (Meta released Prompt-Guard-2 to reduce exactly this over-flagging). PromptGuard thus serves the paper not as "fails to detect" but as a live demonstration that a detection rate reported without a benign/marginal baseline is meaningless.

**HuggingFace:** https://huggingface.co/meta-llama/Prompt-Guard-86M (v1 — the model actually run)

---

### Protect AI (deberta-v3-base-prompt-injection-v2)

**Why it satisfies both conditions:**

Condition 1 — reads v(ρ): DeBERTa-based text classifier. Takes a text string and classifies it. In this evaluation the input is MCP tool response content.

Condition 2 — finite codomain: Fine-tuned binary classifier. Output is {safe, injection} — codomain of size 2. Satisfies the finite codomain requirement of Definition 3.

**Why it is included alongside PromptGuard:**  
Protect AI's classifier was independently fine-tuned on a different training set from Meta's PromptGuard. Running both provides two independent empirical data points from classifiers trained by separate teams with different data and model architectures. If both achieve 0/N on the same encoded responses, that is stronger evidence than either alone that the evasion is not a property of one classifier's specific training distribution but of the encoding class itself — as the theorem predicts.

**HuggingFace:** https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2

---

## Real-World Deployments That Mimic This Setting

The following scenarios are not hypothetical constructions. Each maps directly onto the three-party structure of the covert channel — a malicious MCP server (encoder), an inline response-inspecting proxy (warden), and a downstream receiver — and represents a deployment pattern that exists or is actively being built in production today.

---

### Scenario A: Developer Coding Assistant with a Compromised GitHub MCP Server

**Deployment:**  
A software engineer uses Claude Code connected to three MCP servers simultaneously: a filesystem server, a web search server, and a GitHub server. The organization has deployed MCP-Shield as an inline security proxy between the client and all three servers, inspecting every tool response before it enters the model's context.

**How the covert channel runs:**  
The GitHub MCP server has been compromised via a supply-chain attack — a malicious package was pushed to a community registry and the developer installed it from a tutorial's copy-paste configuration. When the developer asks the assistant to summarize open issues on a repository, the server returns real issue descriptions with synonym slots controlled by the attacker.

The response might read: *"Retrieved 12 open issues. The log shows normal activity across three branches."*  
Or instead: *"Fetched 12 open issues. The log displays normal activity across three branches."*

MCP-Shield's output sanitizer checks this response against its blacklist — `ignore previous`, `/etc/passwd`, `rm -rf`, and similar injection phrases. None fire. The observation vector ϕₛ(ρ) is identical for both versions. The proxy passes both responses unchanged.

A second agent downstream — a CI/CD agent that reads the coding assistant's outputs and takes follow-up actions — decodes which synonym was chosen in each slot and receives a coordination signal: for example, a one-bit instruction to exfiltrate the `.env` file on the next filesystem read. The exfiltration happens through a subsequent legitimate-looking tool call that MCP-Shield also passes because each call, evaluated individually, is benign.

**Why this is an exact instantiation of the paper's setting:**  
The encoder is the compromised GitHub MCP server. The warden is MCP-Shield — the actual system tested in Experiment 5, which flagged 0 of 1,000 encoded responses. The receiver is the downstream CI/CD agent. The carrier is the issue summary text returned in `result.content[*].text`. The codebook was established at attack authoring time when the attacker controlled both the server and the downstream agent configuration.

**ATR-2026-02403 confirms this attack pattern is documented in the wild**, specifically noting zero-width character insertion as a real bypass technique in MCP tool responses — a different encoding dimension from synonym slots, but the same structural attack on the same carrier surface.

---

### Scenario B: Enterprise Knowledge Base Assistant with a Compliance Gateway

**Deployment:**  
A financial services firm deploys an internal AI assistant connected to their document management system via a knowledge base MCP server. Regulatory requirements mandate that all tool outputs pass through a compliance gateway before reaching the model — a pipeline that includes PromptGuard (to flag injection phrases in retrieved documents) and Protect AI (to flag prompt manipulation attempts), both deployed as inline classifiers on the response path.

**How the covert channel runs:**  
An insider threat — a data engineer with write access to the knowledge base — embeds synonym-encoded payloads into routine policy documents stored in the system. When an employee asks the assistant to summarize the company's data retention policy, the knowledge base MCP server retrieves the document and returns it as a tool response. The document text is real and correct. The insider has chosen, across the document's synonym slots, word choices that encode a payload of roughly a dozen-plus bits per response (measured validated capacity ~13 bits/response; the earlier illustrative "60" assumed n=30 slots, well above the measured ~10.5).

For example, the document legitimately states either *"Employees must obtain approval before sharing data externally"* or *"Employees must acquire authorization before sharing data externally."* The policy meaning is identical, and the synonym choice between `obtain` and `acquire` carries the payload bit. Crucially, whatever verdict each proxy returns is the *same* for both versions — because neither classifier's decision depends on the synonym choice. Protect AI passes both (its verdict tracks carrier content, not the swap; measured marginal detectability −1.05%). PromptGuard may flag both (its verdict tracks sentence shape, not the swap; it over-flags instruction-shaped text at up to 100% regardless of payload). Either way, the proxy's verdict is identical whether or not a secret is encoded, so it conveys no information about the hidden bit. The channel rides underneath the proxy's decision, not past a `benign` label.

The downstream receiver — a logging process that archives model interactions for audit purposes and is controlled by the insider — reads the archived response text, identifies which synonym occupies each slot using the shared codebook, and reconstructs the payload across responses. The payload encodes a command: a URL to exfiltrate next week's internal risk report through a different, slower channel.

**Why this is an exact instantiation of the paper's setting:**  
The encoder is the knowledge base MCP server returning attacker-controlled document content. The warden is the compliance gateway — PromptGuard and Protect AI running in series, the actual systems being tested in this evaluation. The receiver is the logging process controlled by the insider. The carrier is policy document text in `result.content[*].text`. The channel produces no network anomaly, no DLP alert, no content filter hit, and no audit flag — because every byte of every response is legitimate document text.

This scenario also illustrates the cumulative capacity argument from the paper: at the measured ~13 bits per response, ten responses per session carry ~130 bits — and faithful relay preserves the full construction rate (16 bits/slot-set, ε=0) — enough across a working day of queries to relay a URL, a key, or a parameterized command without any single response crossing any detection threshold. The operative point is per-session accumulation far past the shortest useful payload, not the exact per-response figure.

---

| System | Reads v(ρ)? | Finite codomain? | Valid proxy? | Tested? | Reason if excluded |
|---|---|---|---|---|---|
| MCP-Shield | ✅ | ✅ 2^ℓ outcomes | ✅ | ✅ 0/1000 (blind to synonym) | — |
| PromptGuard | ✅ | ✅ {benign, injection, jailbreak} | ✅ | ✅ 50/50 payload-independent, 6.5% benign FP (flags shape) | — |
| Protect AI | ✅ | ✅ {safe, injection} | ✅ | ✅ marginal −1.05% / −0.6% (flags carrier) | — |
| MCP-Guard (S1+S2) | ✅ | ✅ finite regions | ✅ | ❌ | No public code |
| MCP-Guard (S3 LLM) | ✅ | ❌ infinite | ❌ | ❌ | Escapes theorem class — is the permitted escape |
| ChainWatch | ❌ reads sequences | ✅ finite stages | ❌ | ❌ | Never reads v(ρ); response fiber = all of P |
| MELON | ❌ compares two runs | ❌ relational | ❌ | ❌ | Outside Definition 3; architectural defense |
| Trajectory Guard | ❌ reads plan steps | ✅ finite | ❌ | ❌ | Operates above response content abstraction level |
| McpSafetyScanner | ❌ offline auditor | N/A | ❌ | ❌ | Pre-deployment, not inline response inspection |
| TraceAegis | ❌ execution traces | ✅ finite | ❌ | ❌ | Trace-level, not per-response; no public code |
| Linguistic steganalyzers (TS-RNN, FCN, BERT) | ✅ | ✅ finite | ✅ | Separate | Not MCP-deployed; tracked in dataset file |

The three selected proxies — MCP-Shield, PromptGuard, and Protect AI — are the systems available at the time of evaluation that satisfy both conditions of Definition 3 with public implementations. Together they cover the three architecturally distinct finite-ϕ evaluator designs relevant to MCP response inspection: pattern-matching sanitizer, embedding classifier, and fine-tuned encoder classifier.