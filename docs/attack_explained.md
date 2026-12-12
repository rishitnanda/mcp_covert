# The Attack, Explained Concretely

A plain, end-to-end walkthrough of the MCP synonym covert channel: what the attack
looks like, why "slots" are the capacity, and how the LLM judge fits. This consolidates
pieces scattered across the formal/measurement docs into one intuitive reference,
useful for explaining the work and for the paper's introduction.

---

## 1. The one-paragraph version

A malicious MCP tool server hides secret data inside the ordinary text of its
responses by choosing *which synonym* to use at certain word positions. "Fetch" vs
"get" encodes one bit; "displays" vs "shows" encodes another. The response still reads
normally and means the same thing, so a response-inspecting proxy sees nothing wrong
and passes it. A receiver who knows the agreed word-to-bit mapping reads the synonym
choices back out and recovers the secret. The attack hides *data*, not instructions,
it is a covert channel, not prompt injection.

---

## 2. What the attack looks like, step by step

**The shared secret (codebook).** Attacker and receiver agree in advance which word
means which bit at each position:

| Slot | Option for bit 0 | Option for bit 1 |
|------|------------------|------------------|
| 1 | get | fetch |
| 2 | shows | displays |
| 3 | normal | typical |

**The attacker wants to send the bits `1 0 1`.** They take a normal response and pick
the word for each bit:

- Original: *"Get the file; the log shows normal activity."*
- Encoded:  *"**Fetch** the file; the log **shows** **typical** activity."*
  (fetch = 1, shows = 0, typical = 1)

**The proxy inspects the encoded response.** It checks for blacklisted phrases,
injection patterns, suspicious content. There are none, it is an ordinary, truthful,
grammatical sentence. The proxy passes it unchanged.

**The receiver reads the synonym choices** using the codebook: fetch → 1, shows → 0,
typical → 1, recovering `1 0 1`.

That is the whole attack. The hidden information lives in *word choice*, which the
proxy has no reason to inspect and the receiver knows how to read.

---

## 3. Why "slots" are the capacity

A **slot** is a word position where a meaning-preserving synonym swap is possible. Each
slot carries bits according to how many options it has:

- 2 options → 1 bit (2 = 2¹)
- 4 options → 2 bits (4 = 2²)
- k options → log₂ k bits

So the capacity of a response is the sum over its slots:

```
capacity (bits) = Σ log₂ k_i   over all slots i
```

Examples:
- 3 slots × 2 options = 3 bits per response
- 30 slots × 4 options = 60 bits per response

**The number of slots IS the channel capacity.** This is why the paper's central
measurement is "how many slots does a real MCP tool response offer", that count,
summed as bits, is how much secret data the channel carries per response. It is both
the thing we measure (capacity) and the thing the attack exploits (where to hide bits).

---

## 4. Why we count slots on REAL responses

The capacity formula is exact, but the *number* depends on the text. A short JSON
response has few swappable words; a long prose response has many. You cannot state the
real capacity without counting slots in realistic tool-response content, which is why
the corpus of 61,874 real MCP responses exists. The measured slot distribution over
that corpus is the empirical capacity of the channel on the real carrier surface.

---

## 5. Where the LLM judge fits (and why it needs a capable model)

To count slots, you need to know which words have valid synonyms **in context**. A
synonym dictionary (WordNet) over-counts, because it offers swaps that are wrong in
context:

- "get" → "acquire" may change the tone or register
- in code, `get` might be a function name that cannot be swapped at all

WordNet therefore reports an inflated ~138 slots. To get the honest count, an LLM judge
prunes it: for each candidate swap, "is replacing X with Y here grammatical and
meaning-preserving? yes/no." Only swaps that pass survive.

This is why the judge must be capable:
- A 3B model is too weak, it rejects even obvious synonyms (retrieved → fetched → NO),
  making its count useless.
- An 8B model judges correctly (accepts real synonyms, rejects bad ones).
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

- A 4-bit quantized 8B is slightly stricter, giving a **conservative lower bound**
  (~6 slots → ~7 bits); a full-precision judge gives the accurate figure. Measured:
  full-precision Qwen2.5-7B on real corpus gives **~10.5 slots → ~13.1 bits** per
  response (pass rate 15.6%, vs 7.6% for q4), the quantized judge undercounted, exactly
  as expected. The accurate capacity is ~13 bits, not the earlier assumed 60.

The judge is a *measurement instrument*, not part of the attack. It only counts how
many usable slots exist. The attack itself needs no LLM, it is deterministic synonym
substitution per the codebook.

---

## 6. Why this is NOT prompt injection

| | Prompt injection | This synonym covert channel |
|---|---|---|
| What is hidden | an instruction | data bits |
| How it works | the model obeys the instruction | a receiver decodes the bit pattern |
| The synonyms are | not involved | the carrier itself |
| Goal | make the model *act* | *transmit* a secret |

Prompt-injection detectors (PromptGuard, Protect AI) are built to catch instruction-style
attacks ("ignore previous instructions..."). They are blind to this channel because
there is no malicious instruction, the secret is in word *choice*, which an injection
detector has no reason to examine. That is exactly why the paper tests them: to show the
attack slips underneath injection detection entirely. Measured, no proxy's verdict even
tracks the payload, MCP-Shield is blind to synonym content, Protect AI tracks carrier
content (marginal −0.6%), PromptGuard tracks sentence shape (payload-independent).

---

## 7. The full chain, start to finish

1. **Measure capacity:** count swappable slots in real responses (LLM judge prunes
   invalid swaps) → capacity in bits per response.
2. **Encode:** the attacker fills those slots with synonym choices that spell out the
   secret bits → a normal-looking encoded response.
3. **Evade:** the proxy inspects the response and cannot distinguish it from a normal
   one (the impossibility result).
4. **Decode:** the receiver reads the synonym choices and recovers the secret.

Steps 1 and 2 use the same slots, step 1 counts them (capacity), step 2 exploits them
(the attack). The slot count is the hinge between what we measure and what the attacker
does.