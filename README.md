# MCP Covert Channels — measurement, benchmark, and reproduction

Steganographic covert channels in **Model Context Protocol (MCP) tool responses**: can an
inline, response-inspecting proxy ever close a channel where a malicious tool server hides
data in the ordinary text it returns? This repo contains the code, the reproduction recipe,
and the released benchmark for the answer — **no, and we measure exactly how much leaks.**

> A malicious server picks, among meaning-preserving renderings, the word choices that spell
> a secret; a colluding receiver reads them back. The proxy sees `φ(ρ)`; everything past it
> sees the full text `v(ρ)`. That asymmetry is the channel. We prove no finite-codomain
> response-side proxy can drive its capacity to zero without blocking benign responses, and
> we measure the capacity interval end-to-end on **six real MCP response types**.

This README is a **full reproduction guide**: you do **not** need any dataset committed to
this repo — every dataset is either rebuilt by a command here or downloaded from its source
(our benchmark from HuggingFace; third-party sets from their owners).

---

## Repository layout

```
mcc/                     the package: encoders, decoders, proxies (φ), harvesters, analyses
tests/                   pytest suite (95 passing)
ada/                     HPC job scripts (GPU judge, multi-judge, steganalyzer)
docs/                    research notes, results, datasheets context, the diversity spec
  RESULTS.md               measured results (capacity interval, deployed-proxy evaluation)
  dataset_diversity_spec_v2.md   the frozen benchmark design
  proxy_selection_rationale.md   which proxies qualify as φ, and why
  stego_datasets.md        external stego datasets + how to get them
data/
  README.md                data layout + regeneration
  DATASHEET.md             corpus datasheet (Gebru et al.)
  codebooks/ defenses/     synonym codebooks, proxy configs (small, tracked)
  benchmark/
    DATASHEET.md           benchmark datasheet
    cell_weights.json      measured per-domain capacity
    release/README.md      the HuggingFace dataset card
profile_domains.py        domain tagging + split keys (imported by mcc)
*.py (root)               standalone tools: second_agent_demo, extract_collusion_airesponse, …
```

Not in the repo (see `.gitignore`): `venv/`, the LaTeX paper (`paper/`, `formal.pdf`), all
large/regenerable `*.jsonl` data, and third-party datasets (`data/theoretical/`). Build or
download them with the steps below.

---

## 1. Install

```bash
git clone <this-repo-url> mcp-covert-channel && cd mcp-covert-channel
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"   # for synonym slots
```
Python 3.11–3.14. GPU is only needed for the LLM-judge capacity pilot and the optional
transformer steganalyzer — everything else runs on CPU (see §6, and **Ada** for heavy compute).

---

## 2. Data — get it without cloning any dataset from this repo

### 2a. The released benchmark (our dataset) — from HuggingFace
The decode-verified 6-domain × 5-encoder benchmark lives on the Hub:
```python
from datasets import load_dataset
ds = load_dataset("<HF_USER>/mcp-covert-channel")     # train / validation / test splits
```
or download the files directly:
```bash
hf download <HF_USER>/mcp-covert-channel --repo-type dataset \
    --local-dir data/benchmark/release
```
See `data/benchmark/DATASHEET.md` for its composition, splits, and limitations.

### 2b. The cover corpus — rebuild from public sources (not shipped)
The corpus is harvested from public data, so you rebuild it rather than download it. A GitHub
token (fine-grained, public-read) raises the issue-harvest rate limit:
```bash
export GH_TOKEN=<your-github-token>              # optional but recommended

python -m mcc.harvest              --out data/corpus_filereads.jsonl     # docs/code/config_json
python -m mcc.harvest_issues       --out data/corpus_issues.jsonl --target 550 --max-pages 1
python -m mcc.harvest_db           --out data/corpus_db.jsonl   --target 600   # real Titanic CSV → sqlite
python -m mcc.harvest_api          --out data/corpus_api.jsonl  --target 550   # real GitHub repos API

cat data/corpus_filereads.jsonl data/corpus_issues.jsonl \
    data/corpus_db.jsonl data/corpus_api.jsonl > data/corpus.jsonl
python profile_domains.py data/corpus.jsonl       # verify 6 domains, each ≥500 distinct sources
```

### 2c. Third-party datasets (external evaluation inputs) — download from their owners
These are **not** redistributed here (other teams' licenses/gating). Fetch them yourself:

| dataset | source | how |
|---|---|---|
| Stego Collusion Detection v3 (Mathew et al., arXiv:2410.03768) | [HuggingFace](https://huggingface.co/datasets/Complementarity/steganographic-collusion-detection) | `hf download Complementarity/steganographic-collusion-detection --repo-type dataset --local-dir data/theoretical/collusion` |
| StegoBench (gated) | [HuggingFace](https://huggingface.co/datasets/Poseidon-Research/stego-bench) | request access, then `hf download Poseidon-Research/stego-bench --repo-type dataset --local-dir data/theoretical/stegobench` |
| LLM-Seeds (arXiv:2606.09135) | [GitHub](https://github.com/UzL-ITS/Hidden-Communication-via-LLM-Seeds) | `git clone https://github.com/UzL-ITS/Hidden-Communication-via-LLM-Seeds data/theoretical/llm-seeds/repo` |

`python download_public_datasets.py` automates the public ones.

---

## 3. Build the benchmark (if not pulling from HuggingFace)
```bash
python -m mcc.build_benchmark --corpus data/corpus.jsonl \
    --out data/benchmark/mcc-6domain.jsonl --cap 300
```
Produces the 6-domain × 5-encoder matrix: per-domain cover caps (balanced), **every stego row
decode-verified**, split by `source_id` (no cover crosses train/val/test). The synonym encoder
is **in-place** (swaps codebook words already in the cover — the genuine channel, not an
appended carrier).

---

## 4. Reproduce the measurements (CPU unless noted)
```bash
# capacity lower bound (Σ log k) + synonym slots
python -m mcc.slots data/corpus.jsonl --wordnet
# capacity upper bound H(ρ|φ) (entropy, coverage-corrected)
python -m mcc.entropy data/corpus.jsonl
# detection vs the deployed MCP-Shield (0/1000); and other finite-φ defenses
python -m mcc.attack detect --real-shield <path-to-mcp_secure>
python -m mcc.defenses data/corpus.jsonl
# mitigation: synonym normalization → 0 bits, residual whitespace survives
python -m mcc.mitigation data/corpus.jsonl
# end-to-end second-agent threat demo (encode → real shield passes → agent B decodes)
python second_agent_demo.py --payload-bits 10110100 --check-proxy
# purpose-built steganalyzer (pure numpy — per-encoder / per-domain AUROC)
python -m mcc.steganalyzer --data data/benchmark/mcc-6domain.jsonl --out results_ada/steganalyzer.json
# cleaner anti-circularity check on the external collusion set
python extract_collusion_airesponse.py     # needs data/theoretical/collusion (§2c)
```
Full numbers and interpretation: **`docs/RESULTS.md`**.

### GPU pieces (LLM judge / paraphrase) → run on the cluster
Per-domain synonym-capacity pilot and the four-model ε (paraphrase) measurement use a local
LLM. Run them on **Ada**; scripts are in `ada/` (`run_capacity_pilot.sh`,
`run_capacity_multijudge.sh`). See the Ada guide in `~/.claude/CLAUDE.md`.

---

## 5. Tests
```bash
python -m pytest -q            # 95 passed, 3 skipped
```

## 6. Headline results (see `docs/RESULTS.md` for all)
- **Capacity interval** measured on real responses: validated synonym construction
  ≈ **13 bits/response** (fp Qwen judge); non-binding entropy ceiling (Good–Turing 0.073);
  survives real-model paraphrase (16 bits under faithful relay across four models).
- **Deployed proxies don't track the payload**: MCP-Shield 0/1000, Protect AI marginal
  −1.05%, PromptGuard payload-independent. Detection rate without a marginal baseline is
  meaningless.
- **Per-domain capacity varies by surface**: docs 18.8 bits ≫ api_json 1.0.
- **Steganalyzer**: in-place synonym ≈ 0.62 AUROC (near chance); char-level channels
  (base64/whitespace/neural) detectable; tag invisible to a generic detector.

## Citation
```
Nanda, R. Is Protocol-Layer MCP Security Fundamentally Capped by the LLM as a Covert
Channel? A Measured Characterization. (benchmark artifact: <HF_USER>/mcp-covert-channel)
```
