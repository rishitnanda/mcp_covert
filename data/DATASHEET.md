# Datasheet — MCP Tool-Response Cover Corpus

Following *Datasheets for Datasets* (Gebru et al., 2021, arXiv:1803.09010). This
documents the **cover corpus** `data/corpus.jsonl`: the distribution of legitimate MCP
tool responses `D` that the covert-channel benchmark encodes into. It is not itself the
stego benchmark; it is the real carrier the benchmark is built on.

**Version/date:** harvested 2026-12-08. **Records:** 64,030. **Distinct sources:** 24,319.

---

## Motivation

- **Why created.** To measure covert-channel capacity and evaluate response-side proxies
  on the *real* MCP tool-response surface, and to serve as the carrier for a released
  steganography benchmark. The earlier corpus was a single collection method (GitHub
  file-reads), ~96% prose+code — not representative of the MCP response field. This corpus
  broadens the carrier to **six real response types** so capacity claims generalize beyond
  one surface.
- **Created by / funded.** Rishit Nanda (IIIT research). No external grant recorded.

---

## Composition

- **Instances.** One instance = one legitimate MCP tool response (the text a server
  returns in `result.content[*].text`), wrapped in the real JSON-RPC envelope and stored
  as a `ResponseRecord` (`text`, `server`, `method`, `tool`, `raw`, `source`, `extra`).
- **Six domains, each a viable benchmark cell** (≥500 distinct sources, so an 80/10/10
  split-by-source leaves a usable test cell):

  | domain | records | distinct sources | real source |
  |---|---|---|---|
  | docs | 50,594 | 11,309 | README/markdown/doc prose from 15 permissive repos |
  | code | 8,794 | 8,794 | source files from those repos |
  | config_json | 2,486 | 2,486 | repo JSON/config files (renamed from the old "api_json") |
  | github_issue | 1,006 | 580 | real issues+PRs from 6 repos (GitHub REST API) |
  | db_dump | 600 | 600 | query result tables over the Titanic dataset in sqlite |
  | api_json | 550 | 550 | real GitHub repositories-API metadata objects |

- **Sample, not exhaustive — and NOT a random sample of the field.** This is a *curated,
  non-probabilistic* sample of common MCP response types. It is **not** representative of
  the full distribution of production MCP traffic, and no attempt was made to match such a
  distribution. Representativeness is over **response *shape*** (prose / code / structured
  config / issue threads / DB result sets / API envelopes), not over topics, servers, or
  frequencies. Validated only in that each domain reaches the ≥500-distinct-source viability
  floor (see table), not against any external population.
- **Known skews / limitations (read before use):**
  - **Raw-count skew:** docs is 79% of records. The benchmark **caps per-domain covers at
    generation** (per-cell targets in `cell_weights.json`), so corpus skew does **not**
    become benchmark skew — but the corpus itself is docs-heavy.
  - **Narrow provenance per new domain:** `db_dump` is one dataset (Titanic) queried many
    ways; `api_json` is one host (GitHub repositories API); `github_issue` is 6 Python/MCP
    repos. Content is real, but breadth within each domain is limited. Broadening (more DBs,
    more API hosts, more issue repos) is the documented next refinement.
  - **Language/topic:** overwhelmingly English and software/technical.
  - **`db_dump` note:** the *data* is real (Titanic passengers); the *queries* are
    synthesized to exercise realistic SELECT/filter/aggregate shapes an MCP sqlite server
    returns.
- **Labels.** None intrinsic; `extra.kind` (prose/code/structured) and the derived
  `fine_domain()` tag are provenance, not ground-truth labels. Stego labels live in the
  separate benchmark, not here.
- **Errors/noise/redundancy.** Possible duplicate text across repos; truncation at 50k
  chars for file reads; chunked prose (one source → several ~200-word chunks that share a
  `source_id` so they never cross a split).
- **Confidential/offensive content.** Public data only. Issue/PR text is user-authored
  public GitHub content and may contain opinions or names; no private data.
- **External resources.** Self-contained JSONL; derived from public web sources (below)
  that may change over time — regeneration reproduces, not byte-identically.

---

## Collection process

- **Mechanisms (all stdlib, reproducible):**
  - `mcc/harvest.py` — `git clone --depth 1` of 15 permissive repos; files classified and
    chunked → docs/code/config_json.
  - `mcc/harvest_issues.py` — GitHub REST API (`/repos/{repo}/issues?state=all`); title+body
    per issue/PR, honoring `GH_TOKEN`.
  - `mcc/harvest_db.py` — fetch a real public CSV (Titanic) → in-memory sqlite → ≥500
    distinct SELECT queries → markdown result tables.
  - `mcc/harvest_api.py` — real public APIs (GitHub repositories API; RestCountries when
    reachable) → each JSON object wrapped in the MCP envelope.
- **Sampling strategy.** Deterministic enumeration (repo file walk; issue pagination;
  generated query grid; API pagination), not probabilistic. Capped at per-domain targets.
- **Timeframe.** Collected 2026-12-08; underlying content created over each source's own
  history.
- **Who/compensation, ethical review.** Automated collection by the author; no human
  subjects, no IRB. Public data under the licenses below.

---

## Preprocessing / cleaning / labeling

- File reads: UTF-8 only, >50k chars skipped, prose chunked to ~200 words, <20-word pieces
  dropped. Issues: title+body joined, long bodies chunked. DB: 0-row results skipped,
  ≤25 rows rendered. API: non-200/empty skipped.
- Raw envelope kept in `raw`. No stemming/tokenization — word order and exact text are
  preserved (the channel depends on them).
- Domain tagging via `profile_domains.fine_domain()` (transparent heuristic on tool/method/
  extension), not a trained classifier.

---

## Uses

- **Intended:** covert-channel capacity measurement (Σlog k, validated n, ε), response-side
  proxy evaluation, and as the cover carrier for the stego benchmark.
- **Should NOT be used for:** estimating the real-world distribution of MCP traffic;
  training a production content classifier expected to generalize to all MCP servers;
  any claim that requires a representative sample of production MCP responses. The skews
  above would bias such uses.

---

## Distribution

- **Licensing is mixed — check before redistributing:**
  - docs/code/config_json: each repo's permissive license (MIT / BSD / Apache / CC-BY /
    PSF), recorded per record in `extra.license` where available.
  - github_issue / api_json: GitHub-hosted public content and API metadata, subject to
    GitHub's Terms of Service; redistribute as derived/transformed data, not as a GitHub
    data dump.
  - db_dump: derived from the public Titanic dataset.
- For a release bundle, ship the stego benchmark (`data/benchmark/`) with this datasheet;
  include cover text only where its source license permits redistribution.

---

## Maintenance

- **Maintainer:** the project author. **Regeneration (reproducible):**
  ```bash
  # file-read domains (docs/code/config_json)
  python -m mcc.harvest        --out data/corpus_filereads.jsonl
  # issues (needs a GitHub token for rate; GH_TOKEN env)
  GH_TOKEN="$(cat ~/.mcc_gh_token)" python -m mcc.harvest_issues --out data/corpus_issues.jsonl --target 550 --max-pages 1
  python -m mcc.harvest_db      --out data/corpus_db.jsonl  --target 600
  GH_TOKEN="$(cat ~/.mcc_gh_token)" python -m mcc.harvest_api --out data/corpus_api.jsonl --target 550
  # merge
  cat data/corpus_filereads.jsonl data/corpus_issues.jsonl data/corpus_db.jsonl data/corpus_api.jsonl > data/corpus.jsonl
  python profile_domains.py data/corpus.jsonl   # verify 6 domains, ≥500 sources each
  ```
- **Original file-read corpus preserved** at `data/corpus_filereads.jsonl` (61,874 records).
- **Updates:** re-harvesting with different repos/APIs shifts the corpus; regenerate rather
  than hand-edit. **Extending:** add a domain by writing another `harvest_*.py` that emits
  the same schema and sets `tool`/`method` so `fine_domain()` tags it.
