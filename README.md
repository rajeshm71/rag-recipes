# rag-recipes 🧪

![CI](https://github.com/rajeshm71/rag-recipes/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

rag-recipes is a benchmark suite for RAG (retrieval-augmented generation) patterns. It runs 10
distinct patterns, from naive dense retrieval through agentic RAG, against the same corpus, the
same eval set, and the same held-constant generation prompt. Every pattern ships as both a runnable notebook and
an importable Python function under `recipes/`, ready to copy into another project (together with
the small shared modules it imports and the `prompts/` folder).

## Contents

- [The 10 patterns](#the-10-patterns)
- [Which pattern should I use?](#which-pattern-should-i-use)
- [Retrieval leaderboard](#retrieval-leaderboard)
- [Generation and judge metrics](#generation-and-judge-metrics)
- [Quick start](#quick-start)
- [Appendices](#appendices)
- [How the eval works](#how-the-eval-works)
- [Non-goals](#non-goals)
- [Contributing and license](#contributing-and-license)

---

## The 10 patterns

| # | Pattern | Notebook | Key claim to test |
|---|---|---|---|
| 01 | Naive dense retrieval | [01_naive_dense.ipynb](notebooks/01_naive_dense.ipynb) | Baseline. Fails on rare terms |
| 02 | BM25 | [02_bm25.ipynb](notebooks/02_bm25.ipynb) | Baseline. Fails on paraphrase |
| 03 | Hybrid + RRF | [03_hybrid_rrf.ipynb](notebooks/03_hybrid_rrf.ipynb) | Beats either alone almost always |
| 04 | Cross-encoder rerank | [04_rerank.ipynb](notebooks/04_rerank.ipynb) | Single best add-on. Costs latency |
| 05 | HyDE | [05_hyde.ipynb](notebooks/05_hyde.ipynb) | Helps when query and doc language differ |
| 06 | Multi-query decomposition | [06_multi_query.ipynb](notebooks/06_multi_query.ipynb) | Helps ambiguous queries. Doubles cost |
| 07 | Contextual retrieval (Anthropic) | [07_contextual.ipynb](notebooks/07_contextual.ipynb) | For chunks that lose meaning out of context. One-time indexing cost |
| 08 | Metadata + self-query | [08_self_query.ipynb](notebooks/08_self_query.ipynb) | Needed when corpus has structure |
| 09 | Multi-hop retrieval | [09_multi_hop.ipynb](notebooks/09_multi_hop.ipynb) | For chained-fact questions |
| 10 | Agentic RAG | [10_agentic.ipynb](notebooks/10_agentic.ipynb) | Most flexible. Hardest to debug |

Each pattern is both a notebook, which includes a "Where this pattern FAILS" section, and an
importable function in `recipes/<pattern>.py`. To use one in your own
project, copy that file plus the shared modules it imports (`recipes/store.py`, `dense_index.py`,
`embeddings.py`, `llm.py`, and for hybrid patterns `bm25.py`/`hybrid.py`) and the `prompts/`
folder -- this repo is a recipe collection, not an installable library.

## Which pattern should I use?

- **General default:** hybrid retrieval + cross-encoder rerank (patterns 03 + 04) -- strong,
  low-surprise baseline for most corpora.
- **Jargon-heavy corpora** (queries phrased very differently from your documents' language):
  HyDE (pattern 05).
- **Chunks that lose meaning in isolation** (pronouns, "the model above"): contextual retrieval
  (pattern 07) as a preprocessing step under whichever pattern you pick.
- **Small corpora** (under ~200 pages): the long-context baseline (00b) can beat retrieval
  entirely, with none of the engineering overhead.

The full decision tree lives in [`docs/choosing.md`](docs/choosing.md).

---

## Retrieval leaderboard 🏆

Every retrieval pattern that needs no LLM, scored on the full eval set with local models
(`BAAI/bge-small-en-v1.5` embeddings, `BAAI/bge-reranker-v2-m3` reranker). No API key, and CI
re-computes this table whenever the corpus, the eval set or the retrieval code changes, and
fails if it drifts from what is committed.

<!-- retrieval-leaderboard:start -->
| rank | pattern | hit@3 | hit@10 | mrr | recall@10 | mrr_vs_top | p50_ms |
|---|---|---|---|---|---|---|---|
| 1 | 03+04_hybrid_rerank_headers | 0.864 [0.773, 0.939] | 0.939 [0.879, 0.985] | 0.812 [0.729, 0.887] | 0.924 [0.864, 0.977] | -- | 23986.5 |
| 2 | 03+04_hybrid_rerank_embed_bge_base | 0.864 [0.773, 0.939] | 0.939 [0.879, 0.985] | 0.805 [0.723, 0.884] | 0.924 [0.864, 0.977] | -0.006 [-0.024, +0.006] (tie) | 27247.6 |
| 3 | 03+04_hybrid_rerank | 0.864 [0.773, 0.939] | 0.924 [0.864, 0.985] | 0.802 [0.718, 0.881] | 0.917 [0.848, 0.977] | -0.009 [-0.028, +0.003] (tie) | 24032.7 |
| 4 | 03+04_hybrid_rerank_bge_base | 0.848 [0.758, 0.924] | 0.924 [0.864, 0.985] | 0.782 [0.697, 0.858] | 0.917 [0.848, 0.977] | -0.030 [-0.091, +0.026] (tie) | 4936.9 |
| 5 | 04_bm25_rerank | 0.833 [0.742, 0.924] | 0.879 [0.803, 0.955] | 0.780 [0.687, 0.869] | 0.864 [0.780, 0.939] | -0.032 [-0.075, -0.003] | 25250.4 |
| 6 | 02_bm25_normalized | 0.803 [0.712, 0.894] | 0.864 [0.773, 0.939] | 0.754 [0.658, 0.846] | 0.841 [0.750, 0.917] | -0.058 [-0.122, +0.004] (tie) | 1.1 |
| 7 | 02_bm25 | 0.788 [0.682, 0.879] | 0.864 [0.773, 0.939] | 0.725 [0.622, 0.826] | 0.841 [0.750, 0.917] | -0.087 [-0.163, -0.019] | 2.0 |
| 8 | 03+04_hybrid_rerank_minilm_l6 | 0.788 [0.682, 0.879] | 0.939 [0.879, 0.985] | 0.711 [0.619, 0.801] | 0.924 [0.864, 0.977] | -0.100 [-0.179, -0.032] | 748.6 |
| 9 | 02_bm25_rm3 | 0.742 [0.636, 0.848] | 0.909 [0.833, 0.970] | 0.682 [0.589, 0.776] | 0.902 [0.826, 0.970] | -0.130 [-0.214, -0.056] | 6.7 |
| 10 | 03_hybrid_rrf | 0.758 [0.652, 0.864] | 0.939 [0.879, 0.985] | 0.674 [0.580, 0.764] | 0.932 [0.871, 0.985] | -0.137 [-0.214, -0.064] | 27.3 |
| 11 | 01_naive_dense_embed_bge_base | 0.773 [0.667, 0.864] | 0.894 [0.818, 0.955] | 0.662 [0.566, 0.749] | 0.879 [0.803, 0.947] | -0.149 [-0.235, -0.059] | 111.4 |
| 12 | 01_naive_dense | 0.712 [0.591, 0.818] | 0.833 [0.742, 0.909] | 0.609 [0.509, 0.703] | 0.818 [0.727, 0.902] | -0.203 [-0.291, -0.109] | 18.8 |
<!-- retrieval-leaderboard:end -->

Columns: hit@k is whether any relevant chunk is in the top k; MRR is the reciprocal rank of the
first relevant chunk; recall@10 is the fraction of the pieces of evidence a question needs that appear
in the top 10 (a piece counts as found once any chunk holding it is retrieved), which is what
separates patterns on the multi-hop questions. Brackets are 95% bootstrap confidence
intervals. mrr_vs_top is each pattern's MRR minus the top pattern's, with an interval bootstrapped
over the per-question differences; "(tie)" means the eval set cannot tell the two apart. Every model runs
on CPU, so the table reproduces exactly on any machine and p50_ms is per-query CPU latency
(a GPU makes the reranked rows much faster). Reproduce it with:

```bash
uv run python evals/retrieval_leaderboard.py
```

The same patterns by question category, as MRR / hit@10, with each category's question count in
the header:

<!-- retrieval-by-category:start -->
| pattern | keyword (24) | paraphrase (24) | multi_hop (9) | filter (9) |
|---|---|---|---|---|
| 03+04_hybrid_rerank_headers | 0.967 / 1.000 | 0.788 / 0.917 | 0.551 / 0.889 | 0.722 / 0.889 |
| 03+04_hybrid_rerank_embed_bge_base | 0.967 / 1.000 | 0.788 / 0.917 | 0.485 / 0.889 | 0.741 / 0.889 |
| 03+04_hybrid_rerank | 0.967 / 1.000 | 0.788 / 0.917 | 0.463 / 0.778 | 0.741 / 0.889 |
| 03+04_hybrid_rerank_bge_base | 0.943 / 1.000 | 0.710 / 0.917 | 0.583 / 0.778 | 0.741 / 0.889 |
| 04_bm25_rerank | 0.967 / 1.000 | 0.740 / 0.833 | 0.444 / 0.667 | 0.722 / 0.889 |
| 02_bm25_normalized | 0.967 / 1.000 | 0.685 / 0.792 | 0.444 / 0.667 | 0.678 / 0.889 |
| 02_bm25 | 0.911 / 1.000 | 0.682 / 0.792 | 0.444 / 0.667 | 0.625 / 0.889 |
| 03+04_hybrid_rerank_minilm_l6 | 0.882 / 1.000 | 0.706 / 0.958 | 0.414 / 0.778 | 0.569 / 0.889 |
| 02_bm25_rm3 | 0.906 / 1.000 | 0.605 / 0.958 | 0.398 / 0.667 | 0.571 / 0.778 |
| 03_hybrid_rrf | 0.837 / 1.000 | 0.599 / 0.958 | 0.494 / 0.778 | 0.624 / 0.889 |
| 01_naive_dense_embed_bge_base | 0.920 / 1.000 | 0.601 / 0.917 | 0.383 / 0.778 | 0.417 / 0.667 |
| 01_naive_dense | 0.737 / 0.958 | 0.578 / 0.833 | 0.565 / 0.778 | 0.393 / 0.556 |
<!-- retrieval-by-category:end -->

Per-question ranks for every pattern are one flag away (`--per-question ranks.jsonl`), and the
same numbers live in [`outputs/retrieval_leaderboard.md`](outputs/retrieval_leaderboard.md).

## Generation and judge metrics

[`notebooks/11_leaderboard.ipynb`](notebooks/11_leaderboard.ipynb) scores all 10 patterns plus
the two baselines end to end: retrieval metrics, LLM-judged faithfulness, answer relevance and
citation accuracy, filter accuracy for the self-query pattern, p50/p95 latency, and cost per query.
It needs `OPENAI_API_KEY` (embeddings, generation, judging) and `ANTHROPIC_API_KEY` (pattern 07's
contextualization step), and writes `outputs/leaderboard.md` and `outputs/leaderboard.png`. Judge
calls are cached on disk, so re-running after a change re-bills only what changed.

---

## Quick start

```bash
git clone https://github.com/rajeshm71/rag-recipes && cd rag-recipes
uv sync
cp .env.example .env   # fill in OPENAI_API_KEY (and ANTHROPIC_API_KEY for pattern 07)
jupyter lab notebooks/
```

## Appendices

| Notebook | What it studies |
|---|---|
| [00: No-RAG baseline](notebooks/00_baseline_no_rag.ipynb) | Same eval set, no retrieval, parametric memory only |
| [00b: Long-context baseline](notebooks/00b_long_context_baseline.ipynb) | Stuff the whole corpus into context instead of retrieving |
| [A1: Chunking study](notebooks/A1_chunking_study.ipynb) | Fixed-256/512/1024, semantic, document-aware, late chunking, retrieval held constant |
| [A2: Embedding swap](notebooks/A2_embedding_swap.ipynb) | `text-embedding-3-small` vs. `voyage-4` vs. local `bge-large-en-v1.5`, retrieval held constant |

---

## How the eval works

- **Corpus:** [`corpus/corpus.jsonl`](corpus/corpus.jsonl) -- 333 chunks from 18 arXiv papers
  listed in `cs.CL`, `cs.LG` or `cs.AI`, 11 to 20 chunks per paper. Each chunk records every arXiv
  category its paper is listed in (`categories`, primary first). Body text only (everything before the
  references), 512-token chunks with a 64-token overlap on paragraph boundaries, and a `section`
  label derived from each paper's own headings. Built by
  [`corpus/build_from_fulltext.py`](corpus/build_from_fulltext.py) from the committed full texts
  and shipped pre-built, so there is no download step.
- **Eval set:** [`evals/qa_set.jsonl`](evals/qa_set.jsonl) -- 66 hand-authored questions: 24
  keyword, 24 paraphrase, 9 multi-hop (a fact from each of two papers required), and 9
  filter-dependent (the topic is shared by papers in different arXiv categories, so only the category
  constraint picks the right paper). Most target a body chunk
  whose answer is not in the paper's abstract, so a pattern has to find the right chunk, not just
  the right paper. A question can list its `evidence`: one group of chunk ids per piece of evidence
  the answer needs, each group holding every chunk that supplies that piece; `relevant_chunk_ids` is
  the union of the groups. [`evals/validate_qa.py`](evals/validate_qa.py) checks these properties
  (labels exist, multi-hop spans two papers, the filter is needed, labels contain the answer) and
  runs in CI.
- **Metrics:** hit@3, hit@10, MRR, recall@10 (deterministic), faithfulness/answer
  relevance/citation accuracy (LLM-as-judge), p50/p95 latency, $/query (generation cost only), eval
  cost (generation plus judges) -- every quality metric reported with a 95% bootstrap confidence
  interval (1000 resamples). See [`evals/metrics.py`](evals/metrics.py).

---

## Non-goals

Out of scope for this repo: multimodal RAG (images, tables inside PDFs), Graph RAG, fine-tuning
embeddings, production infrastructure (drift monitoring, feature stores, online evals),
serving/streaming benchmarks.

## Contributing and license

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to use this repo, report a bug, or add a new
pattern. Licensed under [MIT](LICENSE).
