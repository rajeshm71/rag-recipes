"""evals/retrieval_leaderboard.py end to end on a fixture corpus with the
mock embedder and reranker: every row is produced, the table renders, and
--check's comparison ignores the latency column."""

import json
import time

import pytest

from evals.retrieval_leaderboard import (
    PATTERNS,
    README_BLOCKS,
    README_CATEGORY_END,
    README_CATEGORY_START,
    README_END,
    README_START,
    Pattern,
    SharedIndexes,
    build_retrievers,
    category_table,
    category_table_only,
    header_text,
    readme_table,
    render,
    run,
    score,
    strip_latency,
    table_only,
    write_readme_table,
)
from recipes.embeddings import MockEmbedder
from recipes.rerank import MockReranker

CORPUS = {
    "c1": {"chunk_id": "c1", "text": "Speculative decoding speeds up LLM inference."},
    "c2": {"chunk_id": "c2", "text": "Convolutional networks are used for image classification."},
    "c3": {"chunk_id": "c3", "text": "Reinforcement learning aligns model outputs with feedback."},
    "c4": {"chunk_id": "c4", "text": "Gradient descent optimizes neural network weights."},
}
QA = [
    {"qid": "q1", "question": "speculative decoding inference", "relevant_chunk_ids": ["c1"]},
    {"qid": "q2", "question": "image classification with convolutional networks", "relevant_chunk_ids": ["c2", "c4"]},
]


def test_every_pattern_row_is_scored():
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")
    assert list(retrievers) == [
        "01_naive_dense",
        "02_bm25",
        "02_bm25_normalized",
        "02_bm25_rm3",
        "03_hybrid_rrf",
        "04_bm25_rerank",
        "03+04_hybrid_rerank",
        "03+04_hybrid_rerank_headers",
        "03+04_hybrid_rerank_minilm_l6",
        "03+04_hybrid_rerank_bge_base",
        "01_naive_dense_embed_bge_base",
        "03+04_hybrid_rerank_embed_bge_base",
    ]
    row = score("02_bm25", retrievers["02_bm25"], QA)
    # BM25 ranks c1 first for q1 and c2 first for q2; c4 shares no terms
    # with q2, so recall@10 for q2 is 0.5 and the mean is 0.75.
    assert row.hit_at_3.mean == 1.0
    assert row.recall_at_10.mean == 0.75
    assert row.p50_latency_ms >= 0.0
    assert [r["first_relevant_rank"] for r in row.per_question] == [1, 1]
    assert row.per_question[1]["recall_at_10"] == 0.5


def test_render_and_strip_latency():
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")
    rows = [score(name, fn, QA) for name, fn in retrievers.items()]
    md = render(rows, len(QA), len(CORPUS), "mock", "mock")
    assert table_only(md).count("\n| ") == len(rows)  # one line per row after the header
    assert "p50_ms" in md
    stripped = strip_latency(md)
    assert "p50_ms" not in stripped
    # Different latencies, same scores: the comparable part must be equal.
    rows2 = [score(name, fn, QA) for name, fn in retrievers.items()]
    for r in rows2:
        r.p50_latency_ms += 123.4
    assert strip_latency(render(rows2, len(QA), len(CORPUS), "mock", "mock")) == stripped


def test_readme_table_round_trip(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n\n{README_START}\nold table\n{README_END}\n\noutro\n", encoding="utf-8")
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")
    rows = [score(name, fn, QA) for name, fn in retrievers.items()]
    md = render(rows, len(QA), len(CORPUS), "mock", "mock")

    write_readme_table(readme, table_only(md))

    text = readme.read_text(encoding="utf-8")
    assert text.startswith("intro\n\n") and text.endswith("\n\noutro\n")
    assert "old table" not in text
    assert readme_table(text) == table_only(md)
    assert readme_table("no markers here") is None


def test_run_on_files(tmp_path):
    corpus_path = tmp_path / "corpus.jsonl"
    qa_path = tmp_path / "qa.jsonl"
    corpus_path.write_text("\n".join(json.dumps(c) for c in CORPUS.values()) + "\n", encoding="utf-8")
    qa_path.write_text("\n".join(json.dumps(q) for q in QA) + "\n", encoding="utf-8")
    md, rows = run(corpus_path, qa_path, embedder=MockEmbedder(), reranker=MockReranker())
    assert len(rows) == len(PATTERNS)
    assert md.startswith("# Retrieval leaderboard")
    assert "2 questions, 4 chunks" in md


class _CountingReranker(MockReranker):
    def __init__(self):
        self.scored_pairs: list[tuple[str, str]] = []

    def rerank(self, query, candidates, top_k):
        self.scored_pairs += [(query, cid) for cid, _ in candidates]
        return super().rerank(query, candidates, top_k)


def test_rerank_rows_score_each_pair_once_and_keep_the_reranker_order():
    counting = _CountingReranker()
    retrievers = build_retrievers(CORPUS, MockEmbedder(), counting, "mock")
    question = QA[1]["question"]
    candidates = retrievers["03_hybrid_rrf"](question, 20)
    pairs = [(cid, CORPUS[cid]["text"]) for cid in candidates]
    expected = [r.chunk_id for r in MockReranker().rerank(question, pairs, top_k=3)]

    retrievers["04_bm25_rerank"](question, 3)
    assert retrievers["03+04_hybrid_rerank"](question, 3) == expected
    retrievers["03+04_hybrid_rerank"](question, 3)

    assert len(counting.scored_pairs) == len(set(counting.scored_pairs)) == len(candidates)


class _SlowReranker(MockReranker):
    SECONDS_PER_PAIR = 0.02

    def rerank(self, query, candidates, top_k):
        time.sleep(self.SECONDS_PER_PAIR * len(candidates))
        return super().rerank(query, candidates, top_k)


def test_reused_pairs_are_charged_to_the_rows_latency(tmp_path):
    # Hybrid offers every chunk as a candidate (4 per question); some of
    # those pairs were already scored by the BM25 + rerank row. The hybrid
    # row must still be charged for scoring all 4, not just the new ones.
    corpus_path = tmp_path / "corpus.jsonl"
    qa_path = tmp_path / "qa.jsonl"
    corpus_path.write_text("\n".join(json.dumps(c) for c in CORPUS.values()) + "\n", encoding="utf-8")
    qa_path.write_text("\n".join(json.dumps(q) for q in QA) + "\n", encoding="utf-8")

    _, rows = run(corpus_path, qa_path, embedder=MockEmbedder(), reranker=_SlowReranker())

    hybrid_rerank = next(r for r in rows if r.name == "03+04_hybrid_rerank")
    assert hybrid_rerank.p50_latency_ms >= len(CORPUS) * _SlowReranker.SECONDS_PER_PAIR * 1000


def test_p50_latency_uses_the_shared_percentile_definition(monkeypatch):
    # Four questions taking 1, 2, 3 and 4 ms: the median of an even count is
    # the mean of the two middle values (2.5), as evals/metrics.py reports
    # p50 everywhere else, not the upper middle value (3).
    ticks = iter([0.0, 0.001, 1.0, 1.002, 2.0, 2.003, 3.0, 3.004])
    monkeypatch.setattr("evals.retrieval_leaderboard.time.perf_counter", lambda: next(ticks))
    qa = [{"qid": f"q{i}", "question": f"q{i}", "relevant_chunk_ids": ["c1"]} for i in range(4)]

    row = score("fixed", lambda q, k: ["c1"], qa)

    assert row.p50_latency_ms == pytest.approx(2.5)


def test_render_shows_mrr_vs_top_with_ties_marked():
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")
    rows = [score(name, fn, QA) for name, fn in retrievers.items()]
    md = render(rows, len(QA), len(CORPUS), "mock", "mock")
    body = [line for line in table_only(md).splitlines() if line.startswith("| ") and not line.startswith("| rank")]

    assert "mrr_vs_top" in md
    assert body[0].split(" | ")[6] == "--"
    for line in body[1:]:
        cell = line.split(" | ")[6]
        assert cell.startswith(("+", "-"))
        # Two questions cannot separate any pattern from the top one.
        assert cell.endswith("(tie)")
    # The comparable part still drops only the latency column.
    assert "mrr_vs_top" in strip_latency(md) and "p50_ms" not in strip_latency(md)


QA_WITH_CATEGORIES = [
    {"qid": "q1", "category": "keyword", "question": "speculative decoding inference", "relevant_chunk_ids": ["c1"]},
    {"qid": "q2", "category": "keyword", "question": "gradient descent weights", "relevant_chunk_ids": ["c4"]},
    {"qid": "q3", "category": "paraphrase", "question": "pictures sorted by machines", "relevant_chunk_ids": ["c2"]},
]


def test_category_table_groups_questions_by_category():
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")
    row = score("02_bm25", retrievers["02_bm25"], QA_WITH_CATEGORIES)

    lines = category_table([row])

    # Known categories come first, in the fixed order, with their question counts.
    assert lines[0] == "| pattern | keyword (2) | paraphrase (1) |"
    # BM25 ranks both keyword targets first; the paraphrase shares no term with its target.
    assert lines[2] == "| 02_bm25 | 1.000 / 1.000 | 0.000 / 0.000 |"


def test_rendered_leaderboard_has_both_tables_and_keeps_the_category_table_comparable():
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")
    rows = [score(name, fn, QA_WITH_CATEGORIES) for name, fn in retrievers.items()]
    md = render(rows, len(QA_WITH_CATEGORIES), len(CORPUS), "mock", "mock")

    assert "## By question category" in md
    assert table_only(md).startswith("| rank |")
    assert category_table_only(md).startswith("| pattern | keyword (2) | paraphrase (1) |")
    # Only the main table loses its latency column; the category table's last
    # column (a category) must survive the comparison.
    stripped = strip_latency(md)
    assert "p50_ms" not in stripped
    assert category_table_only(md) in stripped


def test_readme_round_trip_for_both_tables(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        f"intro\n{README_START}\nold main\n{README_END}\nmiddle\n"
        f"{README_CATEGORY_START}\nold categories\n{README_CATEGORY_END}\noutro\n",
        encoding="utf-8",
    )
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")
    rows = [score(name, fn, QA_WITH_CATEGORIES) for name, fn in retrievers.items()]
    md = render(rows, len(QA_WITH_CATEGORIES), len(CORPUS), "mock", "mock")

    for start, end, fresh in README_BLOCKS:
        write_readme_table(readme, fresh(md), start, end)

    text = readme.read_text(encoding="utf-8")
    assert "old main" not in text and "old categories" not in text
    assert "\nmiddle\n" in text and text.endswith("outro\n")
    assert readme_table(text) == table_only(md)
    assert readme_table(text, README_CATEGORY_START, README_CATEGORY_END) == category_table_only(md)


def test_category_mrr_weighted_by_question_count_equals_the_main_mrr():
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")
    rows = [score(name, fn, QA_WITH_CATEGORIES) for name, fn in retrievers.items()]
    header, _, *body = category_table(rows)

    def cells(line):
        return [cell.strip() for cell in line.strip("|").split("|")][1:]

    counts = [int(h.rsplit("(", 1)[1].rstrip(")")) for h in cells(header)]
    for row, line in zip(rows, body):
        mrrs = [float(cell.split(" / ")[0]) for cell in cells(line)]
        weighted = sum(m * n for m, n in zip(mrrs, counts)) / sum(counts)
        assert weighted == pytest.approx(row.mrr.mean, abs=1e-3)


def test_category_table_shows_a_dash_for_a_row_without_that_category():
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")
    full = score("02_bm25", retrievers["02_bm25"], QA_WITH_CATEGORIES)
    partial = score("01_naive_dense", retrievers["01_naive_dense"], QA_WITH_CATEGORIES[:2])

    lines = category_table([full, partial])

    assert lines[3] == "| 01_naive_dense | " + lines[3].split(" | ")[1] + " | -- |"


def test_score_uses_evidence_groups_for_recall():
    # c2 and c4 are two copies of the same evidence: finding either is full recall.
    qa = [{"qid": "q1", "question": "image classification with convolutional networks",
           "relevant_chunk_ids": ["c2", "c4"], "evidence": [["c2", "c4"]]}]
    retrievers = build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock")

    row = score("02_bm25", retrievers["02_bm25"], qa)

    assert row.recall_at_10.mean == 1.0


def test_candidate_pool_lists_every_chunk_any_row_found(tmp_path):
    corpus_path = tmp_path / "corpus.jsonl"
    qa_path = tmp_path / "qa.jsonl"
    pool_path = tmp_path / "pool.jsonl"
    corpus = {cid: {**c, "paper_id": f"p{cid}", "section": "methods"} for cid, c in CORPUS.items()}
    corpus_path.write_text("\n".join(json.dumps(c) for c in corpus.values()) + "\n", encoding="utf-8")
    qa_path.write_text("\n".join(json.dumps(q) for q in QA) + "\n", encoding="utf-8")

    run(corpus_path, qa_path, embedder=MockEmbedder(), reranker=MockReranker(), pool_path=pool_path)

    pool = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines()]
    assert [entry["qid"] for entry in pool] == ["q1", "q2"]
    entry = pool[1]
    # Dense retrieval returns every chunk, so all four are candidates.
    assert {c["chunk_id"] for c in entry["candidates"]} == set(CORPUS)
    labelled = {c["chunk_id"] for c in entry["candidates"] if c["labelled"]}
    assert labelled == {"c2", "c4"}
    for c in entry["candidates"]:
        assert c["best_rank"] == min(c["found_by"].values())
        assert c["text"] == CORPUS[c["chunk_id"]]["text"]
    assert [c["best_rank"] for c in entry["candidates"]] == sorted(c["best_rank"] for c in entry["candidates"])


def _last_chunk_first(shared):
    """A toy row built from the shared indexes: BM25 order, reversed."""
    return lambda q, k: list(reversed(shared.bm25_search(q, len(shared.corpus_by_id))))[:k]


def test_a_registered_row_reaches_both_tables_and_the_pool(tmp_path):
    corpus_path = tmp_path / "corpus.jsonl"
    qa_path = tmp_path / "qa.jsonl"
    pool_path = tmp_path / "pool.jsonl"
    corpus = {cid: {**c, "paper_id": f"p{cid}"} for cid, c in CORPUS.items()}
    corpus_path.write_text("\n".join(json.dumps(c) for c in corpus.values()) + "\n", encoding="utf-8")
    qa_path.write_text("\n".join(json.dumps(q) for q in QA_WITH_CATEGORIES) + "\n", encoding="utf-8")
    patterns = (*PATTERNS, Pattern("99_reversed_bm25", _last_chunk_first))

    md, rows = run(
        corpus_path, qa_path, embedder=MockEmbedder(), reranker=MockReranker(), pool_path=pool_path, patterns=patterns
    )

    assert [r.name for r in rows] == [p.name for p in patterns]
    assert "| 99_reversed_bm25 |" in table_only(md)
    assert "| 99_reversed_bm25 |" in category_table_only(md)
    pool = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines()]
    assert any("99_reversed_bm25" in c["found_by"] for entry in pool for c in entry["candidates"])


def test_duplicate_row_names_are_rejected():
    patterns = (*PATTERNS, Pattern("02_bm25", lambda s: s.bm25_search))
    with pytest.raises(ValueError, match="02_bm25"):
        build_retrievers(CORPUS, MockEmbedder(), MockReranker(), "mock", patterns=patterns)


def test_header_text_puts_title_and_section_in_front():
    chunk = {"title": "Fast Decoding", "section": "related_work", "text": "Prior methods ..."}
    assert header_text(chunk) == "Paper: Fast Decoding. Section: related work.\n\nPrior methods ..."
    # The catch-all section label adds nothing; a chunk without either field is unchanged.
    assert header_text({**chunk, "section": "other"}) == "Paper: Fast Decoding.\n\nPrior methods ..."
    assert header_text({"text": "Prior methods ..."}) == "Prior methods ..."


TITLED = {
    "c1": {"chunk_id": "c1", "title": "Speculative Decoding at Scale", "section": "results", "text": "It is 2x faster."},
    "c2": {"chunk_id": "c2", "title": "Image Models", "section": "methods", "text": "We train a CNN."},
}


def test_headers_let_a_chunk_match_on_its_paper_title():
    plain = SharedIndexes(TITLED, MockEmbedder(), "mock", None)
    with_headers = {cid: {**c, "text": header_text(c)} for cid, c in TITLED.items()}
    headed = SharedIndexes(with_headers, MockEmbedder(), "mock", None)

    assert plain.bm25_search("speculative decoding speedup", 1) == []
    assert headed.bm25_search("speculative decoding speedup", 1) == ["c1"]


def test_headers_row_reranks_plain_text_and_shares_scores_with_hybrid_rerank():
    counting = _CountingReranker()
    seen_texts: list[str] = []
    original = counting.rerank

    def recording(query, candidates, top_k):
        seen_texts.extend(text for _, text in candidates)
        return original(query, candidates, top_k)

    counting.rerank = recording
    retrievers = build_retrievers(TITLED, MockEmbedder(), counting, "mock")
    question = "speculative decoding"

    retrievers["03+04_hybrid_rerank"](question, 2)
    scored_before = len(counting.scored_pairs)
    retrievers["03+04_hybrid_rerank_headers"](question, 2)

    # Both rows see the whole two-chunk corpus, so the headers row reuses every score.
    assert len(counting.scored_pairs) == scored_before == len(TITLED)
    assert not any(text.startswith("Paper:") for text in seen_texts)


def test_rows_with_their_own_cross_encoder_get_it_from_the_factory():
    built: list[tuple[str, int]] = []
    own = _CountingReranker()

    def reranker_for(name, max_length):
        built.append((name, max_length))
        return own

    shared = _CountingReranker()
    retrievers = build_retrievers(CORPUS, MockEmbedder(), shared, "mock", reranker_for=reranker_for)
    question = QA[0]["question"]

    retrievers["03+04_hybrid_rerank"](question, 3)
    retrievers["03+04_hybrid_rerank_minilm_l6"](question, 3)

    assert built == [("cross-encoder/ms-marco-MiniLM-L6-v2", 512), ("BAAI/bge-reranker-base", 512)]
    # Each cross-encoder scores the whole candidate list itself: no reuse across models.
    assert len(shared.scored_pairs) == len(own.scored_pairs) == len(CORPUS)


def test_every_real_model_is_built_on_cpu(tmp_path, monkeypatch):
    import evals.retrieval_leaderboard as lb

    devices: list[tuple[str, str | None]] = []

    class FakeEmbedder:
        def __init__(self, model_name, device=None):
            devices.append((model_name, device))

        def embed(self, texts, model):
            return MockEmbedder().embed(texts, model)

    class FakeCrossEncoder:
        def __init__(self, model_name="main", max_length=512, device=None):
            devices.append((model_name, device))

        def rerank(self, query, candidates, top_k):
            return MockReranker().rerank(query, candidates, top_k)

    monkeypatch.delenv("RAG_RECIPES_LLM", raising=False)
    monkeypatch.setattr(lb, "LocalEmbedder", FakeEmbedder)
    monkeypatch.setattr(lb, "CrossEncoderReranker", FakeCrossEncoder)
    corpus_path = tmp_path / "corpus.jsonl"
    qa_path = tmp_path / "qa.jsonl"
    corpus_path.write_text("\n".join(json.dumps(c) for c in CORPUS.values()) + "\n", encoding="utf-8")
    qa_path.write_text("\n".join(json.dumps(q) for q in QA) + "\n", encoding="utf-8")

    md, _ = run(corpus_path, qa_path)

    # The main embedder and the larger one (built once for its two rows),
    # the main cross-encoder, and both smaller ones.
    assert sorted(name for name, _ in devices) == sorted(
        [lb.LOCAL_EMBEDDING_MODEL, "BAAI/bge-base-en-v1.5", "main", "cross-encoder/ms-marco-MiniLM-L6-v2",
         "BAAI/bge-reranker-base"]
    )
    assert {device for _, device in devices} == {"cpu"}
    assert "All models run on CPU." in md


def test_rows_with_another_embedder_share_one_index_and_the_main_rerank():
    built: list[str] = []

    def embedder_for(name):
        built.append(name)
        return MockEmbedder()

    counting = _CountingReranker()
    retrievers = build_retrievers(CORPUS, MockEmbedder(), counting, "mock", embedder_for=embedder_for)
    question = QA[0]["question"]

    retrievers["03+04_hybrid_rerank"](question, 3)
    scored = len(counting.scored_pairs)
    retrievers["03+04_hybrid_rerank_embed_bge_base"](question, 3)

    assert built == ["BAAI/bge-base-en-v1.5"]
    # Both rows rerank the whole four-chunk corpus, so every score is reused.
    assert len(counting.scored_pairs) == scored == len(CORPUS)
