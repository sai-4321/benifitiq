"""BIQ-20: metadata filtering + reranking. No AWS calls: fake LLM / fake Bedrock client."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.rag.filters import allowed_sources, category_of, infer_categories
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.reranker import BedrockReranker, LLMReranker, NoReranker, get_reranker
from tests.conftest import make_llm

GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "golden_dataset.jsonl"


# ---------------------------------------------------------------- filters
@pytest.mark.parametrize("question,service,expected", [
    ("What is the Part D late enrollment penalty?", None, ["drugs", "general"]),
    ("How often does Medicare cover a screening mammogram?", None, ["general", "preventive"]),
    ("Does Medicare pay for a walker?", None, ["dme", "general"]),
    ("Does [MEMBER_ID_1] need prior auth for this?", "durable_medical_equipment", ["dme", "general"]),
    ("Are flu shots and prescription drugs covered?", None, ["drugs", "general", "preventive"]),
    ("What does Medicare Part A cover?", None, None),
])
def test_infer_categories(question, service, expected):
    assert infer_categories(question, service) == expected


def test_whole_words_only():
    # "shotgun" is not a shot, "drugstore" is not "drug(s)" as a whole word
    assert infer_categories("What is a shotgun approach to enrollment?") is None


def test_category_of_and_allowed_sources():
    assert category_of("11109-your-guide-to-medicare-prescription-drug-coverage.pdf") == "drugs"
    assert category_of("99999-unknown.pdf") == "general"  # unknown docs are never filtered out
    srcs = ["10050-Medicare-and-You.pdf", "11045-medicare-coverage-of-dme.pdf",
            "10110-Your-Guide-to-Medicare-Preventive-Services.pdf"]
    assert allowed_sources(srcs, None) is None
    assert allowed_sources(srcs, ["dme", "general"]) == ["10050-Medicare-and-You.pdf",
                                                          "11045-medicare-coverage-of-dme.pdf"]


def test_filter_never_excludes_an_expected_golden_source():
    """Safety net for the rules: on every golden question, the filter keeps the documents the answer needs."""
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        cats = infer_categories(row["question"])
        if cats is None:
            continue
        for src in row.get("expected_sources") or []:
            assert category_of(src) in cats, f"{row['id']}: filter {cats} would drop {src}"


# ---------------------------------------------------------------- retriever with filter
def test_filter_restricts_bm25_and_vector(retriever):
    ids = retriever.bm25_search("penalty coverage medicare", 10, sources=["11109-your-guide-to-medicare-"
                                                                           "prescription-drug-coverage.pdf"])
    assert ids == ["11109-p8-c2"]
    vec = retriever.vector_search("coverage", 10, sources=["11045-medicare-coverage-of-dme.pdf"])
    assert vec == ["11045-p3-c0"]
    assert retriever.vector_search("coverage", 10, sources=[]) == []


def test_filtered_results_come_first_then_backfill(retriever):
    hits = retriever.retrieve("drug coverage penalty", top_k=5, categories=["drugs", "general"])
    assert len(hits) == 5  # the filter allows 3 chunks; backfill tops up to top_k
    in_filter = [h for h in hits if h["filter_match"]]
    assert {h["source"].split("-")[0] for h in in_filter} <= {"10050", "11109"}
    assert hits[0]["filter_match"] is True
    first_backfill = next(i for i, h in enumerate(hits) if not h["filter_match"])
    assert all(h["filter_match"] for h in hits[:first_backfill])


def test_no_filter_is_the_old_behaviour(retriever):
    hits = retriever.retrieve("Part B durable medical equipment", top_k=3)
    assert all(h["filter_match"] for h in hits)
    assert all(h.get("rerank_score") is None for h in hits)


# ---------------------------------------------------------------- rerankers
CHUNKS = [{"id": f"c{i}", "text": t, "source": "10050-Medicare-and-You.pdf", "page": i}
          for i, t in enumerate(["Part A covers hospital stays.", "Mammograms every 12 months.",
                                 "Walkers are DME."])]


def test_no_reranker_keeps_order():
    assert [c["id"] for c in NoReranker().rerank("q", CHUNKS, 2)] == ["c0", "c1"]


def test_llm_reranker_reorders_by_score():
    llm = make_llm({"scores": [{"index": 0, "score": 0}, {"index": 1, "score": 3}, {"index": 2, "score": 1}]})
    out = LLMReranker(llm=llm).rerank("How often are mammograms covered?", CHUNKS, 2)
    assert [c["id"] for c in out] == ["c1", "c2"]
    assert out[0]["rerank_score"] == 3.0


def test_llm_reranker_fails_safe_to_rrf_order():
    out = LLMReranker(llm=make_llm("not json", "still not json")).rerank("q", CHUNKS, 3)
    assert [c["id"] for c in out] == ["c0", "c1", "c2"]


class FakeRerankClient:
    def __init__(self, results=None, error=None):
        self.results, self.error, self.calls = results or [], error, []

    def rerank(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return {"results": self.results}


def test_bedrock_reranker_request_and_order():
    client = FakeRerankClient([{"index": 2, "relevanceScore": 0.91}, {"index": 0, "relevanceScore": 0.12}])
    out = BedrockReranker("cohere.rerank-v3-5:0", "us-east-1", client=client).rerank("walker", CHUNKS, 2)
    assert [c["id"] for c in out] == ["c2", "c0"]
    call = client.calls[0]
    cfg = call["rerankingConfiguration"]["bedrockRerankingConfiguration"]
    assert cfg["modelConfiguration"]["modelArn"] == "arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0"
    assert cfg["numberOfResults"] == 2
    assert call["queries"][0]["textQuery"]["text"] == "walker"
    assert len(call["sources"]) == 3


def test_bedrock_reranker_fails_safe():
    client = FakeRerankClient(error=RuntimeError("AccessDeniedException"))
    out = BedrockReranker("cohere.rerank-v3-5:0", "us-east-1", client=client).rerank("q", CHUNKS, 2)
    assert [c["id"] for c in out] == ["c0", "c1"]


def test_retriever_reranks_a_bigger_candidate_pool(sample_chunks, retriever):
    seen = {}

    class Spy:
        name = "spy"

        def rerank(self, query, chunks, top_n):
            seen["n"] = len(chunks)
            return list(reversed(chunks))[:top_n]

    r = HybridRetriever(sample_chunks, retriever.store, reranker=Spy(), rerank_candidates=4)
    hits = r.retrieve("Medicare covers durable medical equipment and mammograms", top_k=2)
    assert seen["n"] == 4 and len(hits) == 2


def test_get_reranker_from_settings(set_settings):
    get_reranker.cache_clear()
    try:
        for value, cls in (("none", NoReranker), ("llm", LLMReranker), ("bedrock", BedrockReranker)):
            set_settings(reranker=value)
            get_reranker.cache_clear()
            assert isinstance(get_reranker(), cls)
    finally:
        get_reranker.cache_clear()


# ---------------------------------------------------------------- end to end
def test_api_response_shows_filter(wire_graph):
    from app import pipeline

    wire_graph({"intent": "policy", "service": None, "reason": "x"},
               {"answer": "Mammograms are covered every 12 months.",
                "citations": [{"chunk_id": "10110-p15-c1", "source": "x", "page": 15, "quote": "once every 12"}],
                "confidence": 0.9})
    resp, _ = pipeline.ask("How often is a screening mammogram covered?", use_cache=False)
    assert resp.doc_filter == ["general", "preventive"]
    assert resp.sources_considered[0].filter_match is True


def test_filtering_can_be_switched_off(wire_graph, set_settings):
    from app import pipeline

    set_settings(metadata_filtering=False)
    wire_graph({"intent": "policy", "service": None, "reason": "x"},
               {"answer": "Covered.", "citations": [], "confidence": 0.2})
    resp, _ = pipeline.ask("How often is a screening mammogram covered?", use_cache=False)
    assert resp.doc_filter is None
