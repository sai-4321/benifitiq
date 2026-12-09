"""Hybrid retrieval = vector search (meaning) + BM25 keyword search (exact terms),
merged with Reciprocal Rank Fusion (RRF).

Why both?
- Vector search finds "walker" when the question says "mobility aid".
- BM25 finds exact terms embeddings blur: "Part B", "63 days", "DME", form numbers.
RRF score for a chunk = sum over retrievers of 1 / (60 + rank). It needs no score
normalisation, which is why Amazon OpenSearch (hybrid search) offers the same formula for hybrid queries.

Full flow (BIQ-20):
  1. metadata filter  - optionally restrict both searches to the booklets that fit the question
  2. hybrid search    - vector + BM25, fused with RRF
  3. backfill         - if the filter left fewer than top_k hits, add unfiltered hits (never return less)
  4. rerank           - optionally re-score the top RERANK_CANDIDATES with a cross-encoder / LLM
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from langsmith import traceable
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.core.logging_config import get_logger
from app.rag.chunker import load_chunks
from app.rag.filters import allowed_sources
from app.rag.reranker import NoReranker, Reranker
from app.rag.vector_store import ChromaStore

log = get_logger(__name__)
RRF_K = 60

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "be", "to", "of", "and", "or", "in", "on", "for", "with", "does",
    "do", "what", "how", "when", "who", "which", "my", "i", "me", "it", "this", "that", "can", "if", "by",
    "at", "as", "from", "your", "you", "will", "should", "would", "about", "there", "their", "they",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def rrf_fuse(ranked_lists: dict[str, list[str]], k: int = RRF_K) -> list[tuple[str, float, dict[str, int]]]:
    """ranked_lists = {"vector": [id1, id2...], "bm25": [...]} -> [(id, score, {retriever: rank})] best first."""
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ids in ranked_lists.items():
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(cid, {})[name] = rank
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(cid, round(score, 6), ranks[cid]) for cid, score in ordered]


class HybridRetriever:
    def __init__(self, chunks: list[dict], store: ChromaStore | None, candidates: int = 20,
                 reranker: Reranker | None = None, rerank_candidates: int = 15):
        if not chunks:
            raise ValueError("No chunks loaded - run: python scripts/ingest.py")
        self.chunks = chunks
        self.by_id = {c["id"]: c for c in chunks}
        self.sources = sorted({c["source"] for c in chunks})
        self.store = store
        self.candidates = candidates
        self.reranker: Reranker = reranker or NoReranker()
        self.rerank_candidates = rerank_candidates
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    @classmethod
    def from_disk(cls, chunks_file: Path, store: ChromaStore | None, **kwargs) -> HybridRetriever:
        if not chunks_file.exists():
            raise FileNotFoundError(f"{chunks_file} not found - run: python scripts/ingest.py")
        return cls([c.to_dict() for c in load_chunks(chunks_file)], store, **kwargs)

    def bm25_search(self, query: str, n: int, sources: list[str] | None = None) -> list[str]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        allowed = set(sources) if sources is not None else None
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[str] = []
        for i in ranked:
            if scores[i] <= 0 or len(out) >= n:
                break
            if allowed is None or self.chunks[i]["source"] in allowed:
                out.append(self.chunks[i]["id"])
        return out

    def vector_search(self, query: str, n: int, sources: list[str] | None = None) -> list[str]:
        if self.store is None:
            return []
        try:
            where = {"source": {"$in": sources}} if sources is not None else None
            return [hit["id"] for hit in self.store.query(query, n, where=where)]
        except Exception as exc:  # noqa: BLE001 - keyword search still works if embeddings fail
            log.warning("Vector search failed, using keyword-only results: %s", exc)
            return []

    def _fused(self, query: str, sources: list[str] | None) -> list[tuple[str, float, dict[str, int]]]:
        return rrf_fuse({"vector": self.vector_search(query, self.candidates, sources),
                         "bm25": self.bm25_search(query, self.candidates, sources)})

    @traceable(name="hybrid_retrieve", run_type="retriever")
    def retrieve(self, query: str, top_k: int = 5, categories: list[str] | None = None) -> list[dict]:
        """categories (from app.rag.filters.infer_categories) restricts the search; None = whole index."""
        pool = max(top_k, self.rerank_candidates if self.reranker.name != "none" else top_k)
        sources = allowed_sources(self.sources, categories)
        fused = self._fused(query, sources)
        filtered_ids = {cid for cid, _, _ in fused}
        if sources is not None and len(fused) < pool:
            # Backfill: the filter left too few hits, so top up from the unfiltered search.
            fused += [hit for hit in self._fused(query, None) if hit[0] not in filtered_ids]

        candidates = []
        for cid, score, ranks in fused[:pool]:
            chunk = self.by_id.get(cid)
            if chunk is None:
                continue
            candidates.append({**chunk, "rrf_score": score, "vector_rank": ranks.get("vector"),
                               "bm25_rank": ranks.get("bm25"),
                               "filter_match": sources is None or cid in filtered_ids})
        return self.reranker.rerank(query, candidates, top_k)


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    from app.llm_factory import get_embeddings

    s = get_settings()
    store = ChromaStore(s.chroma_path, get_embeddings())
    from app.rag.reranker import get_reranker

    retriever = HybridRetriever.from_disk(s.chunks_file, store, reranker=get_reranker(),
                                          rerank_candidates=s.rerank_candidates)
    log.info("Retriever ready: %d chunks (vector index has %d), reranker=%s", len(retriever.chunks),
             store.count(), retriever.reranker.name)
    return retriever
