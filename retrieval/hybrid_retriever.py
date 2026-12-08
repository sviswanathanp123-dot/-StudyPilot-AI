"""
StudyPilot AI - Advanced Hybrid Retrieval & Corrective RAG (CRAG)
"""

from __future__ import annotations
import operator
import os
import re
import numpy as np
from rank_bm25 import BM25Okapi

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_EMBED_MODEL = None
_RERANK_MODEL = None


def _get_embedder():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer
        try:
            _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


def _get_reranker():
    global _RERANK_MODEL
    if _RERANK_MODEL is None:
        from sentence_transformers import CrossEncoder
        try:
            _RERANK_MODEL = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
        except Exception:
            _RERANK_MODEL = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _RERANK_MODEL


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())


def _rewrite_query(query: str) -> str:
    stop = {
        "what", "is", "are", "the", "a", "an", "in", "of", "to", "for",
        "and", "or", "how", "why", "can", "you", "explain", "tell", "me",
        "about", "give", "please", "define", "describe", "with", "example"
    }
    tokens = [w for w in _tokenize(query) if w not in stop and len(w) > 2]
    return " ".join(tokens) if tokens else query


class HybridRetriever:
    def __init__(self, knowledge_base: list[dict]):
        self.records = [
            r for r in (knowledge_base or [])
            if isinstance(r, dict) and r.get("text", "").strip()
        ]
        self.corpus_texts = [r["text"] for r in self.records]

        if not self.records:
            self.bm25 = None
            self.embeddings = None
            return

        tokenized_corpus = [_tokenize(t) for t in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        embedder = _get_embedder()
        self.embeddings = embedder.encode(self.corpus_texts, normalize_embeddings=True)

    def _single_pass_retrieve(self, query: str, candidate_k: int = 8) -> list[tuple[int, float]]:
        n = len(self.records)
        if n == 0:
            return []

        q_tokens = _tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(n)
        bm25_ranks = np.argsort(np.argsort(-bm25_scores))

        embedder = _get_embedder()
        q_emb = embedder.encode(query, normalize_embeddings=True)
        sem_scores = np.dot(self.embeddings, q_emb)
        sem_ranks = np.argsort(np.argsort(-sem_scores))

        rrf_k = 60.0
        rrf_scores = {}
        for idx in range(n):
            score = (1.0 / (rrf_k + bm25_ranks[idx] + 1)) + (1.0 / (rrf_k + sem_ranks[idx] + 1))
            rrf_scores[idx] = float(score)

        ranked = sorted(rrf_scores.items(), key=operator.itemgetter(1), reverse=True)
        return ranked[:min(candidate_k, n)]

    def search(self, query: str, top_k: int = 3, min_confidence: float = -6.5) -> dict:
        if not query or not query.strip() or not self.records:
            return {"results": [], "crag_status": "empty", "rewritten_query": None}

        candidates = self._single_pass_retrieve(query, candidate_k=max(8, top_k * 3))
        reranker = _get_reranker()

        q_clean = query.strip()
        rerank_query = f"Explain {q_clean}" if len(q_clean.split()) <= 2 else q_clean
        pairs = [(rerank_query, self.corpus_texts[idx]) for idx, _ in candidates]
        ce_scores = reranker.predict(pairs)

        # Add exact-phrase lexical grounding bonus so short topic lookups rank accurately
        boosted = []
        q_low = q_clean.lower()
        for (idx, _), raw_s in zip(candidates, ce_scores):
            bonus = 2.5 if q_low in self.corpus_texts[idx].lower() else 0.0
            boosted.append((idx, float(raw_s) + bonus))

        scored_candidates = sorted(boosted, key=operator.itemgetter(1), reverse=True)
        best_score = scored_candidates[0][1] if scored_candidates else -99.0
        crag_status = "supported"
        rewritten_query = None

        if best_score < min_confidence:
            rewritten = _rewrite_query(query)
            if rewritten and rewritten.lower() != query.lower():
                rewritten_query = rewritten
                retry_candidates = self._single_pass_retrieve(rewritten, candidate_k=max(8, top_k * 3))
                retry_pairs = [(rewritten, self.corpus_texts[idx]) for idx, _ in retry_candidates]
                retry_scores = reranker.predict(retry_pairs)

                retry_ranked = sorted(
                    zip([idx for idx, _ in retry_candidates], [float(s) for s in retry_scores]),
                    key=operator.itemgetter(1),
                    reverse=True
                )
                if retry_ranked and retry_ranked[0][1] > best_score:
                    scored_candidates = retry_ranked
                    best_score = retry_ranked[0][1]
                    crag_status = "corrected"

        if best_score < min_confidence:
            return {
                "results": [],
                "crag_status": "insufficient_evidence",
                "rewritten_query": rewritten_query,
                "top_score": round(best_score, 3),
            }

        results = []
        for idx, ce_score in scored_candidates[:top_k]:
            rec = dict(self.records[idx])
            # Calibrated display confidence (maps [-6.5, +6.0] -> [45%, 99%])
            norm = (float(ce_score) + 6.5) / 12.5
            cal_conf = max(5.0, min(99.2, 40.0 + norm * 59.0))
            rec["score"] = round(cal_conf, 1)
            rec["raw_rerank_score"] = round(float(ce_score), 3)
            rec["crag_status"] = crag_status
            results.append(rec)

        return {
            "results": results,
            "crag_status": crag_status,
            "rewritten_query": rewritten_query,
            "top_score": round(best_score, 3),
        }
