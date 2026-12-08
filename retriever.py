"""
StudyPilot AI - Unified Retriever Interface
"""

from __future__ import annotations
import re

try:
    from retrieval.hybrid_retriever import HybridRetriever
    _HYBRID_AVAILABLE = True
except Exception:
    _HYBRID_AVAILABLE = False

_CACHED_INDEX_KEY = None
_CACHED_RETRIEVER = None


def _get_or_build_retriever(knowledge_base):
    global _CACHED_INDEX_KEY, _CACHED_RETRIEVER
    first_txt = knowledge_base[0].get("text", "")[:60] if knowledge_base else ""
    last_txt = knowledge_base[-1].get("text", "")[:60] if knowledge_base else ""
    key = (len(knowledge_base), first_txt, last_txt)
    if _CACHED_RETRIEVER is None or _CACHED_INDEX_KEY != key:
        _CACHED_RETRIEVER = HybridRetriever(knowledge_base)
        _CACHED_INDEX_KEY = key
    return _CACHED_RETRIEVER


def search_knowledge_base_with_meta(knowledge_base, query, top_k=3):
    if not isinstance(query, str) or not query.strip() or not knowledge_base or top_k <= 0:
        return {"results": [], "crag_status": "empty", "rewritten_query": None}

    if _HYBRID_AVAILABLE:
        try:
            retriever = _get_or_build_retriever(knowledge_base)
            return retriever.search(query, top_k=top_k)
        except Exception:
            pass

    words = [w for w in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(w) > 2]
    scored = []
    for rec in knowledge_base:
        text_l = rec.get("text", "").lower()
        hits = sum(1 for w in set(words) if re.search(r"\b" + re.escape(w) + r"\b", text_l))
        if hits > 0:
            item = dict(rec)
            item["score"] = round((hits / max(len(set(words)), 1)) * 100, 1)
            item["crag_status"] = "fallback_lexical"
            scored.append(item)
    scored.sort(key=lambda item: item["score"], reverse=True)
    return {"results": scored[:top_k], "crag_status": "fallback_lexical", "rewritten_query": None}


def search_knowledge_base(knowledge_base, query, top_k=3):
    return search_knowledge_base_with_meta(knowledge_base, query, top_k=top_k)["results"]
