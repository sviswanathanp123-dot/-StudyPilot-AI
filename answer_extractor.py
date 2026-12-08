"""
StudyPilot AI - Grounded Answer Synthesizer with Inline Citations
"""

from __future__ import annotations
import re


def extract_relevant_section(text, query):
    """Extract the most relevant Q-numbered or topical block from a chunk."""
    pattern = r"(Q\d+\.\s.*?)(?=Q\d+\.\s|$)"
    sections = re.findall(pattern, text or "", flags=re.IGNORECASE | re.DOTALL)
    if not sections:
        return (text or "").strip()

    query_words = [
        w for w in re.findall(r"[a-zA-Z0-9]+", (query or "").lower())
        if len(w) > 2
    ]
    best_section = next(iter(sections))
    best_score = -1

    for section in sections:
        s_low = section.lower()
        score = sum(len(re.findall(r"\b" + re.escape(w) + r"\b", s_low)) for w in query_words)
        if score > best_score:
            best_score = score
            best_section = section

    return best_section.strip()


def synthesize_grounded_answer(results: list[dict], query: str) -> str:
    """Synthesize a structured, citation-backed tutor response from top retrieved chunks."""
    if not results:
        return "I could not find sufficient supporting evidence in your uploaded study materials."

    primary = next(iter(results))
    primary_excerpt = extract_relevant_section(primary.get("text", ""), query)
    src = primary.get("source", "Uploaded Material")
    loc = primary.get("location") or primary.get("page") or "1"
    loc_type = str(primary.get("location_type", "Page") or "Page").capitalize()

    key_points = []
    seen = set()
    for res in results:
        excerpt = extract_relevant_section(res.get("text", ""), query)
        r_src = res.get("source", "Material")
        r_loc = res.get("location") or res.get("page") or "1"
        sentences = re.split(r"(?<=[.!?])\s+", excerpt)
        for s in sentences:
            clean_s = s.strip()
            if 30 <= len(clean_s) <= 220 and clean_s.lower() not in seen:
                seen.add(clean_s.lower())
                key_points.append(f"- {clean_s} *[{r_src}, {loc_type} {r_loc}]*")
            if len(key_points) >= 4:
                break
        if len(key_points) >= 4:
            break

    bullets_block = "\n".join(key_points) if key_points else f"- {primary_excerpt[:300]} *[{src}, {loc_type} {loc}]*"

    return (
        f"### 📖 Grounded Explanation\n"
        f"{primary_excerpt}\n\n"
        f"### 🔑 Key Takeaways & Citations\n"
        f"{bullets_block}\n\n"
        f"**Primary Reference:** `{src}` ({loc_type} {loc}) | "
        f"**Retrieval Confidence:** `{primary.get('score', 'N/A')}%`"
    )
