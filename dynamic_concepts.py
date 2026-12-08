"""
StudyPilot AI - Subject-Agnostic Concept, Prerequisite & MCQ Generator
Works on ANY uploaded document (textbooks, lecture slides, Q&A sheets, code PDFs).
"""

from __future__ import annotations
import re
from collections import Counter

STOP_CONCEPTS = {
    "introduction", "overview", "summary", "conclusion", "references",
    "table of contents", "contents", "chapter", "unit", "module",
    "example", "examples", "exercise", "exercises", "question", "questions",
    "answer", "answers", "solution", "solutions", "note", "notes", "page",
    "part", "section", "appendix", "index", "master pdf",
}

PREREQUISITE_CUES = [
    r"(?:requires|depends on|builds on|based on|prerequisite[s]?:?|before learning|first understand)\s+([A-Z][A-Za-z0-9\s\-]{2,40})",
    r"(?:using|via|through)\s+([A-Z][A-Za-z0-9\s\-]{2,35})",
]


def _clean_concept_label(raw: str) -> str:
    label = re.sub(r"^[\d\.\)\(\-\*•Q\s]+", "", raw or "").strip()
    label = re.sub(r"[:\-\–\—\.\,]+$", "", label).strip()
    label = re.split(
        r"\s+(?:Check whether|Print\s+[a-z]|Count\s+[a-z]|Demonstrate|Write\s+a|Find\s+[a-z]|Calculate\s+[a-z]|Add,\s+remove)",
        label,
        maxsplit=1,
    )[0].strip()
    label = re.sub(r"\s+", " ", label)
    if len(label) < 3 or len(label) > 48:
        return ""
    if label.lower() in STOP_CONCEPTS:
        return ""
    if any(ch in label for ch in ["{", "}", ";", "=", "(", ")", "[", "]", "/"]):
        return ""
    return label


def extract_concepts_from_chunks(chunks: list[dict], max_concepts: int = 30) -> list[str]:
    if not chunks:
        return []

    candidates: list[str] = []
    seen_lower: set[str] = set()

    def add_candidate(raw_label: str):
        clean = _clean_concept_label(raw_label)
        if not clean:
            return
        low = clean.lower()
        if low not in seen_lower:
            seen_lower.add(low)
            candidates.append(clean)

    for chunk in chunks:
        text = chunk.get("text", "")
        if not text.strip():
            continue

        for match in re.finditer(r"Q\d+\.\s*([A-Z][A-Za-z0-9\s\-]{2,45})", text):
            add_candidate(match.group(1))

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if len(stripped) <= 55 and re.match(r"^(?:\d+[\.\)]\s*)?[A-Z][A-Za-z0-9\s\-]{2,45}$", stripped):
                if not stripped.endswith((".", "?", ";", "{", "}")):
                    add_candidate(stripped)
            colon_match = re.match(r"^([A-Z][A-Za-z0-9\s\-]{2,40})\s*:\s+.+", stripped)
            if colon_match:
                add_candidate(colon_match.group(1))

        for def_match in re.finditer(
            r"\b([A-Z][A-Za-z0-9\s\-]{2,35})\s+(?:is defined as|refers to|is a|is an|means)\b",
            text,
        ):
            add_candidate(def_match.group(1))

    if len(candidates) < 5:
        words = re.findall(r"\b[A-Z][a-zA-Z]{3,20}\b", " ".join(c.get("text", "") for c in chunks))
        for word, _ in Counter(words).most_common(25):
            add_candidate(word)

    return candidates[:max_concepts]


def build_dynamic_concept_map(chunks: list[dict]) -> dict[str, dict]:
    concepts = extract_concepts_from_chunks(chunks)
    if not concepts:
        return {}

    concept_lookup = {c.lower(): c for c in concepts}
    full_text = "\n".join(c.get("text", "") for c in chunks)
    concept_map: dict[str, dict] = {c: {"prerequisites": []} for c in concepts}

    for concept in concepts:
        prereqs: list[str] = []
        pattern = re.compile(re.escape(concept) + r".{0,180}", re.IGNORECASE | re.DOTALL)
        for window_match in pattern.finditer(full_text):
            window = window_match.group(0)
            for cue in PREREQUISITE_CUES:
                for m in re.finditer(cue, window):
                    candidate_raw = m.group(1).strip().lower()
                    for known_low, known_orig in concept_lookup.items():
                        if known_orig != concept and (known_low in candidate_raw or candidate_raw in known_low):
                            if known_orig not in prereqs:
                                prereqs.append(known_orig)
        concept_map[concept]["prerequisites"] = prereqs[:4]

    for idx, concept in enumerate(concepts):
        if not concept_map[concept]["prerequisites"] and idx > 0:
            inferred = []
            if idx >= 1:
                inferred.append(concepts[idx - 1])
            if idx >= 2:
                inferred.append(concepts[idx - 2])
            concept_map[concept]["prerequisites"] = inferred

    return concept_map


def _extract_topic_description(chunks: list[dict], topic: str) -> tuple[str, str]:
    t_low = topic.lower()
    for ch in chunks:
        text = ch.get("text", "")
        if t_low not in text.lower():
            continue
        src = ch.get("source", "Course Material")
        loc = ch.get("location") or ch.get("page") or "1"
        citation = f"{src}, Page {loc}"

        qa_match = re.search(
            re.escape(topic) + r"\s+([A-Z][^.\n]{12,140}\.)",
            text,
            re.IGNORECASE,
        )
        if qa_match:
            return qa_match.group(1).strip(), citation

        for sent in re.split(r"(?<=[.!?])\s+", text):
            clean = re.sub(r"\s+", " ", sent).strip()
            if t_low in clean.lower() and 25 <= len(clean) <= 180:
                if "{" not in clean and ";" not in clean:
                    return clean, citation

        idx = text.lower().find(t_low)
        snippet = re.sub(r"\s+", " ", text[idx: idx + 160]).strip()
        return f"Core concept covered in {topic}: {snippet[:110]}...", citation

    return f"Key concept and implementation rules for {topic}.", "Uploaded Course Material"


def generate_dynamic_mcqs(
    chunks: list[dict],
    topic: str,
    difficulty: str = "Medium",
    count: int = 3,
) -> list[dict]:
    if not chunks:
        return []

    all_concepts = extract_concepts_from_chunks(chunks, max_concepts=30)
    other_concepts = [c for c in all_concepts if c.lower() != topic.lower()]
    while len(other_concepts) < 4:
        other_concepts.extend(["Memory Allocation", "Syntax Compilation", "File Serialization", "Thread Synchronization"])

    desc, citation = _extract_topic_description(chunks, topic)
    d1, d2, d3 = other_concepts[0], other_concepts[1], other_concepts[2]

    q1 = {
        "question": f"[{difficulty}] Based on your course material ({citation}), which concept is described as: \"{desc}\"?",
        "options": [topic, d1, d2, d3],
        "answer": topic,
        "explanation": f"In {citation}, '{topic}' corresponds directly to: {desc}",
        "difficulty": difficulty,
    }

    other_descs = []
    for oc in other_concepts[:3]:
        od, _ = _extract_topic_description(chunks, oc)
        other_descs.append(od if od != desc else f"Implementation pattern specific to {oc}.")

    q2 = {
        "question": f"[{difficulty}] Which statement accurately describes '{topic}' according to {citation}?",
        "options": [desc, other_descs[0], other_descs[1], other_descs[2]],
        "answer": desc,
        "explanation": f"Verified from {citation}: {desc}",
        "difficulty": difficulty,
    }

    q3 = {
        "question": f"[{difficulty}] When solving problems involving '{topic}', which concept is directly tested in {citation}?",
        "options": [topic, d2, d3, d1],
        "answer": topic,
        "explanation": f"'{topic}' is explicitly covered in {citation}.",
        "difficulty": difficulty,
    }

    mcqs = []
    for idx, item in enumerate([q1, q2, q3][:max(1, count)]):
        opts = list(dict.fromkeys(item["options"]))
        shift = (len(topic) + idx) % len(opts)
        item["options"] = opts[shift:] + opts[:shift]
        mcqs.append(item)

    return mcqs
