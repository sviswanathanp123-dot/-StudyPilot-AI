# 🎓 StudyPilot AI
**Self-Correcting Hybrid RAG + Psychometric Adaptive Intelligent Tutoring System**

[![Python](https://shields.io)](https://python.org)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![Offline Ready](https://shields.io)](#-key-highlights)
[![License: MIT](https://shields.io)](LICENSE)

> **Author:** **Swathilakshmi V**  
> **Domain:** Artificial Intelligence in Education (AIED) · Information Retrieval · Psychometrics

---

## 📌 Overview
**StudyPilot AI** is an offline-capable, self-correcting Intelligent Tutoring System that transforms raw course materials (**PDF, PPTX, DOCX, TXT, and Lecture Videos**) into a grounded, adaptive learning and root-cause remediation ecosystem.

Unlike conventional LLM chatbots that passively generate unverified answers and risk hallucination, StudyPilot AI closes the complete learning loop:
1. **Ingests** multi-format academic content with exact page, slide, and timestamp metadata.
2. **Answers** student queries strictly from uploaded sources using **Hybrid RAG + Cross-Encoder Reranking + Corrective RAG (CRAG)** with inline citations and automatic abstention when evidence is missing.
3. **Measures** latent student mastery and ability (\(\theta\)) scientifically using **Bayesian Knowledge Tracing (BKT)** and **2-Parameter Logistic Item Response Theory (2PL IRT)**.
4. **Diagnoses & Repairs** weak foundational prerequisites automatically via a dynamically inferred **NetworkX Directed Acyclic Graph (DAG)** and **SymPy** symbolic verification.

---

## ✨ Key Highlights & Differentiators

| Capability | Conventional AI Chatbots / Quiz Apps | StudyPilot AI |
| :--- | :--- | :--- |
| **Grounded Retrieval** | General internet priors; prone to hallucination | **Hybrid RAG (BM25 + Dense Embeddings + RRF + Cross-Encoder)** with **CRAG** query rewriting & strict abstention |
| **Source Transparency** | Uncited summaries | Inline `[File, Page / Slide / Timestamp]` citations with reranker confidence scores |
| **Mastery Estimation** | Naive accuracy percentages (e.g., `1/1 = 100%`) | **Bayesian Knowledge Tracing (BKT)** accounting for Guess \(P(G)\), Slip \(P(S)\), and Transition \(P(T)\) |
| **Adaptive Difficulty** | Static question banks | **2PL IRT** estimating latent ability \(\theta \in [-3, +3]\) and maximizing Fisher Information |
| **Weakness Remediation** | Generic "revise this topic" hints | **NetworkX Prerequisite Graph** isolating weak upstream concepts via Diagnostic Mini-Quiz & Re-test |
| **Math Grading** | Fragile string matching | **SymPy Symbolic Algebra Engine** verifying mathematical equivalence deterministically |
| **Privacy & Cost** | Paid cloud API keys + continuous internet | **100% Local & Offline-Ready** after initial model caching (zero API cost) |

---

## 🏗️ System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    1. Multimodal Ingestion Engine                       │
│   PDF (PyMuPDF) · PPTX (python-pptx) · DOCX · Video (faster-whisper)    │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌───────────────────────────────────┴─────────────────────────────────────┐
│               2. Self-Correcting Hybrid RAG + CRAG Pipeline             │
│  BM25 Lexical + all-MiniLM-L6-v2 Embeddings ─► RRF ─► ms-marco Reranker │
│          └─► Low Confidence? ─► Query Rewrite ─► Abstention Gate        │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌───────────────────────────────────┴─────────────────────────────────────┐
│            3. Psychometric Assessment & Symbolic Verification           │
│     BKT Mastery P(L) · 2PL IRT Ability (θ) · SymPy Equation Verifier    │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌───────────────────────────────────┴─────────────────────────────────────┐
│         4. Dynamic Prerequisite Graph & Closed-Loop Remediation         │
│   NetworkX DAG ─► Upstream Gap Isolation ─► Diagnostic Quiz ─► Re-test  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack
- **Frontend & Visualization:** Streamlit, Custom HTML/CSS Psychometric Analytics
- **Document & Media Processing:** `PyMuPDF`, `python-pptx`, `python-docx`, `faster-whisper`
- **Retrieval & Reranking:** `rank-bm25` (`BM25Okapi`), `sentence-transformers` (`all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`), `NumPy`
- **Psychometrics & Knowledge Graph:** `NetworkX` (DAG), Custom BKT & 2PL IRT Engines
- **Symbolic Mathematics:** `SymPy`
- **Multimodal Voice Interface:** `SpeechRecognition` (`en-IN`), Windows SAPI Text-to-Speech

---

## 📂 Project Structure

```text
StudyPilot-AI/
├── app.py                        # Main Streamlit multi-page application
├── multimodal_ingestion.py       # Unified parser for PDF, PPTX, DOCX, TXT, and Video
├── chunker.py                    # Metadata-preserving semantic text chunker
├── knowledge_base.py             # Session knowledge store & indexing pipeline
├── retrieval/
│   └── hybrid_retriever.py       # BM25 + Dense Embeddings + RRF + Cross-Encoder + CRAG
├── answer_extractor.py           # Grounded answer synthesis with inline citations
├── adaptive_models.py            # Bayesian Knowledge Tracing (BKT) & 2PL IRT engines
├── dynamic_concepts.py           # Subject-agnostic concept, prerequisite & MCQ generator
├── concept_graph.py              # NetworkX prerequisite DAG & gap-tracing logic
├── misconception_detector.py     # Targeted diagnostic & misconception analyzer
├── verification/
│   └── sympy_verifier.py         # Symbolic algebra & equation equivalence checker
├── voice_tutor.py                # Speech-to-Text & Text-to-Speech tutor module
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com
cd -StudyPilot-AI
```

### 2. Install Dependencies
```bash
python -m pip install streamlit pymupdf python-pptx python-docx networkx sympy sentence-transformers rank-bm25 SpeechRecognition
```

### 3. Run the Application
```bash
python -m streamlit run app.py
```
> **Offline Note:** On the first query in **AI Tutor**, `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` are cached locally in `~/.cache/huggingface/hub`. Once cached, the entire platform runs **100% offline**.

---

## 👩‍💻 Developed By
**Swathilakshmi V**  
GitHub: [@sviswanathanp123-dot](https://github.com)
