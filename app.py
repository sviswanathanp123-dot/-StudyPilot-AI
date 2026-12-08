import streamlit as st

from retriever import search_knowledge_base_with_meta
from answer_extractor import extract_relevant_section, synthesize_grounded_answer
from dynamic_concepts import (
    extract_concepts_from_chunks,
    build_dynamic_concept_map,
    generate_dynamic_mcqs,
)
from multimodal_ingestion import (
    ingest_uploaded_material,
    normalize_records_to_chunks,
    get_video_metadata,
)
from adaptive_models import (
    estimate_mastery_from_history,
    estimate_irt_ability,
    choose_difficulty,
    next_learning_action,
)
from concept_graph import get_prerequisites, get_all_prerequisites
from misconception_detector import detect_misconception
from verification.sympy_verifier import verify_math_answer
from voice_tutor import speech_to_text, text_to_speech, get_audio_bytes


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="StudyPilot AI",
    page_icon="🎓",
    layout="wide",
)


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "chunks": [],
    "knowledge_base": [],
    "material_records": [],
    "material_files": [],
    "video_metadata": [],
    "dynamic_concepts": [],
    "dynamic_concept_map": {},
    "topic_history": {},

    # Assessment
    "assessment_question": None,
    "assessment_options": [],
    "assessment_correct_answer": "",
    "assessment_explanation": "",
    "assessment_topic": "",
    "assessment_difficulty": "",
    "assessment_submitted": False,
    "selected_answer": "",

    # Assessment stats
    "questions_attempted": 0,
    "questions_correct": 0,

    # Knowledge gaps
    "knowledge_gaps": [],
    "last_assessment_correct": False,

    # Diagnostic
    "diagnostic_submitted": False,
    "diagnostic_results": {},
    "verified_gaps": [],

    # Retest
    "retest_question": None,
    "retest_options": [],
    "retest_correct_answer": "",
    "retest_explanation": "",
    "retest_topic": "",
    "retest_submitted": False,
    "retest_result": "",

    # Mastery & Learner Model
    "topic_mastery": {},
    "main_topic_attempts": {},
    "main_topic_correct": {},
    "main_topic_performance": {},
    "resolved_gaps": {},

    # Voice Tutor
    "last_tutor_question": "",
    "last_tutor_answer": "",
    "last_tutor_source": "",
    "last_tutor_location": "",
    "last_voice_question": "",
    "voice_answer_audio": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# LEARNER MODEL HELPERS (BKT + 2PL IRT)
# =========================================================

def get_main_topic_status(performance):
    if performance >= 80:
        return "🟢 Mastered (BKT >= 80%)"
    elif performance >= 50:
        return "🟡 Developing"
    return "🟠 Needs practice"


def record_topic_history(topic, correct, difficulty="Medium"):
    history = st.session_state.topic_history.setdefault(topic, [])
    history.append({"correct": bool(correct), "difficulty": difficulty})
    st.session_state.topic_history[topic] = history[-30:]


def get_adaptive_mastery(topic):
    history = st.session_state.topic_history.get(topic, [])
    if not history:
        return st.session_state.main_topic_performance.get(topic, 0)
    return round(estimate_mastery_from_history(history))


def get_topic_irt_ability(topic):
    history = st.session_state.topic_history.get(topic, [])
    return estimate_irt_ability(history)


# =========================================================
# BUILT-IN + DYNAMIC TOPICS & QUESTIONS
# =========================================================

PREREQUISITES = {
    "Reverse a Number": ["Modulo (%)", "Integer division (/)", "Digit extraction", "Building a number digit by digit"],
    "Factorial": ["Multiplication", "Looping", "Variable initialization"],
    "Fibonacci": ["Variable update", "Looping", "Sequence logic"],
    "Prime Number": ["Modulo (%)", "Looping", "Conditional logic"],
    "Largest of Three Numbers": ["Comparison operators", "if-else logic", "Logical thinking"],
    "Arrays": ["Indexing", "Looping", "Array traversal"],
    "Strings": ["Character indexing", "String methods", "Looping"],
    "Classes": ["Variables", "Methods", "Objects"],
    "Objects": ["Classes", "Constructors", "Methods"],
    "Inheritance": ["Classes", "Objects", "Method overriding"],
    "Polymorphism": ["Inheritance", "Method overriding", "Dynamic binding"],
}

DIAGNOSTIC_QUESTIONS = {
    "Reverse a Number": [
        {"question": "What is 123 % 10 in Java?", "options": ["1", "2", "3", "12"], "answer": "3", "concept": "Modulo (%)"},
        {"question": "What is 123 / 10 when both values are int in Java?", "options": ["12", "12.3", "13", "3"], "answer": "12", "concept": "Integer division (/)"},
        {
            "question": "Why is result = result * 10 + digit used while reversing a number?",
            "options": [
                "To construct the reversed number digit by digit",
                "To calculate factorial",
                "To check whether the number is prime",
                "To count the digits",
            ],
            "answer": "To construct the reversed number digit by digit",
            "concept": "Building a number digit by digit",
        },
    ]
}


def get_all_available_topics() -> list[str]:
    dynamic = st.session_state.dynamic_concepts or []
    builtin = list(PREREQUISITES.keys())
    combined = []
    seen = set()
    for t in dynamic + builtin:
        if t.lower() not in seen:
            seen.add(t.lower())
            combined.append(t)
    return combined


def get_topic_prerequisites(topic: str) -> list[str]:
    dyn_map = st.session_state.dynamic_concept_map or {}
    if topic in dyn_map and dyn_map[topic].get("prerequisites"):
        return dyn_map[topic]["prerequisites"]
    graph_prereqs = get_prerequisites(topic, dyn_map)
    if graph_prereqs:
        return graph_prereqs
    return PREREQUISITES.get(topic, [])


def create_retest_question(topic):
    questions = {
        "Modulo (%)": {
            "question": "What is 789 % 10 in Java?",
            "options": ["7", "8", "9", "78"],
            "answer": "9",
            "explanation": "The % operator gives the remainder. 789 divided by 10 leaves remainder 9.",
        },
        "Integer division (/)": {
            "question": "What is 456 / 10 when both values are int in Java?",
            "options": ["45", "45.6", "46", "4"],
            "answer": "45",
            "explanation": "When both operands are int, Java performs integer division and removes the decimal part.",
        },
        "Building a number digit by digit": {
            "question": "Why is result = result * 10 + digit used?",
            "options": [
                "To construct a number digit by digit",
                "To calculate a remainder",
                "To divide two numbers",
                "To count the digits",
            ],
            "answer": "To construct a number digit by digit",
            "explanation": "Multiplying by 10 shifts existing digits left, and adding digit places the new digit at the end.",
        },
        "Digit extraction": {
            "question": "Which operator is commonly used to extract the last digit of an integer?",
            "options": ["%", "/", "*", "+"],
            "answer": "%",
            "explanation": "Using number % 10 gives the last digit of an integer.",
        },
    }
    if topic in questions:
        return questions[topic]

    dyn = generate_dynamic_mcqs(st.session_state.chunks, topic, difficulty="Easy", count=1)
    for item in dyn:
        return item
    return None


def create_assessment_question(topic, preferred_difficulty=None):
    if st.session_state.chunks:
        diff = preferred_difficulty or "Medium"
        dyn_list = generate_dynamic_mcqs(st.session_state.chunks, topic, difficulty=diff, count=3)
        if dyn_list:
            target_idx = st.session_state.questions_attempted % len(dyn_list)
            for idx, item in enumerate(dyn_list):
                if idx == target_idx:
                    return item

    builtin = {
        "Reverse a Number": {
            "question": "Which operation extracts the last digit while reversing a number?",
            "options": ["number / 10", "number % 10", "number * 10", "number + 10"],
            "answer": "number % 10",
            "explanation": "number % 10 gives the last digit.",
            "difficulty": "Easy",
        },
        "Factorial": {
            "question": "What is 5! in Java?",
            "options": ["10", "25", "120", "125"],
            "answer": "120",
            "explanation": "5! = 5 x 4 x 3 x 2 x 1 = 120.",
            "difficulty": "Easy",
        },
        "Fibonacci": {
            "question": "Which numbers start the Fibonacci sequence?",
            "options": ["1, 2", "0, 1", "2, 3", "1, 3"],
            "answer": "0, 1",
            "explanation": "The standard Fibonacci sequence starts with 0 and 1.",
            "difficulty": "Easy",
        },
        "Prime Number": {
            "question": "Which number is prime?",
            "options": ["9", "15", "17", "21"],
            "answer": "17",
            "explanation": "17 has only two positive divisors: 1 and 17.",
            "difficulty": "Easy",
        },
        "Largest of Three Numbers": {
            "question": "Which operator is mainly used to compare two numbers?",
            "options": ["==", ">", "+", "%"],
            "answer": ">",
            "explanation": "The > operator checks whether one value is greater than another.",
            "difficulty": "Easy",
        },
        "Arrays": {
            "question": "What is the index of the first element of a Java array?",
            "options": ["0", "1", "-1", "Depends on array"],
            "answer": "0",
            "explanation": "Java arrays use zero-based indexing.",
            "difficulty": "Easy",
        },
        "Strings": {
            "question": "Which method returns the length of a Java String?",
            "options": ["size()", "length()", "count()", "getLength()"],
            "answer": "length()",
            "explanation": "String.length() returns the number of characters.",
            "difficulty": "Easy",
        },
        "Classes": {
            "question": "What is a class in Java?",
            "options": ["A blueprint for objects", "A loop", "A variable", "A package"],
            "answer": "A blueprint for objects",
            "explanation": "A class defines the structure and behavior of objects.",
            "difficulty": "Easy",
        },
        "Objects": {
            "question": "Which keyword is commonly used to create an object in Java?",
            "options": ["class", "new", "object", "create"],
            "answer": "new",
            "explanation": "The new keyword creates an object.",
            "difficulty": "Easy",
        },
        "Inheritance": {
            "question": "Which keyword is used for class inheritance in Java?",
            "options": ["inherits", "extends", "implements", "super"],
            "answer": "extends",
            "explanation": "A class uses extends to inherit from another class.",
            "difficulty": "Easy",
        },
        "Polymorphism": {
            "question": "Which concept allows the same method name to behave differently?",
            "options": ["Polymorphism", "Encapsulation", "Compilation", "Packages"],
            "answer": "Polymorphism",
            "explanation": "Polymorphism allows one interface or method name to represent different behaviors.",
            "difficulty": "Medium",
        },
    }
    return builtin.get(topic)


def analyze_knowledge_gap(topic, correct):
    prerequisites = get_topic_prerequisites(topic)
    if correct:
        return {"status": "strong", "message": "The learner answered correctly."}
    return {
        "status": "needs_review",
        "message": "The learner answered incorrectly. Check prerequisite concepts before assuming a topic-level weakness.",
        "prerequisites": prerequisites,
    }


def format_source_location(record):
    location_type = record.get("location_type", "")
    location = record.get("location", "")
    if location_type == "page":
        return f"📄 Page {location}"
    if location_type == "slide":
        return f"🖥️ Slide {location}"
    if location_type == "timestamp":
        return f"🎥 {location}"
    if location_type == "section":
        return f"📝 Section {location}"
    if record.get("page") not in (None, ""):
        return f"📄 Page {record['page']}"
    return "📚 Source material"


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🎓 StudyPilot AI")
st.sidebar.caption("Hybrid RAG · BKT + 2PL IRT · Concept Graph")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Home",
        "📚 Materials",
        "🤖 AI Tutor",
        "📝 Assessment",
        "🧠 Knowledge Gaps",
        "📊 Dashboard",
    ],
)


# =========================================================
# HOME
# =========================================================

if page == "🏠 Home":
    st.title("🎓 StudyPilot AI")
    st.subheader("Self-Correcting Hybrid RAG + Psychometric Adaptive Learning Platform")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Indexed Chunks", len(st.session_state.knowledge_base))
    with col2:
        st.metric("Detected Concepts", len(st.session_state.dynamic_concepts))
    with col3:
        st.metric("Questions Attempted", st.session_state.questions_attempted)
    with col4:
        acc = (
            (st.session_state.questions_correct / st.session_state.questions_attempted) * 100
            if st.session_state.questions_attempted > 0
            else 0
        )
        st.metric("Accuracy", f"{acc:.0f}%")

    st.markdown("---")
    st.markdown("### 🚀 Core AI Engines Active")
    c1, c2 = st.columns(2)
    with c1:
        st.info(
            """**1. Hybrid RAG + Cross-Encoder + CRAG**

Combines BM25 lexical search + Dense Semantic Embeddings + Reciprocal Rank Fusion + Cross-Encoder reranking with automatic query rewrite when confidence is low."""
        )
        st.info(
            """**2. Dynamic Subject-Agnostic Concept Graph**

Extracts concepts & prerequisite dependencies from any uploaded PDF, PPTX, DOCX, TXT, or video."""
        )
    with c2:
        st.info(
            """**3. Calibrated BKT + 2PL IRT Learner Engine**

Models guessing, slipping, learning transition, and latent ability (theta) to calibrate question difficulty."""
        )
        st.info(
            """**4. SymPy Math Verifier + Multimodal Voice Tutor**

Symbolically verifies algebraic/calculus expressions and supports voice Q&A."""
        )


# =========================================================
# MATERIALS
# =========================================================

elif page == "📚 Materials":
    st.title("📚 Multimodal Course Materials")
    st.write("Upload PDFs, PPTX slides, notes, or lecture videos. StudyPilot builds a Hybrid RAG index and Concept Graph.")

    uploaded_files = st.file_uploader(
        "Upload course materials",
        type=["pdf", "pptx", "docx", "txt", "md", "mp4", "mov", "mkv", "avi", "webm", "m4v"],
        accept_multiple_files=True,
        key="multimodal_uploader",
    )

    video_files = [
        f for f in uploaded_files
        if f.name.lower().endswith((".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"))
    ]

    transcribe_video = False
    video_model = "tiny"
    if video_files:
        st.markdown("### 🎥 Video processing")
        transcribe_video = st.checkbox("Enable timestamped video transcription", value=False)
        if transcribe_video:
            video_model = st.selectbox("Whisper model size", ["tiny", "base"], index=0)

    if uploaded_files and st.button("🚀 Process All Materials", type="primary"):
        all_records = []
        file_names = []
        video_meta = []
        errors = []

        with st.spinner("Extracting content, indexing Hybrid RAG, and mapping concepts..."):
            for file_obj in uploaded_files:
                file_names.append(file_obj.name)
                suffix = file_obj.name.lower()
                try:
                    if suffix.endswith((".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")):
                        video_meta.append(get_video_metadata(file_obj))
                    records = ingest_uploaded_material(
                        file_obj,
                        video_model=video_model,
                        transcribe=transcribe_video and suffix.endswith((".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")),
                    )
                    all_records.extend(records)
                except Exception as exc:
                    errors.append(f"{file_obj.name}: {exc}")

        chunks = normalize_records_to_chunks(all_records)

        try:
            detected_concepts = extract_concepts_from_chunks(chunks)
            detected_concept_map = build_dynamic_concept_map(chunks)
        except Exception as exc:
            detected_concepts = []
            detected_concept_map = {}
            st.warning(f"Concept extraction warning: {exc}")

        kb = []
        for index, chunk in enumerate(chunks, start=1):
            record = {
                "id": index,
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk.get("page", ""),
                "location_type": chunk.get("location_type", ""),
                "location": chunk.get("location", ""),
                "title": chunk.get("title", chunk["source"]),
            }
            if "start_seconds" in chunk:
                record["start_seconds"] = chunk["start_seconds"]
                record["end_seconds"] = chunk.get("end_seconds", chunk["start_seconds"])
            kb.append(record)

        st.session_state.material_records = all_records
        st.session_state.material_files = file_names
        st.session_state.video_metadata = video_meta
        st.session_state.chunks = chunks
        st.session_state.dynamic_concepts = detected_concepts
        st.session_state.dynamic_concept_map = detected_concept_map
        st.session_state.knowledge_base = kb

        if kb:
            st.success(f"✅ Indexed {len(file_names)} file(s) into {len(kb)} chunks and {len(detected_concepts)} concepts!")
        else:
            st.warning("No searchable text extracted. For videos, enable transcription.")

        for error in errors:
            st.warning("⚠️ " + error)

    if st.session_state.material_files:
        st.markdown("---")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Files", len(st.session_state.material_files))
        c2.metric("Evidence Chunks", len(st.session_state.chunks))
        c3.metric("Detected Concepts", len(st.session_state.dynamic_concepts))
        c4.metric("Videos", len(st.session_state.video_metadata))

        if st.session_state.dynamic_concepts:
            with st.expander("🧠 View Extracted Concepts & Auto-Inferred Prerequisites", expanded=True):
                for concept in st.session_state.dynamic_concepts:
                    prereqs = st.session_state.dynamic_concept_map.get(concept, {}).get("prerequisites", [])
                    prereq_str = f" <- Prerequisites: {', '.join(prereqs)}" if prereqs else " (Foundational)"
                    st.write(f"• **{concept}**{prereq_str}")


# =========================================================
# AI TUTOR
# =========================================================

elif page == "🤖 AI Tutor":
    st.title("🤖 Grounded AI Tutor (Hybrid RAG + CRAG)")

    if not st.session_state.knowledge_base:
        st.warning("Please upload and process at least one course material in 📚 Materials first.")
    else:
        def render_tutor_response(query_text: str):
            with st.spinner("Running Hybrid Search (BM25 + Embeddings) & Cross-Encoder Reranking..."):
                search_out = search_knowledge_base_with_meta(
                    st.session_state.knowledge_base,
                    query_text,
                    top_k=3,
                )

            results = search_out.get("results", [])
            crag_status = search_out.get("crag_status", "")
            rewritten = search_out.get("rewritten_query")

            if crag_status == "corrected" and rewritten:
                st.info(f"🔄 **Corrective RAG triggered:** Initial evidence was weak, so query was refined to `{rewritten}`.")

            if not results:
                st.warning(
                    "🚫 **Insufficient Evidence:** Your uploaded materials do not contain reliable support for this question. "
                    "StudyPilot abstained instead of guessing."
                )
                return

            best_result = next(iter(results))
            synthesized = synthesize_grounded_answer(results, query_text)

            st.session_state.last_tutor_question = query_text
            st.session_state.last_tutor_answer = extract_relevant_section(best_result["text"], query_text)
            st.session_state.last_tutor_source = best_result["source"]
            st.session_state.last_tutor_location = format_source_location(best_result)
            st.session_state.voice_answer_audio = None

            st.markdown(synthesized)

            st.markdown("### 🔎 Ranked Evidence & Reranker Confidence")
            for idx, res in enumerate(results, start=1):
                with st.expander(f"Evidence #{idx} — Confidence: {res['score']}% | {res['source']} ({format_source_location(res)})"):
                    st.write(res["text"])

        # Voice Tutor
        st.markdown("### 🎙️ Voice Tutor")
        voice_audio = st.audio_input("🎙️ Record your question", key="voice_tutor_input")

        if voice_audio is not None and st.button("🗣️ Process Voice Question", type="primary"):
            with st.spinner("🎙️ Transcribing voice..."):
                transcription = speech_to_text(voice_audio)
            if not transcription["success"]:
                st.error(f"❌ {transcription['error']}")
            else:
                vq = transcription["text"]
                st.session_state.last_voice_question = vq
                st.info(f"**You asked:** {vq}")
                render_tutor_response(vq)

        if st.session_state.last_tutor_answer:
            if st.button("🔊 Read Answer Aloud"):
                with st.spinner("Generating speech..."):
                    audio_path = text_to_speech(st.session_state.last_tutor_answer)
                    st.session_state.voice_answer_audio = get_audio_bytes(audio_path)
            if st.session_state.voice_answer_audio:
                st.audio(st.session_state.voice_answer_audio, format="audio/wav")

        # Text Tutor
        st.markdown("---")
        st.markdown("### ⌨️ Text Tutor")
        question = st.text_input("Ask a question from your course material", key="text_tutor_question")
        if st.button("🔍 Ask StudyPilot", type="primary") and question.strip():
            render_tutor_response(question.strip())


# =========================================================
# ASSESSMENT
# =========================================================

elif page == "📝 Assessment":
    st.title("📝 Adaptive Assessment & SymPy Verifier")

    topics = get_all_available_topics()
    topic = st.selectbox("Choose a topic (Auto-detected from your files + Core topics)", topics)

    history = st.session_state.topic_history.get(topic, [])
    current_bkt = get_adaptive_mastery(topic)
    current_theta = get_topic_irt_ability(topic)
    recommended_diff = choose_difficulty(current_bkt, history=history)

    st.caption(
        f"🧠 **BKT Mastery:** {current_bkt}% | **2PL IRT Ability (theta):** {current_theta:+.2f} | "
        f"**IRT Optimal Difficulty:** {recommended_diff}"
    )

    if st.button("🎯 Generate Adaptive Question", type="primary"):
        question_data = create_assessment_question(topic, preferred_difficulty=recommended_diff)
        if question_data:
            st.session_state.assessment_question = question_data["question"]
            st.session_state.assessment_options = question_data["options"]
            st.session_state.assessment_correct_answer = question_data["answer"]
            st.session_state.assessment_explanation = question_data["explanation"]
            st.session_state.assessment_topic = topic
            st.session_state.assessment_difficulty = question_data.get("difficulty", recommended_diff)
            st.session_state.assessment_submitted = False
            st.session_state.selected_answer = ""

    if st.session_state.assessment_question:
        st.markdown("---")
        st.markdown(f"### 🎯 Topic: {st.session_state.assessment_topic}")
        st.caption(f"Difficulty: {st.session_state.assessment_difficulty}")
        st.markdown(f"**{st.session_state.assessment_question}**")

        selected = st.radio("Choose your answer", st.session_state.assessment_options, key="assessment_radio")

        if st.button("✅ Submit Answer"):
            st.session_state.questions_attempted += 1
            st.session_state.selected_answer = selected
            correct = selected == st.session_state.assessment_correct_answer
            st.session_state.last_assessment_correct = correct

            record_topic_history(st.session_state.assessment_topic, correct, st.session_state.assessment_difficulty)
            bkt_after = get_adaptive_mastery(st.session_state.assessment_topic)
            st.session_state.main_topic_attempts[st.session_state.assessment_topic] = (
                st.session_state.main_topic_attempts.get(st.session_state.assessment_topic, 0) + 1
            )
            if correct:
                st.session_state.questions_correct += 1
                st.session_state.main_topic_correct[st.session_state.assessment_topic] = (
                    st.session_state.main_topic_correct.get(st.session_state.assessment_topic, 0) + 1
                )
            st.session_state.main_topic_performance[st.session_state.assessment_topic] = bkt_after

            if correct:
                st.success(f"🟢 Correct! Updated BKT Mastery: **{bkt_after}%**")
                st.session_state.knowledge_gaps = []
            else:
                st.error(f"🔴 Incorrect. Updated BKT Mastery: **{bkt_after}%**")
                misc = detect_misconception(
                    st.session_state.assessment_topic,
                    selected,
                    st.session_state.assessment_correct_answer,
                )
                if misc.get("is_misconception"):
                    st.warning(f"💡 **Misconception Insight:** {misc['misconception']} ({misc['explanation']})")

                gap_analysis = analyze_knowledge_gap(st.session_state.assessment_topic, correct)
                st.session_state.knowledge_gaps = gap_analysis.get("prerequisites", [])
                for concept in st.session_state.knowledge_gaps:
                    if concept not in st.session_state.resolved_gaps:
                        st.session_state.resolved_gaps[concept] = False

            st.info(f"**Explanation:** {st.session_state.assessment_explanation}")

    # SymPy Symbolic Math Verifier Sandbox
    st.markdown("---")
    st.markdown("### 🧮 SymPy Symbolic Math & Equation Verifier")
    st.caption("Test mathematical equivalence symbolically (e.g., `(x + 1)**2` vs `x**2 + 2*x + 1`, or `x = 5` vs `2*x = 10`).")
    mc1, mc2 = st.columns(2)
    with mc1:
        expected_math = st.text_input("Expected Expression / Answer", value="x**2 + 2*x + 1")
    with mc2:
        student_math = st.text_input("Student Answer", value="(x + 1)**2")

    if st.button("Verify Mathematically"):
        res = verify_math_answer(student_math, expected_math)
        if res["is_correct"]:
            st.success(f"✅ Mathematically Equivalent! (`{res.get('parsed_student')}` == `{res.get('parsed_expected')}`)")
        else:
            st.error(f"❌ Not Equivalent — {res['details']}")


# =========================================================
# KNOWLEDGE GAPS
# =========================================================

elif page == "🧠 Knowledge Gaps":
    st.title("🧠 Prerequisite Knowledge Graph & Gap Repair")

    topic = st.session_state.assessment_topic
    if not topic:
        st.info("Complete an assessment question in 📝 Assessment first to activate prerequisite gap analysis.")
    else:
        st.markdown(f"### 🎯 Focus Topic: {topic}")
        dyn_map = st.session_state.dynamic_concept_map or {}
        direct_prerequisites = get_topic_prerequisites(topic)
        all_prerequisites = get_all_prerequisites(topic, dyn_map) or direct_prerequisites

        st.markdown("### 🔗 Concept & Prerequisite Graph")
        if direct_prerequisites:
            st.write("**Direct prerequisites:** " + ", ".join(f"`{p}`" for p in direct_prerequisites))
            with st.expander("🧩 View full prerequisite chain", expanded=True):
                st.write(" -> ".join(list(reversed(all_prerequisites)) + [f"**{topic}**"]))
        else:
            st.write("This is a foundational root concept with no earlier prerequisites.")

        if not st.session_state.last_assessment_correct and st.session_state.knowledge_gaps:
            st.warning("🟠 Prerequisite verification recommended before advancing.")
            for concept in st.session_state.knowledge_gaps:
                resolved = st.session_state.resolved_gaps.get(concept, False)
                if resolved:
                    st.success(f"🟢 {concept} — Gap repaired")
                else:
                    st.warning(f"🟠 {concept} — Needs verification")

            st.markdown("---")
            st.markdown("## 🔍 Diagnostic Mini Quiz")

            if topic in DIAGNOSTIC_QUESTIONS:
                diag_qs = DIAGNOSTIC_QUESTIONS[topic]
            else:
                diag_qs = []
                for prereq in st.session_state.knowledge_gaps[:3]:
                    dyn_q = generate_dynamic_mcqs(st.session_state.chunks, prereq, difficulty="Easy", count=1)
                    for first_q in dyn_q:
                        q_item = dict(first_q)
                        q_item["concept"] = prereq
                        diag_qs.append(q_item)
                        break

            if diag_qs:
                answers = {}
                for idx, q in enumerate(diag_qs, start=1):
                    answers[idx] = st.radio(
                        f"Diagnostic {idx} ({q['concept']}): {q['question']}",
                        q["options"],
                        key=f"diag_{topic}_{idx}",
                    )
                if st.button("🔎 Submit Diagnostic", type="primary"):
                    verified = []
                    for idx, q in enumerate(diag_qs, start=1):
                        if answers[idx] != q["answer"]:
                            verified.append(q["concept"])
                            st.session_state.resolved_gaps[q["concept"]] = False
                        else:
                            st.session_state.resolved_gaps[q["concept"]] = True
                    st.session_state.verified_gaps = verified
                    st.session_state.diagnostic_submitted = True
                    st.success("Diagnostic completed!")
            else:
                st.session_state.verified_gaps = list(st.session_state.knowledge_gaps)
                st.session_state.diagnostic_submitted = True

        if st.session_state.diagnostic_submitted and st.session_state.verified_gaps:
            st.markdown("---")
            st.markdown("## 🔄 Targeted Re-test")
            selected_gap = st.selectbox("Select gap to re-test", st.session_state.verified_gaps, key="retest_sel")

            if st.button("▶️ Start Re-test"):
                rq = create_retest_question(selected_gap)
                if rq:
                    st.session_state.retest_topic = selected_gap
                    st.session_state.retest_question = rq["question"]
                    st.session_state.retest_options = rq["options"]
                    st.session_state.retest_correct_answer = rq["answer"]
                    st.session_state.retest_explanation = rq["explanation"]
                    st.session_state.retest_submitted = False
                    st.session_state.retest_result = ""
                else:
                    st.info("Review the concept in AI Tutor, then mark as reviewed.")

            if st.session_state.retest_question:
                st.write(f"**{st.session_state.retest_question}**")
                r_ans = st.radio("Choose answer", st.session_state.retest_options, key="retest_rad")
                if st.button("✅ Submit Re-test"):
                    ok = r_ans == st.session_state.retest_correct_answer
                    st.session_state.retest_submitted = True
                    if ok:
                        st.session_state.topic_mastery[st.session_state.retest_topic] = 100
                        st.session_state.resolved_gaps[st.session_state.retest_topic] = True
                        st.session_state.retest_result = "correct"
                        st.success("🟢 Gap repaired! Ready for Transfer Check.")
                    else:
                        st.session_state.topic_mastery[st.session_state.retest_topic] = 50
                        st.session_state.retest_result = "incorrect"
                        st.error("🟠 Needs further revision.")
                    st.info(st.session_state.retest_explanation)


# =========================================================
# DASHBOARD
# =========================================================

elif page == "📊 Dashboard":
    st.title("📊 Learner Psychometric Dashboard")

    attempted = st.session_state.questions_attempted
    correct = st.session_state.questions_correct
    overall_acc = (correct / attempted) * 100 if attempted > 0 else 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Questions Attempted", attempted)
    col2.metric("Correct Answers", correct)
    col3.metric("Observed Accuracy", f"{overall_acc:.0f}%")

    st.markdown("---")
    st.markdown("## 🧠 Adaptive Model Decision (BKT + 2PL IRT)")

    model_topics = list(st.session_state.main_topic_performance.keys())
    if model_topics:
        weakest_topic = min(model_topics, key=lambda name: get_adaptive_mastery(name))
        mastery = get_adaptive_mastery(weakest_topic)
        theta = get_topic_irt_ability(weakest_topic)
        unresolved_count = len([c for c, status in st.session_state.resolved_gaps.items() if not status])
        action, reason = next_learning_action(mastery, unresolved_gaps=unresolved_count, due_reviews=0)
        difficulty = choose_difficulty(mastery, history=st.session_state.topic_history.get(weakest_topic, []))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Focus Topic", weakest_topic)
        c2.metric("BKT Mastery P(L)", f"{mastery}%")
        c3.metric("IRT Ability (theta)", f"{theta:+.2f}")
        c4.metric("Recommended Difficulty", difficulty)
        st.info(f"**{action}:** {reason}")
        st.markdown("### 📈 Topic Mastery Chart (BKT Probability)")
        bars_html = ['<div style="background:#111827;border:1px solid #1f2937;border-radius:10px;padding:14px 18px;margin-bottom:14px;">']
        for t in sorted(model_topics):
            val = get_adaptive_mastery(t)
            color = "#22c55e" if val >= 80 else ("#eab308" if val >= 50 else "#f97316")
            bars_html.append(
                f'<div style="margin-bottom:10px;">'
                f'<div style="display:flex;justify-content:space-between;font-size:0.85rem;color:#e5e7eb;margin-bottom:4px;">'
                f'<span><b>{t}</b></span><span><b>{val}%</b></span></div>'
                f'<div style="background:#1f2937;border-radius:6px;height:14px;overflow:hidden;">'
                f'<div style="width:{min(val, 100)}%;background:{color};height:100%;border-radius:6px;"></div>'
                f'</div></div>'
            )
        bars_html.append("</div>")
        st.markdown("".join(bars_html), unsafe_allow_html=True)


        for topic_name in sorted(model_topics):
            bkt_val = get_adaptive_mastery(topic_name)
            t_theta = get_topic_irt_ability(topic_name)
            status = get_main_topic_status(bkt_val)
            st.write(f"**{topic_name}** — {status} | BKT: **{bkt_val}%** | IRT theta: **{t_theta:+.2f}**")
            st.progress(min(bkt_val / 100.0, 1.0))
    else:
        st.info("Complete at least one question in 📝 Assessment to populate your BKT & IRT learner profile.")
