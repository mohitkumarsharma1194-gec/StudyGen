import csv
import io
from pathlib import Path
import streamlit as st

from ingestion import load_pdf, chunk_pages
from embeddings import MiniLMEmbedder
from vector_store import LocalVectorStore
from rag import StudyGenRAG, ANSWER_STYLES
from study_tools import StudyTools, EXAM_QUESTION_TYPES

st.set_page_config(
    page_title="StudyGen - AI Study Workspace",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def load_rag_pipeline() -> StudyGenRAG:
    """Load vector store, local ONNX embedder, and Groq client once per session."""
    return StudyGenRAG()


def init_session_state() -> None:
    """Initialize all Streamlit session state keys safely."""
    defaults = {
        "active_scope": "All PDFs",
        "messages": [],
        "summary_output": "",
        "summary_mode_used": "Structured Study Notes",
        "flashcards": [],
        "card_index": 0,
        "show_answer": False,
        "card_status": {},
        "quiz_questions": [],
        "quiz_submitted": False,
        "quiz_id": 0,
        "exam_qa_items": [],
        "exam_qa_type": "5-Mark Long Answer",
        "starter_prompts_cache": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_study_workspace() -> None:
    """Clear generated chat, summary, flashcards, quiz, exam prep, and cached prompts."""
    st.session_state.messages = []
    st.session_state.summary_output = ""
    st.session_state.flashcards = []
    st.session_state.card_index = 0
    st.session_state.show_answer = False
    st.session_state.card_status = {}
    st.session_state.quiz_questions = []
    st.session_state.quiz_submitted = False
    st.session_state.quiz_id += 1
    st.session_state.exam_qa_items = []
    st.session_state.starter_prompts_cache = {}


def add_uploaded_pdfs(uploaded_files) -> list[tuple[str, int]]:
    """Save one or more PDFs to data/, embed them, and add them to vector_db/."""
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    embedder = MiniLMEmbedder()
    store = LocalVectorStore()
    indexed_summary = []

    for uploaded_file in uploaded_files:
        safe_name = Path(uploaded_file.name).name
        pdf_path = data_dir / safe_name
        pdf_path.write_bytes(uploaded_file.getbuffer())

        pages = load_pdf(str(pdf_path))
        chunks = chunk_pages(pages, chunk_size=800, chunk_overlap=150)
        if not chunks:
            continue

        vectors = embedder.embed_texts([c["text"] for c in chunks])
        source_name = chunks[0]["metadata"]["source"]
        count = store.add_document(vectors, chunks, source_name=source_name)
        indexed_summary.append((source_name, count))

    return indexed_summary


def page_range_selector(
    stats: dict, active_scope: str, key: str
) -> tuple[int, int] | None:
    """Render a page-range slider when studying a single PDF."""
    if active_scope == "All PDFs" and len(stats["sources"]) > 1:
        st.caption(
            "Studying across all PDFs. Select a single PDF in the sidebar to filter by page range."
        )
        return None

    min_p = stats["min_page"]
    max_p = stats["max_page"]
    if min_p >= max_p:
        st.caption(f"Page scope: Page {min_p}")
        return (min_p, max_p)

    return st.slider(
        "Page range",
        min_value=min_p,
        max_value=max_p,
        value=(min_p, max_p),
        key=key,
    )


def flashcards_to_csv(cards: list[dict]) -> str:
    """Convert generated flashcards into an Anki/Quizlet-friendly CSV string."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Front", "Back", "Tag", "Source", "Page"])
    for card in cards:
        writer.writerow(
            [
                card["front"],
                card["back"],
                card["tag"],
                card.get("source", ""),
                card["page"],
            ]
        )
    return buffer.getvalue()


def exam_qa_to_markdown(items: list[dict], question_type: str) -> str:
    """Export generated exam questions, model answers, and key terms as Markdown."""
    lines = [f"# StudyGen Exam Prep ({question_type})\n"]
    for idx, item in enumerate(items, start=1):
        source = item.get("source", "")
        page = item.get("page", "")
        terms = ", ".join(item.get("key_terms", []))
        lines.append(f"## Q{idx}. {item['question']}")
        lines.append(f"*Source: {source} (Page {page})*\n")
        lines.append(f"**Model Answer:**\n{item['model_answer']}\n")
        lines.append(f"**Examiner Key Terms:** {terms}\n")
        lines.append("---\n")
    return "\n".join(lines)


def render_sources(sources: list[dict]) -> None:
    """Show retrieved excerpts inside a collapsible drawer below each chat answer."""
    if not sources:
        return
    with st.expander("View retrieved sources"):
        for rank, src in enumerate(sources, start=1):
            page = src["metadata"]["page"]
            source_name = src["metadata"]["source"]
            snippet = src["text"][:220].replace("\n", " ")
            st.markdown(
                f"**{rank}. {source_name} — Page {page}**\n\n"
                f"> {snippet}..."
            )


def get_starter_prompts(
    tools: StudyTools,
    active_scope: str,
    source_filter: str | None,
    library_docs: list[dict],
) -> tuple[list[str], str]:
    """Return cached PDF-specific starter prompts, regenerating when scope or library changes."""
    fallback = [
        "What are the main topics covered in these study notes?",
        "Explain the most important concepts in simple terms.",
        "List the key techniques or steps recommended in this guide.",
    ]

    # Cache key updates automatically when switching Study Scope or adding/removing PDFs
    library_sig = ",".join(f"{d['source']}:{d['chunks']}" for d in library_docs)
    cache_key = f"{active_scope}|{library_sig}"

    cache = st.session_state.starter_prompts_cache
    if cache_key not in cache:
        try:
            with st.spinner("Tailoring starter questions to your PDF..."):
                generated = tools.generate_starter_prompts(
                    num_prompts=3, source_filter=source_filter
                )
            cache[cache_key] = generated if generated else fallback
        except Exception:
            cache[cache_key] = fallback

    return cache[cache_key], cache_key


def handle_chat_question(
    question: str,
    rag: StudyGenRAG,
    top_k: int,
    style: str,
    source_filter: str | None,
) -> None:
    """Run RAG for one question and append both turns to chat history."""
    cleaned = question.strip()
    if not cleaned:
        return
    st.session_state.messages.append({"role": "user", "content": cleaned})
    with st.spinner("Searching your study guides and generating answer..."):
        result = rag.ask(
            cleaned, top_k=top_k, style=style, source_filter=source_filter
        )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "style": style,
        }
    )


init_session_state()

# Check if at least one PDF is indexed
store_exists = LocalVectorStore().exists()
rag = None
tools = None
library_docs = []

if store_exists:
    try:
        rag = load_rag_pipeline()
        tools = StudyTools(rag)
        library_docs = rag.store.list_sources()
    except Exception as exc:
        st.error(f"Could not initialize StudyGen: {exc}")
        st.stop()

# ==============================================================================
# SIDEBAR: SUBJECT LIBRARY & CONTROLS
# ==============================================================================
with st.sidebar:
    st.title("📚 StudyGen")
    st.caption("Your AI Study Workspace")
    st.divider()

    st.subheader("📂 Subject Library")
    uploaded_pdfs = st.file_uploader(
        "Add one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_pdfs:
        if st.button(
            f"Add {len(uploaded_pdfs)} PDF(s) to Library",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Reading and indexing uploaded PDF(s)..."):
                added = add_uploaded_pdfs(uploaded_pdfs)
            load_rag_pipeline.clear()
            st.session_state.starter_prompts_cache = {}
            if added:
                st.success(f"Added {len(added)} PDF(s) to your library!")
            else:
                st.warning("No readable text was found in the uploaded PDF(s).")
            st.rerun()

    # Study scope selector and per-PDF library manager
    if library_docs:
        st.divider()
        doc_names = [d["source"] for d in library_docs]
        scope_options = ["All PDFs"] + doc_names

        if st.session_state.active_scope not in scope_options:
            st.session_state.active_scope = "All PDFs"

        selected_scope = st.selectbox(
            "Study Scope",
            options=scope_options,
            index=scope_options.index(st.session_state.active_scope),
            help="Study across all uploaded chapters together or focus on a single PDF.",
        )
        st.session_state.active_scope = selected_scope

        with st.expander(f"Manage Library ({len(library_docs)} PDFs)", expanded=False):
            for doc in library_docs:
                col_name, col_del = st.columns([4, 1])
                col_name.markdown(f"**{doc['source']}**  \n*{doc['pages']} pages*")
                if col_del.button(
                    "🗑️",
                    key=f"del_{doc['source']}",
                    help=f"Remove {doc['source']} from library",
                ):
                    LocalVectorStore().remove_document(doc["source"])
                    if st.session_state.active_scope == doc["source"]:
                        st.session_state.active_scope = "All PDFs"
                    load_rag_pipeline.clear()
                    reset_study_workspace()
                    st.rerun()

    st.divider()
    with st.expander("Advanced Settings", expanded=False):
        top_k = st.slider(
            "Passages retrieved per answer",
            min_value=1,
            max_value=8,
            value=4,
        )

    if st.button("Reset Workspace", use_container_width=True):
        reset_study_workspace()
        st.rerun()

# Stop cleanly with an onboarding prompt if the library is empty
if not library_docs or rag is None or tools is None:
    st.title("📚 Welcome to StudyGen")
    st.info(
        "Your Subject Library is empty. Upload one or more lecture PDFs in the sidebar to get started."
    )
    st.stop()

active_scope = st.session_state.active_scope
source_filter = None if active_scope == "All PDFs" else active_scope
stats = tools.get_document_stats(source_filter=source_filter)

# Clean Header
st.title("📚 StudyGen Workspace")
if active_scope == "All PDFs":
    if len(library_docs) == 1:
        st.caption(f"Studying: **{library_docs[0]['source']}**")
    else:
        st.caption(
            f"Studying across **{len(library_docs)} PDFs** in your Subject Library"
        )
else:
    st.caption(f"Focused on: **{active_scope}**")

st.divider()

# 5-Tab Student Workspace
tab_chat, tab_summary, tab_cards, tab_quiz, tab_exam = st.tabs(
    [
        "💬 Ask & Learn",
        "📝 Smart Summary",
        "🗂️ Flashcards",
        "✅ Practice Quiz",
        "✍️ Exam Prep",
    ]
)

# ==============================================================================
# TAB 1: ASK & LEARN (DYNAMIC PDF-AWARE STARTER PROMPTS)
# ==============================================================================
with tab_chat:
    style_col, clear_col = st.columns([4, 1])
    with style_col:
        answer_style = st.radio(
            "Answer style",
            options=list(ANSWER_STYLES.keys()),
            horizontal=True,
        )
    with clear_col:
        st.write("")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if not st.session_state.messages:
        starter_prompts, prompt_cache_key = get_starter_prompts(
            tools, active_scope, source_filter, library_docs
        )

        hint_col, refresh_col = st.columns([5, 1])
        hint_col.caption("Suggested questions from your current study guide:")
        if refresh_col.button(
            "🔄 Refresh", key="refresh_starters", use_container_width=True
        ):
            st.session_state.starter_prompts_cache.pop(prompt_cache_key, None)
            st.rerun()

        s_cols = st.columns(len(starter_prompts))
        for idx, starter in enumerate(starter_prompts):
            if s_cols[idx].button(
                starter, key=f"starter_{idx}", use_container_width=True
            ):
                handle_chat_question(
                    starter, rag, top_k, answer_style, source_filter
                )
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("style"):
                st.caption(f"Mode: {msg['style']}")
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("sources", []))

    with st.form("ask_form", clear_on_submit=True):
        input_col, btn_col = st.columns([5, 1])
        user_question = input_col.text_input(
            "Ask a question",
            placeholder="Ask anything from your study guide (press Enter to send)...",
            label_visibility="collapsed",
        )
        submitted = btn_col.form_submit_button(
            "Ask", type="primary", use_container_width=True
        )
        if submitted and user_question.strip():
            handle_chat_question(
                user_question, rag, top_k, answer_style, source_filter
            )
            st.rerun()

# ==============================================================================
# TAB 2: SMART SUMMARY
# ==============================================================================
with tab_summary:
    st.subheader("Generate Focused Study Notes")
    c1, c2 = st.columns([2, 2])
    with c1:
        summary_mode = st.selectbox(
            "Summary format",
            ["Structured Study Notes", "Quick Overview", "Key Terms & Glossary"],
        )
        summary_topic = st.text_input(
            "Optional focus topic",
            placeholder="Leave blank for entire selected scope (e.g., Prompt Engineering)",
            key="summary_topic",
        )
    with c2:
        summary_pages = page_range_selector(
            stats, active_scope, key="summary_pages"
        )
        st.write("")
        if st.button("Generate Summary", type="primary", use_container_width=True):
            try:
                with st.spinner("Generating grounded study notes..."):
                    output = tools.generate_summary(
                        mode=summary_mode,
                        topic=summary_topic,
                        page_range=summary_pages,
                        source_filter=source_filter,
                    )
                st.session_state.summary_output = output
                st.session_state.summary_mode_used = summary_mode
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.summary_output:
        st.divider()
        st.markdown(st.session_state.summary_output)
        st.download_button(
            label="⬇️ Download Notes (.md)",
            data=st.session_state.summary_output,
            file_name="studygen_notes.md",
            mime="text/markdown",
        )

# ==============================================================================
# TAB 3: FLASHCARDS
# ==============================================================================
with tab_cards:
    st.subheader("Active-Recall Flashcards")
    fc1, fc2, fc3 = st.columns([1.2, 1.8, 1.5])
    with fc1:
        num_cards = st.slider("Number of cards", min_value=3, max_value=15, value=8)
    with fc2:
        card_topic = st.text_input(
            "Optional focus topic",
            placeholder="Leave blank for full scope (e.g., RAG pipeline)",
            key="card_topic",
        )
    with fc3:
        card_pages = page_range_selector(stats, active_scope, key="card_pages")

    if st.button("Generate Flashcards", type="primary"):
        try:
            with st.spinner("Building flashcards from your study material..."):
                cards = tools.generate_flashcards(
                    num_cards=num_cards,
                    topic=card_topic,
                    page_range=card_pages,
                    source_filter=source_filter,
                )
            st.session_state.flashcards = cards
            st.session_state.card_index = 0
            st.session_state.show_answer = False
            st.session_state.card_status = {}
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    cards = st.session_state.flashcards
    if cards:
        st.divider()
        total_cards = len(cards)
        idx = st.session_state.card_index
        current = cards[idx]

        mastered_count = sum(
            1 for v in st.session_state.card_status.values() if v == "mastered"
        )
        review_count = sum(
            1 for v in st.session_state.card_status.values() if v == "review"
        )
        st.progress(
            mastered_count / total_cards,
            text=f"Mastered: {mastered_count}/{total_cards}  |  Needs Review: {review_count}",
        )

        status_label = st.session_state.card_status.get(idx)
        badge = ""
        if status_label == "mastered":
            badge = " • ✅ Got It"
        elif status_label == "review":
            badge = " • 🔁 Review Again"

        source_label = current.get("source", "")
        with st.container(border=True):
            st.caption(
                f"Card {idx + 1} of {total_cards} • Topic: **{current['tag']}** • "
                f"**{source_label} (Page {current['page']})**{badge}"
            )
            st.markdown(f"### {current['front']}")

            if st.session_state.show_answer:
                st.divider()
                st.markdown(f"**Answer:** {current['back']}")
                st.caption(f"Reference: [{source_label}, Page {current['page']}]")
            else:
                st.caption("Think of the answer first, then click Flip Card.")

        nav1, nav2, nav3, nav4, nav5 = st.columns(5)
        if nav1.button("⬅️ Previous", disabled=(idx == 0), use_container_width=True):
            st.session_state.card_index -= 1
            st.session_state.show_answer = False
            st.rerun()

        flip_label = (
            "🙈 Hide Answer" if st.session_state.show_answer else "🔄 Flip Card"
        )
        if nav2.button(flip_label, type="primary", use_container_width=True):
            st.session_state.show_answer = not st.session_state.show_answer
            st.rerun()

        if nav3.button("✅ Got It", use_container_width=True):
            st.session_state.card_status[idx] = "mastered"
            if idx + 1 < total_cards:
                st.session_state.card_index += 1
                st.session_state.show_answer = False
            st.rerun()

        if nav4.button("🔁 Review Again", use_container_width=True):
            st.session_state.card_status[idx] = "review"
            if idx + 1 < total_cards:
                st.session_state.card_index += 1
                st.session_state.show_answer = False
            st.rerun()

        if nav5.button(
            "Next ➡️", disabled=(idx == total_cards - 1), use_container_width=True
        ):
            st.session_state.card_index += 1
            st.session_state.show_answer = False
            st.rerun()

        st.write("")
        st.download_button(
            label="⬇️ Export Flashcards (.csv for Anki / Quizlet)",
            data=flashcards_to_csv(cards),
            file_name="studygen_flashcards.csv",
            mime="text/csv",
        )

# ==============================================================================
# TAB 4: PRACTICE QUIZ
# ==============================================================================
with tab_quiz:
    st.subheader("Self-Test Practice Quiz")
    qc1, qc2, qc3, qc4 = st.columns([1, 1, 1.5, 1.5])
    with qc1:
        num_questions = st.slider("Questions", min_value=3, max_value=10, value=5)
    with qc2:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Exam"], index=1)
    with qc3:
        quiz_topic = st.text_input(
            "Optional focus topic",
            placeholder="Leave blank for full scope",
            key="quiz_topic",
        )
    with qc4:
        quiz_pages = page_range_selector(stats, active_scope, key="quiz_pages")

    if st.button("Generate Quiz", type="primary"):
        try:
            with st.spinner("Creating practice questions..."):
                questions = tools.generate_quiz(
                    num_questions=num_questions,
                    difficulty=difficulty,
                    topic=quiz_topic,
                    page_range=quiz_pages,
                    source_filter=source_filter,
                )
            st.session_state.quiz_questions = questions
            st.session_state.quiz_submitted = False
            st.session_state.quiz_id += 1
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    questions = st.session_state.quiz_questions
    if questions:
        st.divider()
        qid = st.session_state.quiz_id

        for i, q in enumerate(questions):
            with st.container(border=True):
                st.markdown(f"**Q{i + 1}. {q['question']}**")
                st.radio(
                    f"Select answer for Q{i + 1}",
                    options=q["options"],
                    index=None,
                    key=f"quiz_{qid}_q_{i}",
                    label_visibility="collapsed",
                    disabled=st.session_state.quiz_submitted,
                )

                if st.session_state.quiz_submitted:
                    chosen = st.session_state.get(f"quiz_{qid}_q_{i}")
                    correct_opt = q["options"][q["correct_index"]]
                    ref_text = (
                        f"[{q['source']}, Page {q['page']}]"
                        if q.get("source")
                        else f"[Page {q['page']}]"
                    )
                    if chosen == correct_opt:
                        st.success(f"Correct! {q['explanation']} {ref_text}")
                    else:
                        chosen_note = (
                            chosen if chosen is not None else "No answer selected"
                        )
                        st.error(
                            f"Your answer: {chosen_note} | Correct answer: **{correct_opt}**\n\n"
                            f"{q['explanation']} {ref_text}"
                        )

        b1, b2 = st.columns([1, 1])
        if not st.session_state.quiz_submitted:
            if b1.button(
                "Submit & Grade Quiz", type="primary", use_container_width=True
            ):
                st.session_state.quiz_submitted = True
                st.rerun()
        else:
            correct_count = 0
            missed_pages = set()
            for i, q in enumerate(questions):
                chosen = st.session_state.get(f"quiz_{qid}_q_{i}")
                if chosen == q["options"][q["correct_index"]]:
                    correct_count += 1
                else:
                    missed_pages.add(q["page"])

            pct = round((correct_count / len(questions)) * 100)
            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Final Score", f"{correct_count} / {len(questions)}")
            r2.metric("Accuracy", f"{pct}%")
            pages_text = (
                ", ".join(f"Page {p}" for p in sorted(missed_pages))
                if missed_pages
                else "None - great job!"
            )
            r3.metric("Pages to Review", pages_text)

            if b2.button("Retake This Quiz", use_container_width=True):
                st.session_state.quiz_submitted = False
                st.session_state.quiz_id += 1
                st.rerun()

# ==============================================================================
# TAB 5: EXAM PREP (2-MARK, 5-MARK, AND VIVA QUESTIONS)
# ==============================================================================
with tab_exam:
    st.subheader("Short-Answer, Long-Answer & Viva Prep")
    ec1, ec2, ec3, ec4 = st.columns([1.4, 0.9, 1.4, 1.3])
    with ec1:
        exam_type = st.selectbox("Question format", EXAM_QUESTION_TYPES)
    with ec2:
        exam_count = st.slider(
            "Questions", min_value=2, max_value=8, value=4, key="exam_count"
        )
    with ec3:
        exam_topic = st.text_input(
            "Optional focus topic",
            placeholder="Leave blank for full scope",
            key="exam_topic",
        )
    with ec4:
        exam_pages = page_range_selector(stats, active_scope, key="exam_pages")

    if st.button("Generate Exam Questions", type="primary"):
        try:
            with st.spinner(f"Preparing {exam_type} questions..."):
                items = tools.generate_exam_qa(
                    question_type=exam_type,
                    num_questions=exam_count,
                    topic=exam_topic,
                    page_range=exam_pages,
                    source_filter=source_filter,
                )
            st.session_state.exam_qa_items = items
            st.session_state.exam_qa_type = exam_type
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    qa_items = st.session_state.exam_qa_items
    if qa_items:
        st.divider()
        top_left, top_right = st.columns([3, 1])
        top_left.caption(
            f"Showing {len(qa_items)} **{st.session_state.exam_qa_type}** questions — "
            "try answering mentally before expanding each model answer."
        )
        reveal_all = top_right.toggle("Reveal all answers", value=False)

        for idx, item in enumerate(qa_items, start=1):
            with st.container(border=True):
                st.markdown(f"**Q{idx}. {item['question']}**")
                st.caption(f"Source: {item['source']} • Page {item['page']}")

                with st.expander(
                    "👁️ View Model Answer & Examiner Key Terms",
                    expanded=reveal_all,
                ):
                    st.markdown(item["model_answer"])
                    if item.get("key_terms"):
                        terms_md = "  ".join(f"`{term}`" for term in item["key_terms"])
                        st.markdown(f"**Examiner Key Terms:** {terms_md}")

        st.write("")
        st.download_button(
            label="⬇️ Download Exam Prep Sheet (.md)",
            data=exam_qa_to_markdown(qa_items, st.session_state.exam_qa_type),
            file_name="studygen_exam_prep.md",
            mime="text/markdown",
        )