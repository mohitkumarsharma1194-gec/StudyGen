import csv
import io
from pathlib import Path
import streamlit as st

from ingestion import load_pdf, chunk_pages
from embeddings import MiniLMEmbedder
from vector_store import LocalVectorStore
from rag import StudyGenRAG, ANSWER_STYLES
from study_tools import StudyTools

# Wide layout gives tabs, metrics, flashcards, and quiz options room to breathe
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
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_study_workspace() -> None:
    """Clear generated chat, summary, flashcards, and quiz after indexing a new PDF."""
    st.session_state.messages = []
    st.session_state.summary_output = ""
    st.session_state.flashcards = []
    st.session_state.card_index = 0
    st.session_state.show_answer = False
    st.session_state.card_status = {}
    st.session_state.quiz_questions = []
    st.session_state.quiz_submitted = False
    st.session_state.quiz_id += 1


def index_uploaded_pdf(uploaded_file) -> int:
    """Save an uploaded PDF to data/, chunk it, embed it, and rebuild vector_db/."""
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(uploaded_file.name).name
    pdf_path = data_dir / safe_name
    pdf_path.write_bytes(uploaded_file.getbuffer())

    pages = load_pdf(str(pdf_path))
    chunks = chunk_pages(pages, chunk_size=800, chunk_overlap=150)

    embedder = MiniLMEmbedder()
    vectors = embedder.embed_texts([c["text"] for c in chunks])

    store = LocalVectorStore()
    store.save(vectors, chunks)
    return len(chunks)


def page_range_selector(stats: dict, key: str) -> tuple[int, int]:
    """Render a safe page-range slider (handles single-page PDFs without crashing)."""
    min_p = stats["min_page"]
    max_p = stats["max_page"]
    if min_p >= max_p:
        st.caption(f"Page scope: Page {min_p} (single-page PDF)")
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
    writer.writerow(["Front", "Back", "Tag", "Page"])
    for card in cards:
        writer.writerow([card["front"], card["back"], card["tag"], card["page"]])
    return buffer.getvalue()


def render_sources(sources: list[dict]) -> None:
    """Show retrieved chunks inside a collapsible drawer below each chat answer."""
    if not sources:
        return
    with st.expander("View retrieved sources"):
        for rank, src in enumerate(sources, start=1):
            page = src["metadata"]["page"]
            source_name = src["metadata"]["source"]
            score = src["score"]
            snippet = src["text"][:220].replace("\n", " ")
            st.markdown(
                f"**{rank}. Page {page}** (`{src['chunk_id']}` | "
                f"Score: `{score:.4f}` | {source_name})\n\n"
                f"> {snippet}..."
            )


def handle_chat_question(
    question: str, rag: StudyGenRAG, top_k: int, style: str
) -> None:
    """Run RAG for one question and append both turns to chat history."""
    cleaned = question.strip()
    if not cleaned:
        return
    st.session_state.messages.append({"role": "user", "content": cleaned})
    with st.spinner("Searching study guide and generating answer..."):
        result = rag.ask(cleaned, top_k=top_k, style=style)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "style": style,
        }
    )


init_session_state()

# Sidebar: PDF upload, retrieval controls, and workspace reset
with st.sidebar:
    st.title("📚 StudyGen")
    st.caption("Local ONNX MiniLM + Groq 120B")
    st.divider()

    st.subheader("Retrieval Settings")
    top_k = st.slider(
        "Chunks retrieved per question (top_k)",
        min_value=1,
        max_value=8,
        value=4,
    )

    st.divider()
    st.subheader("Upload Study Guide (PDF)")
    uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_pdf is not None:
        if st.button("Process & Index PDF", type="primary", use_container_width=True):
            with st.spinner("Reading, chunking, and embedding PDF..."):
                chunk_count = index_uploaded_pdf(uploaded_pdf)
            load_rag_pipeline.clear()
            reset_study_workspace()
            st.success(f"Indexed {chunk_count} chunks from {uploaded_pdf.name}!")
            st.rerun()

    st.divider()
    if st.button("Reset Workspace", use_container_width=True):
        reset_study_workspace()
        st.rerun()

# Require an indexed vector_db/ before loading tabs
if not LocalVectorStore().exists():
    st.title("📚 Welcome to StudyGen")
    st.info("No indexed PDF found yet. Upload a PDF in the sidebar to begin.")
    st.stop()

try:
    rag = load_rag_pipeline()
    tools = StudyTools(rag)
    stats = tools.get_document_stats()
except Exception as exc:
    st.error(f"Could not initialize StudyGen: {exc}")
    st.stop()

# Header + Document Metrics Bar
active_doc = stats["sources"][0] if stats["sources"] else "Unknown PDF"
st.title("📚 StudyGen Workspace")
st.caption(f"Active Study Guide: **{active_doc}**")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Pages Indexed", stats["total_pages"])
m2.metric("Text Chunks", stats["total_chunks"])
m3.metric("Active LLM", "gpt-oss-120b")
m4.metric("Embeddings", "Local ONNX")

st.divider()

# 4-Tab Student Workspace
tab_chat, tab_summary, tab_cards, tab_quiz = st.tabs(
    ["💬 Ask & Learn", "📝 Smart Summary", "🗂️ Flashcards", "✅ Practice Quiz"]
)

# ==============================================================================
# TAB 1: ASK & LEARN (CHAT WITH ANSWER STYLES)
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

    # Starter prompts when the chat is fresh
    if not st.session_state.messages:
        st.caption("Try a quick starter prompt:")
        starter_prompts = [
            "What are the main topics covered in this study guide?",
            "Explain the most important concepts in simple terms.",
            "List the key techniques or steps recommended in this guide.",
        ]
        s_cols = st.columns(len(starter_prompts))
        for idx, starter in enumerate(starter_prompts):
            if s_cols[idx].button(starter, key=f"starter_{idx}", use_container_width=True):
                handle_chat_question(starter, rag, top_k, answer_style)
                st.rerun()

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("style"):
                st.caption(f"Mode: {msg['style']}")
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("sources", []))

    # Question input form (works cleanly inside tabs across all Streamlit versions)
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
            handle_chat_question(user_question, rag, top_k, answer_style)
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
            placeholder="Leave blank for entire selected range (e.g., Prompt Engineering)",
            key="summary_topic",
        )
    with c2:
        summary_pages = page_range_selector(stats, key="summary_pages")
        st.write("")
        if st.button("Generate Summary", type="primary", use_container_width=True):
            try:
                with st.spinner("Generating grounded study notes..."):
                    output = tools.generate_summary(
                        mode=summary_mode,
                        topic=summary_topic,
                        page_range=summary_pages,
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
# TAB 3: FLASHCARDS (ACTIVE RECALL + CSV EXPORT)
# ==============================================================================
with tab_cards:
    st.subheader("Active-Recall Flashcards")
    fc1, fc2, fc3 = st.columns([1.2, 1.8, 1.5])
    with fc1:
        num_cards = st.slider("Number of cards", min_value=3, max_value=15, value=8)
    with fc2:
        card_topic = st.text_input(
            "Optional focus topic",
            placeholder="Leave blank for full range (e.g., RAG pipeline)",
            key="card_topic",
        )
    with fc3:
        card_pages = page_range_selector(stats, key="card_pages")

    if st.button("Generate Flashcards", type="primary"):
        try:
            with st.spinner("Building flashcards from your study guide..."):
                cards = tools.generate_flashcards(
                    num_cards=num_cards,
                    topic=card_topic,
                    page_range=card_pages,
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

        # Mastery tracker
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

        # Card surface
        status_label = st.session_state.card_status.get(idx)
        badge = ""
        if status_label == "mastered":
            badge = " • ✅ Got It"
        elif status_label == "review":
            badge = " • 🔁 Review Again"

        with st.container(border=True):
            st.caption(
                f"Card {idx + 1} of {total_cards} • Topic: **{current['tag']}** • "
                f"Source: **Page {current['page']}**{badge}"
            )
            st.markdown(f"### {current['front']}")

            if st.session_state.show_answer:
                st.divider()
                st.markdown(f"**Answer:** {current['back']}")
                st.caption(f"Reference: [Page {current['page']}]")
            else:
                st.caption("Think of the answer first, then click Flip Card.")

        # Navigation and mastery controls
        nav1, nav2, nav3, nav4, nav5 = st.columns(5)
        if nav1.button("⬅️ Previous", disabled=(idx == 0), use_container_width=True):
            st.session_state.card_index -= 1
            st.session_state.show_answer = False
            st.rerun()

        flip_label = "🙈 Hide Answer" if st.session_state.show_answer else "🔄 Flip Card"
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
# TAB 4: PRACTICE QUIZ (MCQ + GRADING + MISSED PAGES)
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
            placeholder="Leave blank for full range",
            key="quiz_topic",
        )
    with qc4:
        quiz_pages = page_range_selector(stats, key="quiz_pages")

    if st.button("Generate Quiz", type="primary"):
        try:
            with st.spinner("Creating practice questions..."):
                questions = tools.generate_quiz(
                    num_questions=num_questions,
                    difficulty=difficulty,
                    topic=quiz_topic,
                    page_range=quiz_pages,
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
                    if chosen == correct_opt:
                        st.success(
                            f"Correct! {q['explanation']} [Page {q['page']}]"
                        )
                    else:
                        chosen_note = chosen if chosen is not None else "No answer selected"
                        st.error(
                            f"Your answer: {chosen_note} | Correct answer: **{correct_opt}**\n\n"
                            f"{q['explanation']} [Page {q['page']}]"
                        )

        b1, b2 = st.columns([1, 1])
        if not st.session_state.quiz_submitted:
            if b1.button("Submit & Grade Quiz", type="primary", use_container_width=True):
                st.session_state.quiz_submitted = True
                st.rerun()
        else:
            # Compute final score and identify pages to re-read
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