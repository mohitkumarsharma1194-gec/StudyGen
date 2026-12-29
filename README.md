# 📚 StudyGen — AI Study Workspace

StudyGen is a local-first, Retrieval-Augmented Generation (RAG) study assistant built for students. Upload one or multiple lecture PDFs into a personal Subject Library to ask source-grounded questions, generate structured revision notes, practice active-recall flashcards, take self-graded MCQ quizzes, and prepare for 2-mark, 5-mark, and viva exams.

## ✨ Key Features

- **📂 Multi-PDF Subject Library:** Upload and index multiple lecture PDFs without overwriting earlier files. Switch study scope seamlessly between **All PDFs** or a single chapter, and remove individual documents anytime.
- **💬 Ask & Learn:** Grounded Q&A strictly from your uploaded PDFs with clean `[Page X]` citations, collapsible source excerpts, three answer styles (*Concise*, *Exam-Ready*, *Explain Simply / ELI5*), and **automatic PDF-aware starter prompts** that refresh when your files or scope change.
- **📝 Smart Summary:** Generate *Structured Study Notes*, *Quick Overviews*, or *Key Terms & Glossaries* filtered by topic or page range, with one-click `.md` export.
- **🗂️ Active-Recall Flashcards:** Interactive flip cards with topic tags, source page references, **Got It / Review Again** mastery tracking, and `.csv` export compatible with Anki and Quizlet.
- **✅ Practice Quiz:** Customizable MCQs (*Easy*, *Medium*, *Exam*) with instant grading, answer explanations, source references, and a summary of missed pages to re-read.
- **✍️ Exam Prep:** Generate **2-Mark Short Answer**, **5-Mark Long Answer**, and **Viva / Oral Prep** questions with collapsible model answers, examiner key-term checklists, and `.md` export.
- **⚡ Local-First Privacy & Speed:** Runs embeddings locally via ONNX Runtime (`all-MiniLM-L6-v2`) and stores vectors in lightweight local NumPy/JSON files—no external vector database server required.

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend UI** | Streamlit (5-tab workspace + custom theme) |
| **LLM Inference** | Groq API (`openai/gpt-oss-120b`) |
| **Local Embeddings** | ONNX Runtime (`all-MiniLM-L6-v2` via `model.onnx` + `vocab.txt`) |
| **Vector Store** | Custom local NumPy (`.npy`) + JSON store with cosine similarity & file filtering |
| **PDF Ingestion** | `pypdf` with overlapping text chunking and page metadata |

## 📁 Project Structure

```text
StudyGen/
├── .streamlit/
│   └── config.toml        # Custom Streamlit theme
├── app.py                 # 5-tab Streamlit UI & Subject Library sidebar
├── ingestion.py           # PDF page extraction & overlapping chunker
├── embeddings.py          # Local ONNX MiniLM-L6-v2 embedder
├── vector_store.py        # Multi-PDF NumPy/JSON vector store & search
├── rag.py                 # Grounded RAG pipeline, answer styles & citation cleanup
├── study_tools.py         # Summary, Flashcard, Quiz, Exam Q&A & starter prompt generators
├── requirements.txt       # Python dependencies
├── .env                   # API keys (ignored by Git)
├── data/                  # Uploaded PDFs (local only)
├── models/                # Local ONNX model & vocab files (local only)
└── vector_db/             # Saved vectors & chunk metadata (local only)