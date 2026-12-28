import os
import re
import sys
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from embeddings import MiniLMEmbedder
from vector_store import LocalVectorStore

# Ensure Windows CMD displays special PDF symbols (bullets, dashes, arrows) safely
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Load environment variables from .env in the StudyGen root folder
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_MODEL = "openai/gpt-oss-120b"

ANSWER_STYLES = {
    "Concise": (
        "Keep the answer crisp and direct (3-5 sentences or short bullets) "
        "covering only the essential facts."
    ),
    "Exam-Ready": (
        "Structure the answer clearly for exam revision: start with a direct definition "
        "or thesis, followed by well-organized bullet points highlighting key terms and "
        "reasons stated in the guide."
    ),
    "Explain Simply (ELI5)": (
        "Explain the concept in plain, everyday beginner-friendly language. Break down "
        "technical terms step by step without adding facts outside the Context."
    ),
}


def clean_citations(text: str) -> str:
    """Normalize full-width brackets and collapse duplicate adjacent page citations."""
    text = re.sub(r"【\s*Page\s*(\d+)\s*】", r"[Page \1]", text)
    text = re.sub(r"(\[Page\s*\d+\])(?:\s*\1)+", r"\1", text)
    return text


class StudyGenRAG:
    """Retrieve relevant chunks from LocalVectorStore and generate cited answers with Groq."""

    def __init__(
        self,
        store_dir: str | Path = "vector_db",
        model_name: str = DEFAULT_MODEL,
        top_k: int = 4,
        temperature: float = 0.1,
    ):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY was not found in your .env file. "
                "Add GROQ_API_KEY=your_key_here to StudyGen\\.env and try again."
            )

        self.model_name = model_name
        self.top_k = top_k
        self.temperature = temperature

        # Load saved vectors and metadata from disk (no re-embedding needed)
        self.store = LocalVectorStore(store_dir=store_dir)
        self.store.load()

        # Load local ONNX MiniLM embedder to convert incoming questions to vectors
        self.embedder = MiniLMEmbedder()

        # Initialize the official Groq client directly (no LangChain/uuid_utils needed)
        self.client = Groq(api_key=api_key)

    def retrieve(self, question: str, top_k: int | None = None) -> list[dict]:
        """Embed the question and fetch the top matching chunks from vector_db/."""
        k = top_k if top_k is not None else self.top_k
        query_vector = self.embedder.embed_query(question)
        return self.store.search(query_vector, top_k=k)

    def _build_context(self, matches: list[dict]) -> str:
        """Format retrieved chunks with filename and page number for the LLM."""
        blocks = []
        for item in matches:
            source = item["metadata"]["source"]
            page = item["metadata"]["page"]
            header = f"Excerpt metadata -> File: {source} | Page: {page}"
            blocks.append(f"{header}\n{item['text']}")
        return "\n\n---\n\n".join(blocks)

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        style: str = "Concise",
    ) -> dict:
        """Run the full RAG pipeline: Retrieve -> Augment Prompt -> Generate Answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return {"answer": "Please enter a question.", "sources": []}

        matches = self.retrieve(cleaned_question, top_k=top_k)
        context = self._build_context(matches)
        style_guide = ANSWER_STYLES.get(style, ANSWER_STYLES["Concise"])

        # Strict grounding instructions keep answers faithful to the uploaded PDF
        system_prompt = (
            "You are StudyGen, a helpful study assistant. Answer the student's question "
            "using ONLY the provided Context excerpts from their study guide.\n\n"
            "Rules:\n"
            "1. Rely strictly on facts stated in the Context. Do not add outside knowledge or extra claims.\n"
            "2. Copy the exact Page number from each excerpt's header and cite it using standard ASCII brackets: [Page X].\n"
            "3. If the Context does not contain enough information to answer the question, "
            "respond clearly: 'I could not find that information in the uploaded study guide.'\n"
            f"4. Style instruction ({style}): {style_guide}"
        )

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {cleaned_question}\n\n"
            "Answer using only the Context above and cite page numbers:"
        )

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_completion_tokens=1200,
            reasoning_effort="low",
        )

        raw_answer = (response.choices[0].message.content or "").strip()
        return {
            "answer": clean_citations(raw_answer),
            "sources": matches,
        }


if __name__ == "__main__":
    print("Initializing StudyGen RAG pipeline...")
    rag = StudyGenRAG()
    print(f"Ready! Loaded {len(rag.store.chunks)} chunks | Model: {rag.model_name}\n")

    test_cases = [
        ("What was ELIZA?", "Explain Simply (ELI5)"),
        ("What temperature setting is recommended for StudyGen and why?", "Exam-Ready"),
        ("What is the capital of France?", "Concise"),
    ]

    for question, style in test_cases:
        print("=" * 70)
        print(f"Style: {style} | Question: {question}\n")

        result = rag.ask(question, style=style)
        print("Answer:")
        print(result["answer"])
        print()