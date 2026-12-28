import os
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
        """Format retrieved chunks with filename, page number, and chunk ID for the LLM."""
        blocks = []
        for item in matches:
            source = item["metadata"]["source"]
            page = item["metadata"]["page"]
            chunk_id = item["chunk_id"]
            header = f"Excerpt metadata -> File: {source} | Page: {page} | Chunk: {chunk_id}"
            blocks.append(f"{header}\n{item['text']}")
        return "\n\n---\n\n".join(blocks)

    def ask(self, question: str, top_k: int | None = None) -> dict:
        """Run the full RAG pipeline: Retrieve -> Augment Prompt -> Generate Answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return {"answer": "Please enter a question.", "sources": []}

        matches = self.retrieve(cleaned_question, top_k=top_k)
        context = self._build_context(matches)

        # Strict grounding instructions keep answers faithful to the uploaded PDF
        system_prompt = (
            "You are StudyGen, a helpful study assistant. Answer the student's question "
            "using ONLY the provided Context excerpts from their study guide.\n\n"
            "Rules:\n"
            "1. Rely strictly on facts stated in the Context. Do not add outside knowledge or extra claims.\n"
            "2. Copy the exact Page number from each excerpt's header and cite it using standard ASCII brackets: [Page X].\n"
            "3. If the Context does not contain enough information to answer the question, "
            "respond clearly: 'I could not find that information in the uploaded study guide.'\n"
            "4. Keep the explanation clear, accurate, and beginner-friendly."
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
            max_completion_tokens=1024,
            reasoning_effort="low",
        )

        answer_text = (response.choices[0].message.content or "").strip()
        return {
            "answer": answer_text,
            "sources": matches,
        }


if __name__ == "__main__":
    print("Initializing StudyGen RAG pipeline...")
    rag = StudyGenRAG()
    print(f"Ready! Loaded {len(rag.store.chunks)} chunks | Model: {rag.model_name}\n")

    # Test 2 in-scope questions + 1 out-of-scope question to verify grounding & refusals
    test_questions = [
        "What was ELIZA?",
        "What temperature setting is recommended for StudyGen and why?",
        "What is the capital of France?",
    ]

    for question in test_questions:
        print("=" * 70)
        print(f"Question: {question}\n")

        result = rag.ask(question)
        print("Answer:")
        print(result["answer"])

        print("\nRetrieved Chunks:")
        for rank, src in enumerate(result["sources"], start=1):
            print(
                f"  {rank}. Score: {src['score']:.4f} | "
                f"{src['chunk_id']} (Page {src['metadata']['page']})"
            )
        print()