import json
import sys
from pathlib import Path
import numpy as np

# Ensure Windows CMD displays special PDF symbols (bullets, dashes, arrows) safely
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class LocalVectorStore:
    """Save, load, and search chunk embeddings locally using NumPy + JSON."""

    def __init__(self, store_dir: str | Path = "vector_db"):
        self.store_dir = Path(store_dir)
        self.vectors_path = self.store_dir / "embeddings.npy"
        self.chunks_path = self.store_dir / "chunks.json"

        # Populated after save() or load()
        self.vectors: np.ndarray | None = None
        self.chunks: list[dict] = []

    def exists(self) -> bool:
        """Return True if both saved vector and metadata files are present on disk."""
        return self.vectors_path.exists() and self.chunks_path.exists()

    def save(self, vectors: np.ndarray, chunks: list[dict]) -> None:
        """Persist embedding vectors (.npy) and chunk text/metadata (.json) to disk."""
        if len(vectors) != len(chunks):
            raise ValueError(
                f"Vector count ({len(vectors)}) does not match chunk count ({len(chunks)})."
            )

        self.store_dir.mkdir(parents=True, exist_ok=True)
        vectors_f32 = np.asarray(vectors, dtype=np.float32)

        # Save numeric vectors in compact binary format
        np.save(self.vectors_path, vectors_f32)

        # Save text and metadata as UTF-8 JSON so special characters stay readable
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        self.vectors = vectors_f32
        self.chunks = chunks

    def load(self) -> None:
        """Load previously saved vectors and chunk metadata from disk."""
        if not self.exists():
            raise FileNotFoundError(
                f"Vector store files not found in '{self.store_dir}'. "
                "Run vector_store.py first to build the index."
            )

        vectors = np.load(self.vectors_path)
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        if len(vectors) != len(chunks):
            raise ValueError(
                f"Saved store is out of sync: {len(vectors)} vectors vs {len(chunks)} chunks."
            )

        self.vectors = vectors
        self.chunks = chunks

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[dict]:
        """Return the top_k most similar chunks ranked by cosine similarity."""
        if self.vectors is None or not self.chunks:
            self.load()

        assert self.vectors is not None
        if self.vectors.size == 0:
            return []

        q_vec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if self.vectors.shape[1] != q_vec.shape[0]:
            raise ValueError(
                f"Query vector dimension ({q_vec.shape[0]}) does not match "
                f"stored dimension ({self.vectors.shape[1]})."
            )

        # Because all vectors are L2-normalized to length 1.0, dot product == cosine similarity
        scores = self.vectors @ q_vec
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append({
                "score": float(scores[idx]),
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"],
            })

        return results


if __name__ == "__main__":
    from ingestion import load_pdf, chunk_pages
    from embeddings import MiniLMEmbedder

    data_dir = Path("data")
    pdf_files = list(data_dir.glob("*.pdf"))

    if not pdf_files:
        print("No PDF found in the 'data' folder.")
    else:
        print(f"1. Reading and chunking: {pdf_files[0].name}")
        pages = load_pdf(str(pdf_files[0]))
        chunks = chunk_pages(pages, chunk_size=800, chunk_overlap=150)

        print("2. Embedding chunks with local ONNX MiniLM...")
        embedder = MiniLMEmbedder()
        vectors = embedder.embed_texts([c["text"] for c in chunks])

        print("3. Saving vector store to 'vector_db/'...")
        store = LocalVectorStore()
        store.save(vectors, chunks)
        print(f"Saved: {store.vectors_path} and {store.chunks_path}")

        # Open a brand-new instance to prove loading from disk works without re-embedding
        print("\n4. Reloading vector store from disk...")
        reloaded_store = LocalVectorStore()
        reloaded_store.load()
        print(
            f"Loaded {len(reloaded_store.chunks)} chunks | "
            f"matrix shape: {reloaded_store.vectors.shape}\n"
        )

        # Test two different topics from your handbook
        test_questions = [
            "What was ELIZA?",
            "What is prompt engineering?",
        ]
        for question in test_questions:
            query_vec = embedder.embed_query(question)
            matches = reloaded_store.search(query_vec, top_k=3)

            print(f"Question: {question}")
            for rank, item in enumerate(matches, start=1):
                snippet = item["text"][:120].replace("\n", " ")
                print(
                    f"  {rank}. Score: {item['score']:.4f} | {item['chunk_id']} "
                    f"(Page {item['metadata']['page']}) -> {snippet}..."
                )
            print()