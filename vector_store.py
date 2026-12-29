import json
from pathlib import Path
import numpy as np


class LocalVectorStore:
    """Local NumPy + JSON vector store supporting multiple PDFs and per-file filtering."""

    def __init__(self, store_dir: str | Path = "vector_db"):
        self.store_dir = Path(store_dir)
        self.vectors: np.ndarray | None = None
        self.chunks: list[dict] = []
        self.vectors_path, self.chunks_path = self._resolve_paths()

    def _resolve_paths(self) -> tuple[Path, Path]:
        """Auto-detect existing .npy/.json filenames in vector_db/ so old indexes keep working."""
        vec_path = self.store_dir / "vectors.npy"
        chk_path = self.store_dir / "chunks.json"

        if self.store_dir.exists():
            if not vec_path.exists():
                for candidate in [self.store_dir / "embeddings.npy", *sorted(self.store_dir.glob("*.npy"))]:
                    if candidate.exists():
                        vec_path = candidate
                        break

            if not chk_path.exists():
                for candidate in [self.store_dir / "metadata.json", *sorted(self.store_dir.glob("*.json"))]:
                    if candidate.exists():
                        chk_path = candidate
                        break

        return vec_path, chk_path

    def exists(self) -> bool:
        """Return True if a non-empty vector index is saved on disk."""
        self.vectors_path, self.chunks_path = self._resolve_paths()
        return self.vectors_path.exists() and self.chunks_path.exists()

    def save(self, vectors: np.ndarray, chunks: list[dict]) -> None:
        """Save vectors and chunk metadata to disk."""
        self.store_dir.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        np.save(self.vectors_path, arr)
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        self.vectors = arr
        self.chunks = chunks

    def load(self) -> None:
        """Load saved vectors and chunk metadata from disk into memory."""
        if not self.exists():
            raise FileNotFoundError(
                f"Vector store not found in '{self.store_dir}'. Upload or index a PDF first."
            )

        self.vectors = np.load(self.vectors_path).astype(np.float32)
        if self.vectors.ndim == 1:
            self.vectors = self.vectors.reshape(1, -1)

        with open(self.chunks_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.chunks = raw.get("chunks", []) if isinstance(raw, dict) else raw

    def list_sources(self) -> list[dict]:
        """Return each indexed PDF with its page count and chunk count."""
        if not self.chunks and self.exists():
            self.load()

        grouped: dict[str, dict] = {}
        for chunk in self.chunks:
            src = chunk["metadata"]["source"]
            page = int(chunk["metadata"]["page"])
            if src not in grouped:
                grouped[src] = {"source": src, "pages": set(), "chunks": 0}
            grouped[src]["pages"].add(page)
            grouped[src]["chunks"] += 1

        return [
            {
                "source": name,
                "pages": len(info["pages"]),
                "chunks": info["chunks"],
            }
            for name, info in sorted(grouped.items())
        ]

    def add_document(
        self,
        new_vectors: np.ndarray,
        new_chunks: list[dict],
        source_name: str,
    ) -> int:
        """Append a PDF to the library (replaces existing chunks if the same filename is re-uploaded)."""
        new_arr = np.asarray(new_vectors, dtype=np.float32)
        if new_arr.ndim == 1:
            new_arr = new_arr.reshape(1, -1)

        if self.exists():
            if self.vectors is None or not self.chunks:
                self.load()

            # Keep chunks from all OTHER PDFs so re-uploading a file never creates duplicates
            keep_idx = [
                i for i, c in enumerate(self.chunks)
                if c["metadata"]["source"] != source_name
            ]
            if keep_idx:
                kept_vectors = self.vectors[keep_idx]
                kept_chunks = [self.chunks[i] for i in keep_idx]
                combined_vectors = np.vstack([kept_vectors, new_arr])
                combined_chunks = kept_chunks + new_chunks
            else:
                combined_vectors = new_arr
                combined_chunks = list(new_chunks)
        else:
            combined_vectors = new_arr
            combined_chunks = list(new_chunks)

        self.save(combined_vectors, combined_chunks)
        return len(new_chunks)

    def remove_document(self, source_name: str) -> int:
        """Remove one PDF from the library and return how many PDFs remain."""
        if not self.exists():
            return 0
        if self.vectors is None or not self.chunks:
            self.load()

        keep_idx = [
            i for i, c in enumerate(self.chunks)
            if c["metadata"]["source"] != source_name
        ]

        if not keep_idx:
            # Last PDF removed: delete index files cleanly
            if self.vectors_path.exists():
                self.vectors_path.unlink()
            if self.chunks_path.exists():
                self.chunks_path.unlink()
            self.vectors = None
            self.chunks = []
            return 0

        self.save(self.vectors[keep_idx], [self.chunks[i] for i in keep_idx])
        return len(self.list_sources())

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 4,
        source_filter: str | None = None,
    ) -> list[dict]:
        """Run cosine similarity search across all PDFs or a single selected PDF."""
        if self.vectors is None or not self.chunks:
            self.load()

        # Filter indices when studying a single PDF
        if source_filter and source_filter != "All PDFs":
            candidate_idx = [
                i for i, c in enumerate(self.chunks)
                if c["metadata"]["source"] == source_filter
            ]
        else:
            candidate_idx = list(range(len(self.chunks)))

        if not candidate_idx:
            return []

        sub_vectors = self.vectors[candidate_idx]
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)

        # Cosine similarity (safe against zero-norm vectors)
        q_norm = max(float(np.linalg.norm(q)), 1e-12)
        v_norms = np.clip(np.linalg.norm(sub_vectors, axis=1), 1e-12, None)
        scores = (sub_vectors @ q) / (v_norms * q_norm)

        k = min(top_k, len(candidate_idx))
        top_local = np.argsort(scores)[::-1][:k]

        results = []
        for local_pos in top_local:
            orig_idx = candidate_idx[int(local_pos)]
            item = dict(self.chunks[orig_idx])
            item["score"] = float(scores[int(local_pos)])
            results.append(item)

        return results