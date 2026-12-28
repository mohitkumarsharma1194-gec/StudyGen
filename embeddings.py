import sys
import unicodedata
from pathlib import Path
import numpy as np
import onnxruntime as ort

# Ensure Windows CMD displays special PDF symbols (bullets, dashes, arrows) safely
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class MiniLMEmbedder:
    """Convert text into normalized embedding vectors using ONNX MiniLM + pure Python WordPiece."""

    def __init__(
        self,
        model_path: str | Path = "models/minilm/model.onnx",
        vocab_path: str | Path = "models/minilm/vocab.txt",
        max_length: int = 256,
    ):
        self.model_path = Path(model_path)
        self.vocab_path = Path(vocab_path)
        self.max_length = max_length

        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        if not self.vocab_path.exists():
            raise FileNotFoundError(f"Vocab file not found: {self.vocab_path}")

        # Load vocabulary mapping (token string -> integer ID)
        # rstrip("\r\n") handles Windows line endings cleanly
        with open(self.vocab_path, "r", encoding="utf-8") as f:
            self.vocab = {line.rstrip("\r\n"): idx for idx, line in enumerate(f)}

        # Standard BERT/MiniLM special token IDs
        self.pad_id = self.vocab.get("[PAD]", 0)
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)

        # Load the ONNX model on CPU using onnxruntime
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        # Detect which input tensors this specific model.onnx expects
        self.input_names = [inp.name for inp in self.session.get_inputs()]

    def _is_punctuation(self, char: str) -> bool:
        """Return True for ASCII punctuation and Unicode punctuation categories."""
        code = ord(char)
        if (
            (33 <= code <= 47)
            or (58 <= code <= 64)
            or (91 <= code <= 96)
            or (123 <= code <= 126)
        ):
            return True
        return unicodedata.category(char).startswith("P")

    def _basic_tokenize(self, text: str) -> list[str]:
        """Lowercase, strip accents, drop control characters, and separate punctuation."""
        text = unicodedata.normalize("NFD", text.lower())
        cleaned = []

        for char in text:
            category = unicodedata.category(char)
            if category == "Mn" or char == "\ufffd":
                continue
            if char in ("\t", "\n", "\r") or category == "Zs":
                cleaned.append(" ")
            elif category.startswith("C"):
                continue
            elif self._is_punctuation(char):
                cleaned.append(f" {char} ")
            else:
                cleaned.append(char)

        return "".join(cleaned).split()

    def _wordpiece_tokenize(self, word: str) -> list[int]:
        """Break a single word into known vocab sub-word IDs using longest-match."""
        if len(word) > 100:
            return [self.unk_id]

        sub_ids = []
        start = 0

        while start < len(word):
            end = len(word)
            found_id = None

            while start < end:
                piece = word[start:end]
                if start > 0:
                    piece = "##" + piece  # BERT marks continuation sub-words with "##"
                if piece in self.vocab:
                    found_id = self.vocab[piece]
                    break
                end -= 1

            if found_id is None:
                return [self.unk_id]

            sub_ids.append(found_id)
            start = end

        return sub_ids

    def _encode_text(self, text: str) -> list[int]:
        """Convert one text string into [CLS] ...token IDs... [SEP]."""
        token_ids = [self.cls_id]
        max_content_tokens = self.max_length - 2  # Reserve slots for [CLS] and [SEP]

        for word in self._basic_tokenize(text):
            token_ids.extend(self._wordpiece_tokenize(word))
            if len(token_ids) - 1 >= max_content_tokens:
                token_ids = token_ids[: 1 + max_content_tokens]
                break

        token_ids.append(self.sep_id)
        return token_ids

    def _mean_pool_and_normalize(
        self, model_output: np.ndarray, attention_mask: np.ndarray
    ) -> np.ndarray:
        """Average real (non-padding) token vectors and scale each vector to length 1.0."""
        if model_output.ndim == 3:
            mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
            weighted_sum = np.sum(model_output * mask_expanded, axis=1)
            token_counts = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
            pooled = weighted_sum / token_counts
        else:
            pooled = model_output

        # L2 normalization lets us compute cosine similarity with a simple dot product
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
        return normalized.astype(np.float32)

    def embed_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Embed a list of strings into a float32 NumPy array of shape (len(texts), dim)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        all_batches = []

        for start_idx in range(0, len(texts), batch_size):
            batch_texts = texts[start_idx : start_idx + batch_size]
            encoded = [self._encode_text(t) for t in batch_texts]

            # Pad only up to the longest text in this batch
            batch_max_len = max(len(ids) for ids in encoded)
            input_ids = np.full((len(encoded), batch_max_len), self.pad_id, dtype=np.int64)
            attention_mask = np.zeros((len(encoded), batch_max_len), dtype=np.int64)

            for row, ids in enumerate(encoded):
                input_ids[row, : len(ids)] = ids
                attention_mask[row, : len(ids)] = 1

            feed = {}
            if "input_ids" in self.input_names:
                feed["input_ids"] = input_ids
            if "attention_mask" in self.input_names:
                feed["attention_mask"] = attention_mask
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self.session.run(None, feed)
            batch_vectors = self._mean_pool_and_normalize(outputs[0], attention_mask)
            all_batches.append(batch_vectors)

        return np.vstack(all_batches)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single user question into a 1D normalized vector."""
        return self.embed_texts([query])[0]


if __name__ == "__main__":
    from ingestion import load_pdf, chunk_pages

    data_dir = Path("data")
    pdf_files = list(data_dir.glob("*.pdf"))

    if not pdf_files:
        print("No PDF found in the 'data' folder.")
    else:
        print("Loading PDF and creating chunks...")
        pages = load_pdf(str(pdf_files[0]))
        chunks = chunk_pages(pages, chunk_size=800, chunk_overlap=150)

        print("Loading local ONNX MiniLM model...")
        embedder = MiniLMEmbedder()
        print(f"Vocab size: {len(embedder.vocab)} | Model inputs: {embedder.input_names}")

        # Embed all chunks
        texts = [c["text"] for c in chunks]
        vectors = embedder.embed_texts(texts)
        print(f"Embedded {vectors.shape[0]} chunks -> vector shape: {vectors.shape}")
        print(f"First vector length (should be ~1.0): {np.linalg.norm(vectors[0]):.4f}\n")

        # Quick semantic search sanity check
        sample_question = "What was ELIZA?"
        query_vec = embedder.embed_query(sample_question)
        scores = vectors @ query_vec
        top_indices = np.argsort(scores)[::-1][:3]

        print(f"Test Question: {sample_question}")
        print("--- Top 3 Matching Chunks ---")
        for rank, idx in enumerate(top_indices, start=1):
            chunk = chunks[idx]
            snippet = chunk["text"][:140].replace("\n", " ")
            print(
                f"{rank}. Score: {scores[idx]:.4f} | {chunk['chunk_id']} "
                f"(Page {chunk['metadata']['page']}) -> {snippet}..."
            )