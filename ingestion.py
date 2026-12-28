import sys
from pathlib import Path
from pypdf import PdfReader

# Ensure Windows CMD can display special PDF symbols (bullets, dashes, arrows) safely
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_pdf(pdf_path: str) -> list[dict]:
    """Read a PDF file and return one dictionary per page with text and metadata."""
    reader = PdfReader(pdf_path)
    source_name = Path(pdf_path).name  # Keep only the filename, not the full path
    pages = []

    for index, page in enumerate(reader.pages):
        # Extract text from the page; fall back to "" if a page is blank or image-only
        text = page.extract_text() or ""

        pages.append({
            "text": text,
            "metadata": {
                "source": source_name,
                # Add 1 so page numbers match what you see in a PDF viewer
                "page": index + 1,
            },
        })

    return pages


def _split_long_text(text: str, max_size: int, separators: list[str]) -> list[str]:
    """Break text into pieces <= max_size using natural boundaries first."""
    if len(text) <= max_size:
        return [text]

    for idx, sep in enumerate(separators):
        if sep == "":
            # Last resort: hard-slice if a single unbroken string exceeds max_size
            return [text[i : i + max_size] for i in range(0, len(text), max_size)]

        if sep in text:
            parts = text.split(sep)
            pieces = []
            current = ""
            remaining_seps = separators[idx + 1 :]

            for part_idx, part in enumerate(parts):
                # Re-attach the separator except on the final part so punctuation stays intact
                piece = part if part_idx == len(parts) - 1 else part + sep

                if len(current) + len(piece) <= max_size:
                    current += piece
                else:
                    if current.strip():
                        pieces.append(current.strip())
                    current = ""

                    # If this single part is still too big, split it with the next smaller separator
                    if len(piece) > max_size:
                        pieces.extend(_split_long_text(piece, max_size, remaining_seps))
                    else:
                        current = piece

            if current.strip():
                pieces.append(current.strip())

            return pieces

    return [text.strip()]


def split_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    """Split a single page's text into overlapping chunks along natural breaks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    if len(cleaned_text) <= chunk_size:
        return [cleaned_text]

    # Split core pieces smaller so adding overlap keeps final chunks near chunk_size
    effective_size = chunk_size - chunk_overlap
    separators = ["\n\n", "\n", ". ", " ", ""]
    raw_pieces = _split_long_text(cleaned_text, effective_size, separators)

    chunks = []
    for idx, piece in enumerate(raw_pieces):
        if idx == 0 or chunk_overlap <= 0:
            chunks.append(piece)
            continue

        # Borrow up to chunk_overlap characters from the end of the previous raw piece
        tail = raw_pieces[idx - 1][-chunk_overlap:]
        # Skip forward to the first space so the overlap starts at a whole word
        first_space = tail.find(" ")
        if first_space != -1 and first_space < len(tail) - 1:
            tail = tail[first_space + 1 :]

        chunks.append(f"{tail} {piece}".strip())

    return chunks


def chunk_pages(
    pages: list[dict], chunk_size: int = 800, chunk_overlap: int = 150
) -> list[dict]:
    """Split loaded PDF pages into chunks while keeping source and page metadata attached."""
    all_chunks = []

    for page in pages:
        page_num = page["metadata"]["page"]
        source_name = page["metadata"]["source"]
        text_chunks = split_text(
            page["text"], chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

        for chunk_idx, chunk_text in enumerate(text_chunks):
            all_chunks.append({
                "chunk_id": f"p{page_num}_c{chunk_idx + 1}",
                "text": chunk_text,
                "metadata": {
                    "source": source_name,
                    "page": page_num,
                    "chunk_index": chunk_idx + 1,
                },
            })

    return all_chunks


if __name__ == "__main__":
    data_dir = Path("data")
    pdf_files = list(data_dir.glob("*.pdf"))

    if not pdf_files:
        print("No PDF found in the 'data' folder. Please add a PDF and try again.")
    else:
        pdf_path = str(pdf_files[0])
        print(f"Loading PDF: {pdf_path}")

        pages = load_pdf(pdf_path)
        chunks = chunk_pages(pages, chunk_size=800, chunk_overlap=150)

        print(f"Total pages loaded: {len(pages)}")
        print(f"Total chunks created: {len(chunks)}")

        if chunks:
            lengths = [len(c["text"]) for c in chunks]
            print(
                f"Chunk lengths (chars) -> Min: {min(lengths)}, "
                f"Max: {max(lengths)}, Avg: {sum(lengths) // len(lengths)}\n"
            )

            # Preview the first two chunks so you can verify metadata and overlap
            for sample in chunks[:2]:
                print(f"--- {sample['chunk_id']} | Metadata: {sample['metadata']} ---")
                print(f"{sample['text']}\n")