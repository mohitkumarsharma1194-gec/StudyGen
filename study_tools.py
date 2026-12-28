import json
import re
import sys
from rag import StudyGenRAG

# Ensure Windows CMD displays special PDF symbols safely
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def clean_citations(text: str) -> str:
    """Normalize full-width brackets and collapse duplicate adjacent page citations."""
    text = re.sub(r"【\s*Page\s*(\d+)\s*】", r"[Page \1]", text)
    text = re.sub(r"(\[Page\s*\d+\])(?:\s*\1)+", r"\1", text)
    return text


class StudyTools:
    """Generate summaries, flashcards, and MCQ quizzes strictly from the indexed study guide."""

    def __init__(self, rag: StudyGenRAG):
        # Reuse the already-loaded vector store, ONNX embedder, and Groq client
        self.rag = rag

    def get_document_stats(self) -> dict:
        """Return basic info about the currently indexed PDF for the UI header and filters."""
        chunks = self.rag.store.chunks
        if not chunks:
            return {
                "sources": [],
                "total_chunks": 0,
                "total_pages": 0,
                "min_page": 1,
                "max_page": 1,
            }

        sources = sorted({c["metadata"]["source"] for c in chunks})
        pages = sorted({int(c["metadata"]["page"]) for c in chunks})
        return {
            "sources": sources,
            "total_chunks": len(chunks),
            "total_pages": len(pages),
            "min_page": pages[0],
            "max_page": pages[-1],
        }

    def _select_context(
        self,
        topic: str = "",
        page_range: tuple[int, int] | None = None,
        max_chars: int = 24000,
    ) -> str:
        """Select chunks by optional topic search and/or page range, capped at max_chars."""
        cleaned_topic = topic.strip()

        if cleaned_topic:
            # Semantic search when the student specifies a focus topic
            selected = self.rag.retrieve(cleaned_topic, top_k=10)
            if page_range is not None:
                start_p, end_p = page_range
                selected = [
                    c for c in selected
                    if start_p <= int(c["metadata"]["page"]) <= end_p
                ]
        else:
            # Full-document or page-range reading in original order
            selected = list(self.rag.store.chunks)
            if page_range is not None:
                start_p, end_p = page_range
                selected = [
                    c for c in selected
                    if start_p <= int(c["metadata"]["page"]) <= end_p
                ]

        if not selected:
            raise ValueError(
                "No chunks matched your selected page range or topic. "
                "Try widening the page range or clearing the topic filter."
            )

        blocks = []
        total_chars = 0
        for item in selected:
            page = item["metadata"]["page"]
            chunk_id = item["chunk_id"]
            block = f"[Page {page} | Chunk {chunk_id}]\n{item['text']}"
            if total_chars + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            total_chars += len(block)

        return "\n\n---\n\n".join(blocks)

    def generate_summary(
        self,
        mode: str = "Structured Study Notes",
        topic: str = "",
        page_range: tuple[int, int] | None = None,
    ) -> str:
        """Create a grounded Markdown summary in one of three student-friendly formats."""
        context = self._select_context(topic=topic, page_range=page_range)

        mode_instructions = {
            "Quick Overview": (
                "Write a crisp 1-paragraph overview followed by 5-7 high-impact bullet takeaways."
            ),
            "Structured Study Notes": (
                "Organize clear revision notes with Markdown section headings, concise bullet points, "
                "and bold key concepts so a student can revise quickly before an exam."
            ),
            "Key Terms & Glossary": (
                "Extract the most important concepts, tools, acronyms, and definitions from the text "
                "as a clean Markdown glossary (bold term + plain-language explanation)."
            ),
        }
        style_guide = mode_instructions.get(
            mode, mode_instructions["Structured Study Notes"]
        )

        system_prompt = (
            "You are StudyGen, an AI study assistant. Build study material using ONLY the "
            "provided study guide excerpts.\n\n"
            "Rules:\n"
            "1. Do not add facts that are not in the Context.\n"
            "2. Cite page numbers inline using standard ASCII brackets like [Page 2].\n"
            f"3. Format instruction: {style_guide}"
        )

        focus_note = f"Focus specifically on: {topic.strip()}\n" if topic.strip() else ""
        user_prompt = (
            f"{focus_note}"
            f"Context:\n{context}\n\n"
            f"Generate the '{mode}' output using only the Context above:"
        )

        response = self.rag.client.chat.completions.create(
            model=self.rag.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_completion_tokens=1800,
            reasoning_effort="low",
        )

        raw_text = (response.choices[0].message.content or "").strip()
        return clean_citations(raw_text)

    def generate_flashcards(
        self,
        num_cards: int = 8,
        topic: str = "",
        page_range: tuple[int, int] | None = None,
    ) -> list[dict]:
        """Generate structured Front/Back flashcards strictly grounded in the PDF."""
        context = self._select_context(topic=topic, page_range=page_range)

        schema = {
            "type": "object",
            "properties": {
                "cards": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "front": {"type": "string"},
                            "back": {"type": "string"},
                            "page": {"type": "integer"},
                            "tag": {"type": "string"},
                        },
                        "required": ["front", "back", "page", "tag"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["cards"],
            "additionalProperties": False,
        }

        system_prompt = (
            "You are StudyGen, creating active-recall flashcards strictly from the provided Context.\n"
            "Rules:\n"
            "- Every front should be a clear question, concept, or term.\n"
            "- Every back should be a concise, accurate answer (1-3 sentences) found in the Context.\n"
            "- Set 'page' to the exact integer page number from the matching excerpt header.\n"
            "- Set 'tag' to a short 1-3 word topic label (e.g., 'Prompting', 'Git Basics').\n"
            "- Do not invent outside facts."
        )

        focus_note = f"Focus on the topic: {topic.strip()}\n" if topic.strip() else ""
        user_prompt = (
            f"{focus_note}"
            f"Create exactly {num_cards} distinct flashcards covering the most useful concepts "
            f"from the Context below.\n\nContext:\n{context}"
        )

        response = self.rag.client.chat.completions.create(
            model=self.rag.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_completion_tokens=2400,
            reasoning_effort="low",
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "study_flashcards",
                    "strict": True,
                    "schema": schema,
                },
            },
        )

        content = (response.choices[0].message.content or "{}").strip()
        data = json.loads(content)
        return data.get("cards", [])

    def generate_quiz(
        self,
        num_questions: int = 5,
        difficulty: str = "Medium",
        topic: str = "",
        page_range: tuple[int, int] | None = None,
    ) -> list[dict]:
        """Generate multiple-choice practice questions with explanations and page citations."""
        context = self._select_context(topic=topic, page_range=page_range)

        schema = {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "options": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "correct_index": {"type": "integer"},
                            "explanation": {"type": "string"},
                            "page": {"type": "integer"},
                        },
                        "required": [
                            "question",
                            "options",
                            "correct_index",
                            "explanation",
                            "page",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["questions"],
            "additionalProperties": False,
        }

        difficulty_notes = {
            "Easy": "Test direct definitions and core facts stated clearly in the guide.",
            "Medium": "Test understanding, comparisons, and why specific techniques or settings are used.",
            "Exam": "Test applied scenarios, distinctions between similar concepts, and subtle details.",
        }
        diff_guide = difficulty_notes.get(difficulty, difficulty_notes["Medium"])

        system_prompt = (
            "You are StudyGen, creating a multiple-choice practice quiz strictly from the provided Context.\n"
            "Rules:\n"
            "- Every question MUST have exactly 4 distinct options (do NOT prefix options with 'A.', 'B.', etc.).\n"
            "- Set 'correct_index' to 0, 1, 2, or 3 matching the right option in the 'options' list.\n"
            "- Write a clear 1-2 sentence 'explanation' grounded in the Context.\n"
            "- Set 'page' to the exact integer page number from the matching excerpt header.\n"
            f"- Difficulty ({difficulty}): {diff_guide}"
        )

        focus_note = f"Focus on the topic: {topic.strip()}\n" if topic.strip() else ""
        user_prompt = (
            f"{focus_note}"
            f"Create exactly {num_questions} multiple-choice questions from the Context below.\n\n"
            f"Context:\n{context}"
        )

        response = self.rag.client.chat.completions.create(
            model=self.rag.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_completion_tokens=2800,
            reasoning_effort="low",
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "study_quiz",
                    "strict": True,
                    "schema": schema,
                },
            },
        )

        content = (response.choices[0].message.content or "{}").strip()
        data = json.loads(content)

        # Basic safety check so malformed items never crash the Streamlit UI
        valid_questions = []
        for q in data.get("questions", []):
            options = q.get("options", [])
            idx = q.get("correct_index", -1)
            if len(options) == 4 and 0 <= idx < 4:
                valid_questions.append(q)

        return valid_questions


if __name__ == "__main__":
    print("Loading StudyGenRAG and StudyTools...")
    rag = StudyGenRAG()
    tools = StudyTools(rag)

    stats = tools.get_document_stats()
    print(f"Document Stats: {stats}\n")

    print("=" * 60)
    print("1. TESTING QUICK OVERVIEW SUMMARY (Pages 1-3)")
    summary = tools.generate_summary(mode="Quick Overview", page_range=(1, 3))
    print(summary[:500], "...\n")

    print("=" * 60)
    print("2. TESTING FLASHCARDS (3 cards)")
    cards = tools.generate_flashcards(num_cards=3)
    for i, card in enumerate(cards, start=1):
        print(f"Card {i} [{card['tag']} | Page {card['page']}]:")
        print(f"  Front: {card['front']}")
        print(f"  Back : {card['back']}\n")

    print("=" * 60)
    print("3. TESTING PRACTICE QUIZ (2 Medium questions)")
    quiz = tools.generate_quiz(num_questions=2, difficulty="Medium")
    for i, q in enumerate(quiz, start=1):
        print(f"Q{i} (Page {q['page']}): {q['question']}")
        for opt_idx, opt in enumerate(q["options"]):
            marker = "*" if opt_idx == q["correct_index"] else " "
            print(f"  [{marker}] {opt}")
        print(f"  Explanation: {q['explanation']}\n")