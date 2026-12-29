import json
import re
import sys
from rag import StudyGenRAG

# Ensure Windows terminals display special PDF symbols safely
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EXAM_QUESTION_TYPES = [
    "2-Mark Short Answer",
    "5-Mark Long Answer",
    "Viva / Oral Prep",
]


def clean_citations(text: str) -> str:
    """Normalize full-width brackets and collapse duplicate adjacent page citations."""
    text = re.sub(r"【\s*Page\s*(\d+)\s*】", r"[Page \1]", text)
    text = re.sub(r"(\[Page\s*\d+\])(?:\s*\1)+", r"\1", text)
    return text


class StudyTools:
    """Generate summaries, flashcards, MCQ quizzes, exam Q&A, and starter prompts."""

    def __init__(self, rag: StudyGenRAG):
        self.rag = rag

    def get_document_stats(self, source_filter: str | None = None) -> dict:
        """Return page and file metadata for all PDFs or a single selected PDF."""
        all_chunks = self.rag.store.chunks
        if source_filter and source_filter != "All PDFs":
            chunks = [
                c for c in all_chunks if c["metadata"]["source"] == source_filter
            ]
        else:
            chunks = all_chunks

        if not chunks:
            return {
                "sources": [],
                "source_details": self.rag.store.list_sources(),
                "total_chunks": 0,
                "total_pages": 0,
                "min_page": 1,
                "max_page": 1,
            }

        sources = sorted({c["metadata"]["source"] for c in chunks})
        pages = sorted({int(c["metadata"]["page"]) for c in chunks})
        return {
            "sources": sources,
            "source_details": self.rag.store.list_sources(),
            "total_chunks": len(chunks),
            "total_pages": len(pages),
            "min_page": pages[0],
            "max_page": pages[-1],
        }

    def _select_context(
        self,
        topic: str = "",
        page_range: tuple[int, int] | None = None,
        source_filter: str | None = None,
        max_chars: int = 24000,
    ) -> str:
        """Select chunks by optional PDF filter, topic search, and/or page range."""
        cleaned_topic = topic.strip()

        if cleaned_topic:
            selected = self.rag.retrieve(
                cleaned_topic, top_k=10, source_filter=source_filter
            )
        else:
            if source_filter and source_filter != "All PDFs":
                selected = [
                    c for c in self.rag.store.chunks
                    if c["metadata"]["source"] == source_filter
                ]
            else:
                selected = list(self.rag.store.chunks)

        if page_range is not None:
            start_p, end_p = page_range
            selected = [
                c for c in selected
                if start_p <= int(c["metadata"]["page"]) <= end_p
            ]

        if not selected:
            raise ValueError(
                "No study material matched your selected PDF, page range, or topic. "
                "Try widening the filter."
            )

        blocks = []
        total_chars = 0
        for item in selected:
            source = item["metadata"]["source"]
            page = item["metadata"]["page"]
            block = f"[File: {source} | Page {page}]\n{item['text']}"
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
        source_filter: str | None = None,
    ) -> str:
        """Create a grounded Markdown summary in one of three student-friendly formats."""
        context = self._select_context(
            topic=topic, page_range=page_range, source_filter=source_filter
        )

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
        source_filter: str | None = None,
    ) -> list[dict]:
        """Generate structured Front/Back flashcards strictly grounded in the selected PDF(s)."""
        context = self._select_context(
            topic=topic, page_range=page_range, source_filter=source_filter
        )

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
                            "source": {"type": "string"},
                            "page": {"type": "integer"},
                            "tag": {"type": "string"},
                        },
                        "required": ["front", "back", "source", "page", "tag"],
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
            "- Set 'source' to the exact filename from the matching excerpt header.\n"
            "- Set 'page' to the exact integer page number from the matching excerpt header.\n"
            "- Set 'tag' to a short 1-3 word topic label.\n"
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
        return json.loads(content).get("cards", [])

    def generate_quiz(
        self,
        num_questions: int = 5,
        difficulty: str = "Medium",
        topic: str = "",
        page_range: tuple[int, int] | None = None,
        source_filter: str | None = None,
    ) -> list[dict]:
        """Generate multiple-choice practice questions with explanations and source citations."""
        context = self._select_context(
            topic=topic, page_range=page_range, source_filter=source_filter
        )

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
                            "source": {"type": "string"},
                            "page": {"type": "integer"},
                        },
                        "required": [
                            "question",
                            "options",
                            "correct_index",
                            "explanation",
                            "source",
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
            "- Set 'source' and 'page' to the exact filename and integer page number from the excerpt header.\n"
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

        valid_questions = []
        for q in data.get("questions", []):
            options = q.get("options", [])
            idx = q.get("correct_index", -1)
            if len(options) == 4 and 0 <= idx < 4:
                valid_questions.append(q)
        return valid_questions

    def generate_exam_qa(
        self,
        question_type: str = "5-Mark Long Answer",
        num_questions: int = 4,
        topic: str = "",
        page_range: tuple[int, int] | None = None,
        source_filter: str | None = None,
    ) -> list[dict]:
        """Generate 2-Mark, 5-Mark, or Viva exam questions with model answers and examiner checklists."""
        context = self._select_context(
            topic=topic, page_range=page_range, source_filter=source_filter
        )

        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "model_answer": {"type": "string"},
                            "key_terms": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "source": {"type": "string"},
                            "page": {"type": "integer"},
                        },
                        "required": [
                            "question",
                            "model_answer",
                            "key_terms",
                            "source",
                            "page",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        }

        type_instructions = {
            "2-Mark Short Answer": (
                "Write crisp exam short-answer questions (define, distinguish, or state why). "
                "Each model_answer should be 2-4 focused sentences directly earning full marks."
            ),
            "5-Mark Long Answer": (
                "Write structured descriptive exam questions (explain, compare, or walk through a workflow). "
                "Format each model_answer with a 1-sentence intro followed by 4-6 clear Markdown bullet points "
                "covering the core points from the Context."
            ),
            "Viva / Oral Prep": (
                "Write direct conceptual questions an examiner or interviewer would ask out loud. "
                "Each model_answer should be a confident, clear spoken explanation (3-5 sentences) "
                "easy to deliver in 30-45 seconds."
            ),
        }
        guide = type_instructions.get(
            question_type, type_instructions["5-Mark Long Answer"]
        )

        system_prompt = (
            "You are StudyGen, preparing students for written university exams and vivas "
            "strictly from the provided Context.\n"
            "Rules:\n"
            f"- Question format ({question_type}): {guide}\n"
            "- In 'key_terms', list 3-5 exact concepts, terms, or steps from the Context that "
            "an examiner looks for when awarding marks.\n"
            "- Set 'source' and 'page' to the exact filename and integer page number from the excerpt header.\n"
            "- Never add facts outside the Context."
        )

        focus_note = f"Focus on the topic: {topic.strip()}\n" if topic.strip() else ""
        user_prompt = (
            f"{focus_note}"
            f"Create exactly {num_questions} '{question_type}' questions from the Context below.\n\n"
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
                    "name": "exam_qa_prep",
                    "strict": True,
                    "schema": schema,
                },
            },
        )

        content = (response.choices[0].message.content or "{}").strip()
        items = json.loads(content).get("items", [])
        for item in items:
            item["model_answer"] = clean_citations(item.get("model_answer", ""))
        return items

    def generate_starter_prompts(
        self,
        num_prompts: int = 3,
        source_filter: str | None = None,
    ) -> list[str]:
        """Generate short, PDF-specific starter questions for the Ask & Learn tab."""
        if source_filter and source_filter != "All PDFs":
            chunks = [
                c for c in self.rag.store.chunks
                if c["metadata"]["source"] == source_filter
            ]
        else:
            chunks = list(self.rag.store.chunks)

        if not chunks:
            return []

        # Sample up to 6 evenly spaced chunks (start to finish) to keep generation fast
        sample_count = min(6, len(chunks))
        if sample_count == 1:
            sampled = [chunks[0]]
        else:
            indices = sorted(
                {
                    int(i * (len(chunks) - 1) / (sample_count - 1))
                    for i in range(sample_count)
                }
            )
            sampled = [chunks[i] for i in indices]

        blocks = [
            f"[File: {c['metadata']['source']} | Page {c['metadata']['page']}]\n{c['text'][:900]}"
            for c in sampled
        ]
        context = "\n\n---\n\n".join(blocks)

        system_prompt = (
            "You are StudyGen. Write clickable starter questions for a student based ONLY "
            "on the provided study guide excerpts.\n"
            "Rules:\n"
            f"- Output ONLY {num_prompts} distinct questions, one per line.\n"
            "- No numbering, no bullet symbols, no quotes, and no introductory text.\n"
            "- Keep each question short and button-friendly (6 to 12 words) ending with '?'.\n"
            "- Cover different topics from the excerpts rather than repeating one idea."
        )

        user_prompt = (
            f"Study guide excerpts:\n{context}\n\n"
            f"Write {num_prompts} short starter questions (one per line):"
        )

        response = self.rag.client.chat.completions.create(
            model=self.rag.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_completion_tokens=1500,
            reasoning_effort="low",
        )

        raw_text = (response.choices[0].message.content or "").strip()

        # Clean any stray bullets, numbering, or quotes from each line
        cleaned_lines = []
        for line in raw_text.splitlines():
            item = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-*•]\s*)", "", line).strip()
            item = item.strip("\"' ")
            if item:
                cleaned_lines.append(item)

        # Prefer lines that look like actual questions
        questions = [q for q in cleaned_lines if q.endswith("?")]
        final_prompts = questions if len(questions) >= num_prompts else cleaned_lines
        return final_prompts[:num_prompts]


if __name__ == "__main__":
    print("Testing StudyTools (Starter Prompts + Multi-PDF Library)...")
    rag = StudyGenRAG()
    tools = StudyTools(rag)

    print("Indexed PDFs:", rag.store.list_sources())
    print("\nStarter Prompts (All PDFs):")
    for idx, prompt in enumerate(tools.generate_starter_prompts(), start=1):
        print(f"  {idx}. {prompt}")