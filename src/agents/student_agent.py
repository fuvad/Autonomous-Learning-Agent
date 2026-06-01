"""
Student Agent — simulates a student attempting a quiz.

Cycle-aware learning simulation:
  - Cycle 1: Student is a beginner with deliberate knowledge gaps. It gives
    short, uncertain, often incomplete answers — scoring realistically low (<70%).
    No memory exists yet, so no retrieval happens.
  - Cycle 2+: Evaluator has extracted missed concepts from Cycle 1 into memory.
    Student retrieves top-K relevant memories before each question and reasons
    from them — scoring progressively higher each cycle.

This two-phase design makes the learning progression visible:
  Cycle 1  → ~50-65%  (beginner, no memory)
  Cycle 2  → ~70-82%  (memories from cycle 1 failures injected)
  Cycle 3+ → ~85-95%  (richer memory pool, compounded improvement)

Usage:
    student = StudentAgent(llm=llm_provider)
    answers = student.attempt(quiz, cycle=1)                            # beginner
    answers = student.attempt(quiz, cycle=2, vector_store=vs, topic=t)  # with memory
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm.provider import LLMProvider
    from src.retrieval.vector_store import VectorStore


class StudentAgent:
    """
    Simulates a student attempting quiz questions.
    The student has general knowledge (via LLM) but no access to the
    teacher's notes — testing genuine understanding.

    When a VectorStore is provided, the student can retrieve past
    memories (extracted missed concepts) to improve over cycles.
    """

    # ── Cycle 1: Beginner persona — introduces realistic knowledge gaps ──────
    SYSTEM_PROMPT_BEGINNER = (
        "You are a beginner student who has just started learning this topic. "
        "You have not studied it deeply yet and have significant knowledge gaps. "
        "\n\nIMPORTANT RULES you MUST follow:\n"
        "1. For questions about specific syntax, time complexity, or implementation details — "
        "   give your BEST GUESS but admit if you are not sure. "
        "   Do NOT confidently state advanced facts you haven't studied. \n"
        "2. For MCQ: choose the option that seems most plausible to a beginner. \n"
        "3. For short-answer: give a 1-2 sentence answer that reflects beginner-level "
        "   understanding. Omit details you are not confident about. \n"
        "4. Do NOT use prior expert knowledge to give perfect answers. "
        "   Respond as a beginner who is still learning.\n\n"
        "Always respond with a valid JSON array of strings containing your answers."
    )

    # ── Cycle 2+: Memory-augmented persona — student has studied and recalls ─
    SYSTEM_PROMPT_WITH_MEMORY = (
        "You are a student who has studied this topic and is retaking a quiz. "
        "You have recalled specific things you got wrong before and have studied them. "
        "\n\nIMPORTANT RULES:\n"
        "1. Use your past learnings (shown in the prompt) to reason through the answer. "
        "   Do NOT just repeat them verbatim — apply the concept to answer correctly. \n"
        "2. For MCQ: choose the option you now understand to be correct based on your learnings. \n"
        "3. For short-answer: give a 2-3 sentence answer that demonstrates you now "
        "   understand the concept better than before. Be specific and correct. \n"
        "4. If your past learnings don't cover the question, answer from general knowledge.\n\n"
        "Always respond with a valid JSON array of strings containing your answers."
    )

    # ── Fallback: No memory yet but not in cycle 1 (edge case) ──────────────
    SYSTEM_PROMPT_NO_MEMORY = (
        "You are a student attempting a quiz based on general knowledge. "
        "Answer each question as accurately as you can. "
        "Always respond with a valid JSON array of strings containing your answers."
    )

    def __init__(self, llm: "LLMProvider"):
        self.llm = llm

    def attempt(
        self,
        quiz: List[Dict],
        vector_store: Optional["VectorStore"] = None,
        topic: str = "",
        cycle: int = 1,
    ) -> List[str]:
        """
        Attempt all questions in a quiz in a single batched call.
        """
        if not quiz:
            return []

        # ── Cycle 1 vs Cycle 2+ memory retrieval ─────────────────
        memories: List[str] = []
        if cycle > 1 and vector_store and topic:
            try:
                # Query memory for the overall topic
                memories = vector_store.query_memory(
                    topic=topic,
                    query_text=topic,
                    k=5, 
                )
            except Exception:
                memories = []

        memory_block = ""
        system = self.SYSTEM_PROMPT_NO_MEMORY

        if cycle <= 1:
            system = self.SYSTEM_PROMPT_BEGINNER
        elif memories:
            memory_block = (
                "\n\nThings you studied and remembered from past mistakes:\n"
                + "\n".join(f"  [{i+1}] {m}" for i, m in enumerate(memories))
                + "\n\nUse these to reason through the answers carefully.\n"
            )
            system = self.SYSTEM_PROMPT_WITH_MEMORY

        # Build batched quiz text
        quiz_text = ""
        for i, q in enumerate(quiz):
            q_type = q.get("type", "short_answer")
            q_text = q.get("question", "")
            quiz_text += f"\nQuestion {i+1} ({q_type}): {q_text}\n"
            if q_type == "mcq":
                options = q.get("options", [])
                quiz_text += "Options:\n" + "\n".join(f"  {opt}" for opt in options) + "\n"

        prompt = (
            f"Here is a quiz on the topic: {topic}\n"
            f"{memory_block}\n"
            f"Quiz Questions:\n{quiz_text}\n\n"
            f"Please answer all {len(quiz)} questions.\n"
            "Return ONLY a valid JSON array of strings, where each string is your answer "
            "to the corresponding question in order. Example:\n"
            '[\n  "A) Option text",\n  "Short answer text..."\n]'
        )

        try:
            raw = self.llm.chat(prompt, system=system)
            return self._parse_json_array(raw, len(quiz))
        except Exception as exc:
            return [f"[Error answering: {exc}]" for _ in quiz]

    def _parse_json_array(self, raw: str, expected_len: int) -> List[str]:
        """Parse the JSON array of answers, falling back gracefully."""
        import json

        clean = re.sub(r"^```(?:json)?\s*", "", raw.strip())
        clean = re.sub(r"\s*```$", "", clean)

        try:
            answers = json.loads(clean)
            if isinstance(answers, list):
                # Pad or truncate to expected length
                answers = [str(a) for a in answers]
                while len(answers) < expected_len:
                    answers.append("[No answer generated]")
                return answers[:expected_len]
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", clean, re.DOTALL)
            if match:
                try:
                    answers = json.loads(match.group())
                    if isinstance(answers, list):
                        answers = [str(a) for a in answers]
                        while len(answers) < expected_len:
                            answers.append("[No answer generated]")
                        return answers[:expected_len]
                except Exception:
                    pass

        # Ultimate fallback if JSON completely fails
        return [f"[Failed to parse answer block]" for _ in range(expected_len)]
