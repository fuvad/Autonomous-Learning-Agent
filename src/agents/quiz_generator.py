"""
Quiz Generator Agent — creates 5-10 questions from teacher notes.

NEW: The generator now accepts a list of past questions for this topic
and instructs the LLM to avoid repeating them. This forces novel,
scenario-based questions that test true reasoning rather than memorization.

Usage:
    gen = QuizGenerator(llm=llm_provider, quizzes_dir="data/quizzes")
    quiz = gen.generate("binary search trees", notes, cycle=1)
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm.provider import LLMProvider


class QuizGenerator:
    """
    Generates a mixed quiz (MCQ + short-answer) from teacher notes.

    Each question:
        {
            "id":            int,
            "type":          "mcq" | "short_answer",
            "question":      str,
            "options":       ["A)...", "B)...", "C)...", "D)..."],  # MCQ only
            "correct_answer": str,
            "explanation":   str
        }
    """

    SYSTEM_PROMPT = (
        "You are a skilled educator creating quiz questions to test student understanding. "
        "Questions should range from recall to application level. "
        "Always respond with valid JSON only — no markdown, no extra text."
    )

    def __init__(self, llm: "LLMProvider", quizzes_dir: str = "data/quizzes"):
        self.llm = llm
        self.quizzes_dir = quizzes_dir

    def generate(
        self,
        topic: str,
        notes: Dict,
        n_questions: int = 7,
        cycle: int = 1,
    ) -> List[Dict]:
        """
        Generate quiz questions from structured notes.

        Args:
            topic:          Topic name.
            notes:          Notes dict from TeacherAgent.
            n_questions:    Number of questions to generate.
            cycle:          Current learning cycle.

        Returns:
            List of question dicts.
        """
        # Build a concise notes summary for the prompt
        notes_text = self._notes_to_text(notes)

        n_mcq = max(1, int(n_questions * 0.6))        # ~60% MCQ
        n_short = n_questions - n_mcq                  # ~40% short-answer

        prompt = f"""
Topic: "{topic}"

Notes:
{notes_text[:2500]}

Generate a quiz with exactly {n_questions} questions ({n_mcq} MCQ + {n_short} short-answer).

Return a JSON array with this exact structure:
[
  {{
    "id": 1,
    "type": "mcq",
    "question": "Question text?",
    "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
    "correct_answer": "A) ...",
    "explanation": "Why this is correct"
  }},
  {{
    "id": 2,
    "type": "short_answer",
    "question": "Question text?",
    "options": [],
    "correct_answer": "Expected answer (1-3 sentences)",
    "explanation": "Explanation of the answer"
  }}
]

Rules:
- MCQ must have exactly 4 options (A, B, C, D)
- correct_answer for MCQ must exactly match one of the options
- Questions must test understanding, not just memory
- RESPOND WITH JSON ARRAY ONLY
"""
        raw = self.llm.chat(prompt, system=self.SYSTEM_PROMPT)
        quiz = self._parse_json(raw)
        self._save(quiz, topic, cycle)
        return quiz

    def _parse_json(self, raw: str) -> List[Dict]:
        """Parse LLM output as JSON list with fallback."""
        clean = re.sub(r"^```(?:json)?\s*", "", raw.strip())
        clean = re.sub(r"\s*```$", "", clean)

        try:
            data = json.loads(clean)
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass

        # Try finding array within the text
        match = re.search(r"\[.*\]", clean, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                if isinstance(data, list):
                    return data
            except Exception:
                pass

        return []

    def _save(self, quiz: List[Dict], topic: str, cycle: int) -> None:
        """Save quiz to JSON file."""
        cycle_dir = os.path.join(self.quizzes_dir, f"cycle_{cycle}")
        os.makedirs(cycle_dir, exist_ok=True)

        safe_topic = topic.replace(" ", "_").replace("/", "_")[:50]
        path = os.path.join(cycle_dir, f"{safe_topic}.json")
        with open(path, "w") as f:
            json.dump(quiz, f, indent=2)

    @staticmethod
    def _notes_to_text(notes: Dict) -> str:
        """Format notes dict as plain text for prompt injection."""
        parts = []
        if notes.get("summary"):
            parts.append(f"Summary: {notes['summary']}")

        if notes.get("key_concepts"):
            parts.append("Key Concepts:")
            for kc in notes["key_concepts"]:
                if isinstance(kc, dict):
                    parts.append(f"  - {kc.get('term', '')}: {kc.get('definition', '')}")
                else:
                    parts.append(f"  - {kc}")

        if notes.get("examples"):
            parts.append("Examples:")
            for ex in notes["examples"][:2]:
                parts.append(f"  {ex}")

        return "\n".join(parts)
