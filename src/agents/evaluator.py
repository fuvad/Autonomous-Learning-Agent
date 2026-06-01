"""
Evaluator Agent — grades student answers and identifies weak topics.

NEW: After grading, the evaluator now extracts the core concept missed
from each failed question and saves it as an abstract memory snippet
into the Student Memory VectorStore. This enables the Student Agent
to learn from its mistakes in future cycles.

Usage:
    evaluator = Evaluator(llm=llm_provider)
    result = evaluator.grade(quiz, student_answers)
    result = evaluator.grade(quiz, student_answers, vector_store=vs, topic="queues")
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm.provider import LLMProvider
    from src.retrieval.vector_store import VectorStore


class Evaluator:
    """
    Compares student answers against correct answers and produces:
    - Per-question scores (0.0–1.0)
    - Overall topic score
    - List of weak topics (score < 0.6)
    - Feedback text

    When a VectorStore is provided, failed questions trigger concept
    extraction and memory persistence for future student improvement.
    """

    SYSTEM_PROMPT = (
        "You are a strict but fair academic grader. "
        "Grade student answers against the correct answers. "
        "Score each answer from 0.0 to 1.0 based on semantic correctness. "
        "1.0 = fully correct, 0.5 = partially correct, 0.0 = wrong or missing. "
        "Always respond with valid JSON only — no markdown, no extra text."
    )

    MEMORY_EXTRACTION_PROMPT = (
        "You are an educational analyst. Given a question the student got wrong, "
        "extract the single most important underlying concept the student needs to remember. "
        "Respond with ONE sentence that captures the key principle or fact, phrased as a learning. "
        "Example: 'Python sets use hash tables internally, giving O(1) average lookup time.' "
        "Do NOT restate the question. Do NOT say 'The student should...'. Just state the fact."
    )

    def __init__(self, llm: "LLMProvider"):
        self.llm = llm

    def grade(
        self,
        quiz: List[Dict],
        student_answers: List[str],
        vector_store: Optional["VectorStore"] = None,
        topic: str = "",
    ) -> Dict:
        """
        Grade a completed quiz.

        Args:
            quiz:            List of question dicts (with correct_answer).
            student_answers: List of student answer strings (same order).
            vector_store:    Optional VectorStore to save missed concepts.
            topic:           Current topic name for memory tagging.

        Returns:
            {
                "scores":       {str(question_id): float},
                "overall":      float (0.0–1.0),
                "weak_topics":  [str],   # questions with score < 0.6
                "feedback":     str,
                "graded_pairs": [{"q": str, "student": str, "correct": str, "score": float}],
                "memories_saved": int
            }
        """
        if not quiz or not student_answers:
            return self._empty_result()

        # Pair questions with student answers
        pairs = []
        for i, (q, a) in enumerate(zip(quiz, student_answers)):
            pairs.append({
                "id": q.get("id", i + 1),
                "question": q.get("question", ""),
                "correct_answer": q.get("correct_answer", ""),
                "student_answer": a,
                "type": q.get("type", "short_answer"),
            })

        graded = self._grade_batch(pairs)

        # ── Extract and save memories for failed questions ────────
        memories_saved = 0
        if vector_store and topic:
            for pair in graded.get("graded_pairs", []):
                score = pair.get("score", 1.0)
                if score < 1.0:
                    saved = self._extract_and_save_memory(
                        pair, vector_store, topic
                    )
                    if saved:
                        memories_saved += 1

        graded["memories_saved"] = memories_saved
        return graded

    def _grade_batch(self, pairs: List[Dict]) -> Dict:
        """Send all question-answer pairs to LLM for grading."""
        pairs_json = json.dumps(pairs, indent=2)

        prompt = f"""
Grade the following student answers. For each question, compare the student's answer
to the correct answer and assign a score from 0.0 to 1.0.

Questions and Answers:
{pairs_json[:4000]}

Return a JSON object:
{{
  "graded": [
    {{
      "id": <question_id>,
      "score": <0.0 to 1.0>,
      "feedback": "<one short phrase>"
    }}
  ]
}}

Grading rules:
- MCQ: 1.0 if exactly correct, 0.0 if wrong
- Short-answer: grade semantically (content correctness, not exact wording)
- 0.5 for partially correct answers
- RESPOND WITH JSON ONLY
"""
        raw = self.llm.chat(prompt, system=self.SYSTEM_PROMPT)
        return self._parse_and_build(raw, pairs)

    def _parse_and_build(self, raw: str, pairs: List[Dict]) -> Dict:
        """Parse grading JSON and build the final result dict."""
        clean = re.sub(r"^```(?:json)?\s*", "", raw.strip())
        clean = re.sub(r"\s*```$", "", clean)

        graded_list = []

        try:
            data = json.loads(clean)
            if isinstance(data, list):
                graded_list = data
            elif isinstance(data, dict):
                graded_list = data.get("graded", [])
        except json.JSONDecodeError:
            match = re.search(r"(\{.*\}|\[.*\])", clean, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(1))
                    if isinstance(data, list):
                        graded_list = data
                    elif isinstance(data, dict):
                        graded_list = data.get("graded", [])
                except Exception:
                    pass

        # Build scores dict
        scores: Dict[str, float] = {}
        graded_pairs = []
        score_map = {g["id"]: g for g in graded_list if "id" in g}

        for pair in pairs:
            qid = pair["id"]
            g = score_map.get(qid, {})
            score = float(g.get("score", 0.0))
            score = max(0.0, min(1.0, score))  # clamp

            scores[str(qid)] = score
            graded_pairs.append({
                "id": qid,
                "question": pair["question"],
                "student": pair["student_answer"],
                "correct": pair["correct_answer"],
                "score": score,
                "feedback": g.get("feedback", ""),
            })

        overall = sum(scores.values()) / len(scores) if scores else 0.0
        weak_topics = [str(qid) for qid, s in scores.items() if s < 0.6]

        return {
            "scores": scores,
            "overall": round(overall, 3),
            "weak_topics": weak_topics,
            "feedback": "Feedback generation disabled to save tokens.",
            "graded_pairs": graded_pairs,
        }

    # ──────────────────────────────────────────────────────────────
    # Memory Extraction
    # ──────────────────────────────────────────────────────────────

    def _extract_and_save_memory(
        self,
        graded_pair: Dict,
        vector_store: "VectorStore",
        topic: str,
    ) -> bool:
        """
        Extract the core missed concept from a failed question and
        save it as an abstract memory snippet into the VectorStore.

        Returns True if a memory was successfully saved.
        """
        prompt = (
            f"The student was asked: \"{graded_pair['question']}\"\n"
            f"The correct answer was: \"{graded_pair['correct']}\"\n"
            f"The student answered: \"{graded_pair['student']}\"\n\n"
            f"Extract the single most important concept or fact the student "
            f"needs to remember to get this right next time. "
            f"Respond with ONE sentence only."
        )

        try:
            memory = self.llm.chat(prompt, system=self.MEMORY_EXTRACTION_PROMPT)
            memory = memory.strip()

            if memory and len(memory) > 10:
                vector_store.add_memory(topic=topic, memory_snippet=memory)
                return True
        except Exception:
            pass

        return False

    @staticmethod
    def _empty_result() -> Dict:
        return {
            "scores": {},
            "overall": 0.0,
            "weak_topics": [],
            "feedback": "No quiz data to evaluate.",
            "graded_pairs": [],
            "memories_saved": 0,
        }
