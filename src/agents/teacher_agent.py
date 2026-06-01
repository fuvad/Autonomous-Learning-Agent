"""
Teacher Agent — generates structured educational notes from retrieved content.

Usage:
    teacher = TeacherAgent(llm=llm_provider, notes_dir="data/notes")
    notes = teacher.generate_notes("binary search trees", context, cycle=1)
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm.provider import LLMProvider


class TeacherAgent:
    """
    Uses the LLM to produce structured educational notes from raw context.

    Output format:
        {
            "topic": str,
            "summary": str,
            "key_concepts": [{"term": str, "definition": str}],
            "examples": [str],
            "common_mistakes": [str]
        }
    """

    SYSTEM_PROMPT = (
        "You are an expert technical educator. Your task is to create clear, "
        "accurate, and well-structured educational notes from the provided source material. "
        "Focus on correctness, clarity, and practical examples. "
        "Always respond with valid JSON only — no markdown fences, no extra text."
    )

    def __init__(self, llm: "LLMProvider", notes_dir: str = "data/notes"):
        self.llm = llm
        self.notes_dir = notes_dir

    def generate_notes(self, topic: str, context: str, cycle: int = 1) -> Dict:
        """
        Generate structured notes from retrieved context.

        Args:
            topic:   Topic being taught.
            context: Retrieved text chunks joined as context.
            cycle:   Current learning cycle number.

        Returns:
            Notes dict with summary, key_concepts, examples, common_mistakes.
        """
        prompt = f"""
You are creating concise educational notes for the topic: "{topic}"

Use the following source material as reference:
---
{context[:2000]}
---

Produce a JSON object with exactly these keys:
{{
  "topic": "{topic}",
  "summary": "A 1-2 sentence overview of the topic",
  "key_concepts": [
    {{"term": "concept name", "definition": "clear explanation in 1 sentence"}}
  ],
  "examples": [
    "A concise code example or scenario"
  ],
  "common_mistakes": [
    "A single common error or misconception"
  ]
}}

Requirements:
- Include 2-3 key_concepts maximum
- Include 1 example (with short code snippet if applicable)
- Include 1 common_mistake
- RESPOND WITH JSON ONLY — no markdown, no explanation
"""
        raw = self.llm.chat(prompt, system=self.SYSTEM_PROMPT)
        notes = self._parse_json(raw, topic)
        self._save(notes, topic, cycle)
        return notes

    def _parse_json(self, raw: str, topic: str) -> Dict:
        """Parse LLM output as JSON with fallback."""
        # Strip ```json ... ``` fences if present
        clean = re.sub(r"^```(?:json)?\s*", "", raw.strip())
        clean = re.sub(r"\s*```$", "", clean)

        try:
            return json.loads(clean)
        except json.JSONDecodeError:
            # Try finding JSON object within the text
            match = re.search(r"\{.*\}", clean, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except Exception:
                    pass

        # Fallback structure
        return {
            "topic": topic,
            "summary": raw[:500],
            "key_concepts": [],
            "examples": [],
            "common_mistakes": [],
        }

    def _save(self, notes: Dict, topic: str, cycle: int) -> None:
        """Save notes as both JSON and Markdown."""
        cycle_dir = os.path.join(self.notes_dir, f"cycle_{cycle}")
        os.makedirs(cycle_dir, exist_ok=True)

        safe_topic = topic.replace(" ", "_").replace("/", "_")[:50]

        # Save JSON
        json_path = os.path.join(cycle_dir, f"{safe_topic}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(notes, f, indent=2)

        # Save Markdown
        md_path = os.path.join(cycle_dir, f"{safe_topic}.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(self._to_markdown(notes))

    @staticmethod
    def _to_markdown(notes: Dict) -> str:
        """Convert notes dict to readable Markdown."""
        lines = [f"# {notes.get('topic', 'Topic')}\n"]

        if notes.get("summary"):
            lines += ["## Summary\n", notes["summary"], ""]

        if notes.get("key_concepts"):
            lines.append("## Key Concepts\n")
            for kc in notes["key_concepts"]:
                if isinstance(kc, dict):
                    lines.append(f"**{kc.get('term', '')}**: {kc.get('definition', '')}\n")
                else:
                    lines.append(f"- {kc}\n")

        if notes.get("examples"):
            lines.append("\n## Examples\n")
            for ex in notes["examples"]:
                lines.append(f"```\n{ex}\n```\n")

        if notes.get("common_mistakes"):
            lines.append("\n## Common Mistakes\n")
            for cm in notes["common_mistakes"]:
                lines.append(f"- ⚠️  {cm}\n")

        return "\n".join(lines)
