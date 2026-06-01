"""
Curriculum Manager — plans, tracks, and reprioritises learning topics.

Usage:
    cm = CurriculumManager(goal="Learn Python DSA", domain="python", llm=llm_provider)
    cm.decompose_goal()
    topics = cm.get_next_topics(n=3)
    cm.update_weights({"arrays": 0.4, "linked_lists": 0.9})
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm.provider import LLMProvider


@dataclass
class TopicEntry:
    name: str
    priority: float = 1.0          # higher = needs more attention
    attempts: int = 0
    best_score: float = 0.0
    mastered: bool = False


class CurriculumManager:
    """
    Manages the learning curriculum:
    - Decomposes a high-level learning goal into sub-topics via LLM
    - Scores and prioritises topics based on student performance
    - Persists curriculum state to JSON
    """

    MASTERY_THRESHOLD = 0.80  # score >= this → topic mastered

    def __init__(
        self,
        goal: str,
        domain: str,
        llm: "LLMProvider",
        save_path: str = "data/state/curriculum.json",
    ):
        self.goal = goal
        self.domain = domain
        self.llm = llm
        self.save_path = save_path
        self.topics: Dict[str, TopicEntry] = {}

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Load persisted state if it exists
        if os.path.isfile(save_path):
            self._load()

    # ──────────────────────────────────────────────────────────────
    # Goal Decomposition
    # ──────────────────────────────────────────────────────────────

    def decompose_goal(self) -> List[str]:
        """
        Use the LLM to break the goal into 6–10 ordered sub-topics.
        Skips decomposition if topics are already loaded.

        Returns:
            List of sub-topic strings.
        """
        if self.topics:
            return list(self.topics.keys())

        system = (
            "You are a curriculum designer. Your task is to break a learning goal "
            "into a structured list of specific sub-topics. Output ONLY a numbered "
            "list, one topic per line, no extra text."
        )
        prompt = (
            f"Learning goal: {self.goal}\n"
            f"Domain: {self.domain}\n\n"
            "Break this into 8 specific, progressively ordered sub-topics. "
            "Each topic should be concise (3–6 words). "
            "Output as a numbered list only."
        )

        response = self.llm.chat(prompt, system=system)
        topics = self._parse_topic_list(response)

        # Fallback: if LLM returned nothing useful
        if not topics:
            topics = [f"{self.domain} fundamentals", f"{self.domain} advanced concepts"]

        for t in topics:
            self.topics[t] = TopicEntry(name=t)

        self.save()
        return list(self.topics.keys())

    @staticmethod
    def _parse_topic_list(text: str) -> List[str]:
        """Parse numbered or bulleted list from LLM output."""
        lines = text.strip().splitlines()
        topics = []
        for line in lines:
            # Remove numbering, bullets, asterisks
            cleaned = re.sub(r"^[\d\.\-\*\•\s]+", "", line).strip()
            # Remove bold markers
            cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
            if cleaned and len(cleaned) > 2:
                topics.append(cleaned)
        return topics

    # ──────────────────────────────────────────────────────────────
    # Topic Selection
    # ──────────────────────────────────────────────────────────────

    def get_next_topics(self, n: int = 3) -> List[str]:
        """
        Return top-n topics by priority, excluding mastered ones.

        Args:
            n: Number of topics to return.

        Returns:
            List of topic name strings.
        """
        active = [t for t in self.topics.values() if not t.mastered]
        if not active:
            # All mastered — revisit the lowest-scoring ones
            active = sorted(self.topics.values(), key=lambda t: t.best_score)

        sorted_topics = sorted(active, key=lambda t: t.priority, reverse=True)
        return [t.name for t in sorted_topics[:n]]

    # ──────────────────────────────────────────────────────────────
    # Weight Update
    # ──────────────────────────────────────────────────────────────

    def update_weights(self, scores: Dict[str, float]) -> None:
        """
        Adjust topic priorities based on quiz scores.
        - Low score (< 0.6)  → boost priority by 0.5
        - Good score (≥ 0.8) → reduce priority; mark mastered if repeated

        Args:
            scores: Dict mapping topic name → score (0.0–1.0).
        """
        for topic_name, score in scores.items():
            if topic_name not in self.topics:
                self.topics[topic_name] = TopicEntry(name=topic_name)

            entry = self.topics[topic_name]
            entry.attempts += 1
            entry.best_score = max(entry.best_score, score)

            if score < 0.60:
                entry.priority += 0.5   # weak → needs more focus
            elif score < 0.80:
                entry.priority += 0.1   # mediocre → slight boost
            else:
                entry.priority = max(0.1, entry.priority - 0.3)  # solid → deprioritise
                if score >= self.MASTERY_THRESHOLD and entry.attempts >= 1:
                    entry.mastered = True

        self.save()

    def mark_mastered(self, topic: str) -> None:
        if topic in self.topics:
            self.topics[topic].mastered = True
            self.save()

    # ──────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────

    def save(self) -> None:
        """Persist curriculum to JSON."""
        data = {
            "goal": self.goal,
            "domain": self.domain,
            "topics": {
                name: {
                    "priority": e.priority,
                    "attempts": e.attempts,
                    "best_score": e.best_score,
                    "mastered": e.mastered,
                }
                for name, e in self.topics.items()
            },
        }
        with open(self.save_path, "w") as f:
            json.dump(data, f, indent=2)

    def _load(self) -> None:
        """Load curriculum from JSON."""
        with open(self.save_path) as f:
            data = json.load(f)

        self.goal = data.get("goal", self.goal)
        self.domain = data.get("domain", self.domain)

        for name, td in data.get("topics", {}).items():
            self.topics[name] = TopicEntry(
                name=name,
                priority=td.get("priority", 1.0),
                attempts=td.get("attempts", 0),
                best_score=td.get("best_score", 0.0),
                mastered=td.get("mastered", False),
            )

    # ──────────────────────────────────────────────────────────────
    # Info / Display
    # ──────────────────────────────────────────────────────────────

    def get_topics(self) -> List[str]:
        """Return all topic names sorted by priority."""
        return sorted(self.topics, key=lambda t: self.topics[t].priority, reverse=True)

    def status_table(self) -> List[dict]:
        """Return a list of dicts for display/logging."""
        return [
            {
                "topic": e.name,
                "priority": round(e.priority, 2),
                "attempts": e.attempts,
                "best_score": round(e.best_score, 2),
                "mastered": e.mastered,
            }
            for e in sorted(self.topics.values(), key=lambda x: x.priority, reverse=True)
        ]

    def update(self, weak_topics: List[str]) -> None:
        """Backward-compat shim: boost priority for named weak topics."""
        scores = {t: 0.4 for t in weak_topics}
        self.update_weights(scores)

    def show(self) -> None:
        """Print topic scores (backward-compat)."""
        for e in self.topics.values():
            print(f"  {e.name}: priority={e.priority:.2f}, score={e.best_score:.2f}, mastered={e.mastered}")