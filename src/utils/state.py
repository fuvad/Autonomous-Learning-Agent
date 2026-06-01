"""
Agent State — persistent session state across cycles and runs.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List


@dataclass
class AgentState:
    """
    Tracks the complete state of a learning session.
    Persisted as JSON so sessions survive process restarts.
    """

    state_path: str = "data/state/agent_state.json"
    goal: str = ""
    domain: str = ""
    total_cycles: int = 0
    cycle_history: List[Dict[str, Any]] = field(default_factory=list)
    mastered_topics: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_updated: str = field(default_factory=lambda: datetime.now().isoformat())

    def __post_init__(self):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        if os.path.isfile(self.state_path):
            self._load()

    def record_cycle(self, result: Dict) -> None:
        """Append a cycle summary to history."""
        summary = {
            "cycle": result.get("cycle"),
            "timestamp": datetime.now().isoformat(),
            "topics": result.get("topics", []),
            "topic_scores": result.get("topic_scores", {}),
            "overall_score": result.get("overall_score", 0.0),
            "elapsed_seconds": result.get("elapsed_seconds", 0),
        }
        self.cycle_history.append(summary)
        self.total_cycles += 1

        # Track mastered topics
        for topic, score in result.get("topic_scores", {}).items():
            if score >= 0.80 and topic not in self.mastered_topics:
                self.mastered_topics.append(topic)

    def save(self) -> None:
        """Persist state to JSON file."""
        self.last_updated = datetime.now().isoformat()
        data = {
            "goal": self.goal,
            "domain": self.domain,
            "total_cycles": self.total_cycles,
            "cycle_history": self.cycle_history,
            "mastered_topics": self.mastered_topics,
            "created_at": self.created_at,
            "last_updated": self.last_updated,
        }
        with open(self.state_path, "w") as f:
            json.dump(data, f, indent=2)

    def _load(self) -> None:
        """Load state from JSON file."""
        with open(self.state_path) as f:
            data = json.load(f)
        self.goal = data.get("goal", self.goal)
        self.domain = data.get("domain", self.domain)
        self.total_cycles = data.get("total_cycles", 0)
        self.cycle_history = data.get("cycle_history", [])
        self.mastered_topics = data.get("mastered_topics", [])
        self.created_at = data.get("created_at", self.created_at)

    def get_score_progression(self) -> List[float]:
        """Return list of overall scores across cycles."""
        return [c["overall_score"] for c in self.cycle_history]

    def get_latest_cycle(self) -> Dict:
        """Return the most recent cycle summary."""
        return self.cycle_history[-1] if self.cycle_history else {}

    def summary(self) -> str:
        """Return a readable session summary string."""
        scores = self.get_score_progression()
        if not scores:
            return "No cycles completed yet."
        improving = "📈" if len(scores) > 1 and scores[-1] > scores[0] else "📊"
        return (
            f"{improving} {self.total_cycles} cycle(s) | "
            f"avg={sum(scores)/len(scores):.1%} | "
            f"best={max(scores):.1%} | "
            f"mastered={len(self.mastered_topics)} topic(s)"
        )
