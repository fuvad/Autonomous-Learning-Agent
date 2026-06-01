"""
Cycle Logger — structured JSON logging for each learning cycle.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict


class CycleLogger:
    """
    Writes a JSON log file for each completed learning cycle.
    Files are stored as: data/logs/cycle_{n}_{timestamp}.json
    """

    def __init__(self, log_dir: str = "data/logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

    def log_cycle(self, cycle_result: Dict) -> str:
        """
        Persist a cycle result dict to a JSON log file.

        Args:
            cycle_result: Dict from orchestrator._run_cycle().

        Returns:
            Path to the written log file.
        """
        cycle_num = cycle_result.get("cycle", 0)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cycle_{cycle_num:02d}_{timestamp}.json"
        path = os.path.join(self.log_dir, filename)

        # Build serialisable log entry (strip raw notes/quiz for brevity)
        log_entry = {
            "cycle": cycle_num,
            "timestamp": datetime.now().isoformat(),
            "topics": cycle_result.get("topics", []),
            "topic_scores": cycle_result.get("topic_scores", {}),
            "overall_score": cycle_result.get("overall_score", 0.0),
            "elapsed_seconds": cycle_result.get("elapsed_seconds", 0),
            "evaluations": {
                topic: {
                    "overall": ev.get("overall", 0),
                    "feedback": ev.get("feedback", ""),
                    "weak_topics": ev.get("weak_topics", []),
                }
                for topic, ev in cycle_result.get("evaluations", {}).items()
            },
        }

        with open(path, "w") as f:
            json.dump(log_entry, f, indent=2)

        return path

    def load_all(self) -> list:
        """Load all cycle logs from the log directory."""
        logs = []
        for fname in sorted(os.listdir(self.log_dir)):
            if fname.endswith(".json"):
                with open(os.path.join(self.log_dir, fname)) as f:
                    logs.append(json.load(f))
        return logs
