"""
Learning Orchestrator — chains all agents for a full learning cycle.

Usage:
    config = load_config("configs/settings.yaml")
    orch = LearningOrchestrator(config, llm_provider)
    orch.run(n_cycles=3)
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
import json
from typing import Dict, List, Callable, Optional, TYPE_CHECKING

from src.curriculum.manager import CurriculumManager
from src.search.web_search import WebSearcher
from src.ingestion.fetcher import ContentFetcher
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.vector_store import VectorStore
from src.retrieval.retriever import Retriever
from src.agents.teacher_agent import TeacherAgent
from src.agents.quiz_generator import QuizGenerator
from src.agents.student_agent import StudentAgent
from src.agents.evaluator import Evaluator
from src.utils.logger import CycleLogger
from src.utils.state import AgentState

if TYPE_CHECKING:
    from src.llm.provider import LLMProvider

# Force UTF-8 on Windows so any remaining unicode chars don't crash
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


class LearningOrchestrator:
    """
    Coordinates all components of the autonomous learning pipeline.

    For each cycle:
      1. Pick topics from CurriculumManager
      2. Ingest web content into ChromaDB
      3. Retrieve context and generate notes (Teacher)
      4. Generate quiz from notes
      5. Student attempts quiz
      6. Evaluate answers
      7. Update curriculum weights
      8. Log and persist state
    """

    def __init__(self, config: Dict, llm: "LLMProvider", status_callback: Optional[Callable[[Dict], None]] = None):
        self.config = config
        self.llm = llm
        self.status_callback = status_callback

        paths = config.get("paths", {})

        # ── Components ────────────────────────────────────────────
        self.curriculum = CurriculumManager(
            goal=config["goal"],
            domain=config["domain"],
            llm=llm,
            save_path=f"{paths.get('state', 'data/state')}/curriculum.json",
        )

        self.vector_store = VectorStore(
            persist_dir=paths.get("vector_db", "data/vector_db")
        )

        searcher = WebSearcher(timeout=config["search"]["timeout"])
        fetcher = ContentFetcher(
            chunk_size=config["ingestion"]["chunk_size"],
            chunk_overlap=config["ingestion"]["chunk_overlap"],
        )
        self.pipeline = IngestionPipeline(
            vector_store=self.vector_store,
            web_searcher=searcher,
            fetcher=fetcher,
            max_urls=config["search"]["max_urls"],
        )

        self.retriever = Retriever(
            vector_store=self.vector_store,
            top_k=config["retrieval"]["top_k"],
        )

        self.teacher = TeacherAgent(
            llm=llm,
            notes_dir=paths.get("notes", "data/notes"),
        )

        self.quiz_gen = QuizGenerator(
            llm=llm,
            quizzes_dir=paths.get("quizzes", "data/quizzes"),
        )

        self.student = StudentAgent(llm=llm)
        self.evaluator = Evaluator(llm=llm)

        self.logger = CycleLogger(log_dir=paths.get("logs", "data/logs"))
        self.state = AgentState(
            state_path=f"{paths.get('state', 'data/state')}/agent_state.json"
        )

    def _emit_status(self, event_type: str, data: Dict = None) -> None:
        if self.status_callback:
            payload = {"type": event_type}
            if data:
                payload.update(data)
            try:
                self.status_callback(payload)
            except Exception:
                pass

    # ──────────────────────────────────────────────────────────────
    # Rate-limit helper
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _is_rate_limit(exc: Exception) -> bool:
        """Return True if *exc* looks like a Groq / OpenAI 429 rate-limit error."""
        msg = str(exc)
        return (
            "429" in msg
            or "rate_limit" in msg.lower()
            or "rate limit" in msg.lower()
            or "too many requests" in msg.lower()
        )

    # ──────────────────────────────────────────────────────────────
    # Main Loop
    # ──────────────────────────────────────────────────────────────

    def run(self, n_cycles: int = 3) -> List[Dict]:
        """
        Run N learning cycles.

        Args:
            n_cycles: Number of cycles to run.

        Returns:
            List of cycle result dicts.
        """
        print(f"\n{'='*60}")
        print(f"  [*] Autonomous Learning Agent - Starting {n_cycles} cycle(s)")
        print(f"  Goal:   {self.config['goal']}")
        print(f"  Domain: {self.config['domain']}")
        print(f"  LLM:    {self.llm}")
        print(f"{'='*60}\n")
        self._emit_status("run_start", {"goal": self.config['goal'], "cycles": n_cycles})

        # Decompose goal into topics on first run
        if not self.curriculum.topics:
            print("[*] Decomposing learning goal into sub-topics via LLM...\n")
            try:
                topics = self.curriculum.decompose_goal()
            except RuntimeError as exc:
                if self._is_rate_limit(exc):
                    print("\n  [!] Rate limit hit during goal decomposition. Saving progress and stopping early...")
                    self.state.save()
                    return []
                raise
            print(f"  Found {len(topics)} sub-topics:\n")
            for i, t in enumerate(topics, 1):
                print(f"    {i:>2}. {t}")
            print()

        all_results: List[Dict] = []

        for cycle_num in range(1, n_cycles + 1):
            try:
                result = self._run_cycle(cycle_num)
            except RuntimeError as exc:
                if self._is_rate_limit(exc):
                    print(f"\n  [!] Rate limit hit during cycle {cycle_num}. "
                          f"Saving progress and stopping early...")
                    self.state.save()
                    break
                raise  # re-raise non-rate-limit errors

            all_results.append(result)
            self.state.record_cycle(result)
            self.state.save()

            # Brief pause between cycles
            if cycle_num < n_cycles:
                print(f"\n  >> Preparing next cycle...\n")
                time.sleep(1)

        if all_results:
            self._print_final_summary(all_results)
        else:
            print("\n  [!] No cycles completed — nothing to summarise.")
        
        self._emit_status("run_complete", {"completed_cycles": len(all_results)})
        return all_results

    # ──────────────────────────────────────────────────────────────
    # Single Cycle
    # ──────────────────────────────────────────────────────────────

    def _run_cycle(self, cycle_num: int) -> Dict:
        """Execute one complete learning cycle."""
        print(f"\n{'-'*60}")
        print(f"  CYCLE {cycle_num}")
        print(f"{'-'*60}")
        self._emit_status("cycle_start", {"cycle": cycle_num})

        start_time = time.time()
        topics = self.curriculum.get_next_topics(
            n=self.config.get("topics_per_cycle", 3)
        )
        n_questions = self.config.get("questions_per_topic", 7)

        print(f"\n  Topics this cycle: {', '.join(topics)}\n")

        cycle_notes: Dict[str, Dict] = {}
        cycle_quizzes: Dict[str, list] = {}
        cycle_answers: Dict[str, list] = {}
        cycle_eval: Dict[str, Dict] = {}
        topic_scores: Dict[str, float] = {}

        rate_limit_hit = False

        for topic in topics:
            print(f"\n  +-- Topic: {topic}")
            self._emit_status("topic_start", {"topic": topic, "cycle": cycle_num})

            try:
                # ── Step 1: Ingest ───────────────────────────────────
                print(f"  |  [1/5] Ingesting content...")
                self._emit_status("step", {"step": "Ingesting content...", "topic": topic})
                chunk_count = self.pipeline.run(topic, domain=self.config.get("domain", ""))
                print(f"  |       -> {chunk_count} chunks stored")

                # ── Step 2: Retrieve & Generate Notes ───────────────
                print(f"  |  [2/5] Generating notes...")
                self._emit_status("step", {"step": "Generating notes...", "topic": topic})
                context = self.retriever.get_context(topic)
                notes = self.teacher.generate_notes(topic, context, cycle=cycle_num)
                cycle_notes[topic] = notes
                print(f"  |       -> {len(notes.get('key_concepts', []))} concepts, "
                      f"{len(notes.get('examples', []))} examples")

                # ── Step 3: Generate Quiz (history-aware) ────────────
                print(f"  |  [3/6] Generating {n_questions} quiz questions...")
                self._emit_status("step", {"step": f"Generating {n_questions} quiz questions...", "topic": topic})
                quiz = self.quiz_gen.generate(
                    topic, notes,
                    n_questions=n_questions,
                    cycle=cycle_num,
                )
                cycle_quizzes[topic] = quiz
                print(f"  |       -> Generated {len(quiz)} questions")

                if not quiz:
                    print(f"  |  [!] No quiz generated for {topic}, skipping.")
                    topic_scores[topic] = 0.0
                    continue

                # ── Step 4: Student Attempts (cycle-aware) ───────────
                # Cycle 1 → beginner persona (no memory, realistic low score)
                # Cycle 2+ → memory-augmented (retrieved past mistakes injected)
                mode = "beginner (no memory)" if cycle_num == 1 else f"memory-augmented (cycle {cycle_num})"
                print(f"  |  [4/6] Student attempting quiz [{mode}]...")
                self._emit_status("step", {"step": f"Student attempting quiz [{mode}]...", "topic": topic})
                answers = self.student.attempt(
                    quiz,
                    vector_store=self.vector_store,
                    topic=topic,
                    cycle=cycle_num,
                )
                cycle_answers[topic] = answers
                print(f"  |       -> {len(answers)} answers submitted")

                # ── Step 5: Evaluate (+ extract memories) ────────────
                print(f"  |  [5/6] Evaluating answers...")
                self._emit_status("step", {"step": "Evaluating answers...", "topic": topic})
                eval_result = self.evaluator.grade(
                    quiz, answers,
                    vector_store=self.vector_store,
                    topic=topic,
                )
                cycle_eval[topic] = eval_result
                score = eval_result["overall"]
                topic_scores[topic] = score
                memories_saved = eval_result.get("memories_saved", 0)

                # Visual score bar (ASCII only)
                bar_len = 20
                filled = int(score * bar_len)
                bar = "#" * filled + "-" * (bar_len - filled)
                status = "PASS" if score >= 0.8 else "WARN" if score >= 0.6 else "FAIL"
                print(f"  |  [6/6] Saved {memories_saved} new memories")
                print(f"  +-- Score: [{bar}] {score:.1%} [{status}]")
                self._emit_status("topic_score", {"topic": topic, "score": score, "status": status})

            except RuntimeError as exc:
                if self._is_rate_limit(exc):
                    print(f"\n  |  [!] Rate limit hit on topic '{topic}'. "
                          f"Skipping remaining topics in this cycle and saving progress...")
                    rate_limit_hit = True
                    # Preserve partial cycle data, then propagate so run() can stop
                    break
                raise  # re-raise unexpected errors

        # ── Update Curriculum ────────────────────────────────────
        self.curriculum.update_weights(topic_scores)

        elapsed = time.time() - start_time
        cycle_result = {
            "cycle": cycle_num,
            "topics": topics,
            "topic_scores": topic_scores,
            "overall_score": sum(topic_scores.values()) / max(len(topic_scores), 1),
            "notes": cycle_notes,
            "quizzes": cycle_quizzes,
            "evaluations": cycle_eval,
            "elapsed_seconds": round(elapsed, 1),
        }

        # Print cycle summary
        avg = cycle_result["overall_score"]
        print(f"\n  [^] Cycle {cycle_num} avg score: {avg:.1%}  ({elapsed:.0f}s)")
        self._emit_status("cycle_end", {"cycle": cycle_num, "avg_score": avg, "duration": elapsed})

        # Log cycle
        self.logger.log_cycle(cycle_result)

        if rate_limit_hit:
            raise RuntimeError("429 Rate limit reached inside cycle loop.")

        return cycle_result

    # ──────────────────────────────────────────────────────────────
    # Final Summary
    # ──────────────────────────────────────────────────────────────

    def _print_final_summary(self, results: List[Dict]) -> None:
        print(f"\n{'='*60}")
        print("  LEARNING SESSION COMPLETE")
        print(f"{'='*60}")

        for r in results:
            cycle = r["cycle"]
            avg = r["overall_score"]
            bar_len = 20
            filled = int(avg * bar_len)
            bar = "#" * filled + "-" * (bar_len - filled)
            print(f"  Cycle {cycle}: [{bar}] {avg:.1%}")
            for topic, score in r["topic_scores"].items():
                if score >= 0.8:
                    status = "[MASTERED]"
                elif score < 0.6:
                    status = "[NEEDS WORK]"
                else:
                    status = "[IMPROVING]"
                print(f"    +-- {topic}: {score:.1%}  {status}")

        # Show curriculum status
        print(f"\n  Updated Curriculum Weights:")
        for row in self.curriculum.status_table():
            tag = "[mastered]" if row["mastered"] else ""
            print(f"    {row['topic'][:35]:<35} P={row['priority']:.2f}  best={row['best_score']:.1%}  {tag}")

        print(f"\n  Logs saved to:    data/logs/")
        print(f"  Notes saved to:   data/notes/")
        print(f"  Quizzes saved to: data/quizzes/")
        print(f"  State saved to:   data/state/")
        print(f"{'='*60}\n")
