"""
Autonomous Self-Learning AI Agent — CLI Entry Point

Usage:
    python main.py                                       # uses configs/settings.yaml defaults
    python main.py --goal "Learn SQL" --domain sql       # custom goal
    python main.py --cycles 2 --llm groq                 # 2 cycles, Groq backend
    python main.py --llm ollama --model llama3.2:3b      # run fully offline
    python main.py --reset                               # clear saved state and start fresh
"""

from __future__ import annotations

import argparse
import io
import os
import sys

import yaml
from dotenv import load_dotenv

load_dotenv()

# Force UTF-8 output on Windows so emoji / unicode prints don't crash
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ──────────────────────────────────────────────────────────────────────────────
# Config Loading
# ──────────────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/settings.yaml") -> dict:
    """Load YAML settings file."""
    if not os.path.isfile(path):
        print(f"[ERROR] Config file not found: {path}")
        sys.exit(1)
    with open(path) as f:
        return yaml.safe_load(f)


def merge_args(config: dict, args: argparse.Namespace) -> dict:
    """Override config values with CLI arguments where provided."""
    if args.goal:
        config["goal"] = args.goal
    if args.domain:
        config["domain"] = args.domain
    if args.cycles:
        config["cycles"] = args.cycles
    if args.llm:
        config.setdefault("llm", {})["backend"] = args.llm
    if args.model:
        backend = config.get("llm", {}).get("backend", "groq")
        key = "ollama_model" if backend == "ollama" else "groq_model"
        config["llm"][key] = args.model
    return config


# ──────────────────────────────────────────────────────────────────────────────
# Argument Parser
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="learning-agent",
        description="[*] Autonomous Self-Learning AI Agent - learns any topic autonomously.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --goal "Learn Python DSA" --cycles 3 --llm groq
  python main.py --llm ollama --model llama3.2:3b
  python main.py --reset
        """,
    )

    parser.add_argument(
        "--goal", "-g",
        type=str,
        help="Learning goal (e.g. 'Learn Python Data Structures')",
    )
    parser.add_argument(
        "--domain", "-d",
        type=str,
        help="Domain hint (e.g. python, sql, linux)",
    )
    parser.add_argument(
        "--cycles", "-c",
        type=int,
        help="Number of learning cycles to run (default: from settings.yaml)",
    )
    parser.add_argument(
        "--llm", "-l",
        choices=["ollama", "groq"],
        help="LLM backend: 'ollama' (offline) or 'groq' (online)",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        help="Model name (e.g. llama3.2:3b for ollama, llama-3.3-70b-versatile for groq)",
    )
    parser.add_argument(
        "--topics-per-cycle",
        type=int,
        dest="topics_per_cycle",
        help="Topics per cycle (default: 3)",
    )
    parser.add_argument(
        "--questions",
        type=int,
        help="Quiz questions per topic (default: 7)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear saved state and start a fresh session",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/settings.yaml",
        help="Path to settings YAML (default: configs/settings.yaml)",
    )

    return parser


# ──────────────────────────────────────────────────────────────────────────────
# State Reset
# ──────────────────────────────────────────────────────────────────────────────

def reset_state() -> None:
    """Remove saved state files to start a clean session."""
    import shutil

    state_files = [
        "data/state/curriculum.json",
        "data/state/agent_state.json",
    ]
    dirs_to_clear = ["data/logs", "data/notes", "data/quizzes", "data/vector_db"]

    for f in state_files:
        if os.path.isfile(f):
            try:
                os.remove(f)
                print(f"  Removed: {f}")
            except Exception as e:
                print(f"  [!] Failed to remove {f}: {e}")

    for d in dirs_to_clear:
        if os.path.isdir(d):
            try:
                shutil.rmtree(d)
                print(f"  Cleared: {d}/")
            except Exception as e:
                print(f"  [!] Failed to clear {d}/: {e}")
                print("      Please make sure no other process (like a background run or Streamlit app) is using these files.")

    print("\n[OK] State reset complete. Starting fresh.\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Handle reset
    if args.reset:
        confirm = input("[!] Reset all saved state? (yes/no): ").strip().lower()
        if confirm == "yes":
            reset_state()
        else:
            print("Reset cancelled.")
            return

    # Load and merge config
    config = load_config(args.config)
    config = merge_args(config, args)

    # Apply extra CLI overrides
    if args.topics_per_cycle:
        config["topics_per_cycle"] = args.topics_per_cycle
    if args.questions:
        config["questions_per_topic"] = args.questions

    # Ensure data directories exist
    for path in config.get("paths", {}).values():
        os.makedirs(path, exist_ok=True)

    # ── Build LLM Provider ────────────────────────────────────────
    from src.llm.provider import LLMProvider

    llm_cfg = config.get("llm", {})
    backend = llm_cfg.get("backend", "groq")

    if backend == "ollama":
        model = llm_cfg.get("ollama_model", "llama3.2:3b")
    else:
        model = llm_cfg.get("groq_model", "llama-3.3-70b-versatile")

    print(f"\n[*] Initialising LLM: backend={backend}, model={model}")

    try:
        llm = LLMProvider(
            backend=backend,
            model=model,
            temperature=llm_cfg.get("temperature", 0.7),
            max_tokens=llm_cfg.get("max_tokens", 2048),
            fallback_to_groq=llm_cfg.get("fallback_to_groq", True),
            ollama_base_url=llm_cfg.get("ollama_base_url", "http://localhost:11434"),
        )
        print(f"[OK] LLM ready: {llm}\n")
    except Exception as exc:
        print(f"\n[ERROR] Could not initialise LLM: {exc}")
        print("  → For Groq: ensure GROQ_API_KEY is set in .env")
        print("  → For Ollama: ensure Ollama is running (ollama serve)")
        sys.exit(1)

    # ── Run Orchestrator ──────────────────────────────────────────
    from src.agents.orchestrator import LearningOrchestrator

    orchestrator = LearningOrchestrator(config=config, llm=llm)

    try:
        orchestrator.run(n_cycles=config.get("cycles", 2))
    except KeyboardInterrupt:
        print("\n\n[!] Interrupted by user. Saving state...")
        orchestrator.state.save()
        print("[OK] State saved. Run again to continue.")
        sys.exit(0)


if __name__ == "__main__":
    main()