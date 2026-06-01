# Autonomous Self-Learning AI Agent

An autonomous agent that teaches itself any technical topic through iterative learning cycles: **Plan → Learn → Test → Evaluate → Improve**.

## Features

| Feature | Description |
|---|---|
| 🧠 LLM-powered | Ollama (offline) + Groq/Llama (online) |
| 🔍 Web Search | DuckDuckGo — no API key needed |
| 📚 Vector DB | ChromaDB + local sentence-transformers embeddings |
| 🎓 Teacher Agent | Generates structured notes: summary, concepts, examples |
| ❓ Quiz Generator | Creates 5–10 mixed MCQ + short-answer questions |
| 🧑‍🎓 Student Agent | Attempts quiz (simulates realistic learning gaps) |
| 📊 Evaluator | LLM-based semantic grading + weak topic detection |
| 🔄 Self-Improvement | Curriculum weights adjusted each cycle |
| 💾 Persistence | Full JSON state, logs, notes, and quizzes saved to disk |

---

## Project Structure

```
autonomous-learning-agent/
├── main.py                    # CLI entry point
├── app.py                     # Streamlit UI (Part 2)
├── requirements.txt
├── .env                       # Your API keys (not committed)
├── .env.example               # Template
├── configs/
│   └── settings.yaml          # All configuration
├── src/
│   ├── llm/
│   │   └── provider.py        # Ollama + Groq unified wrapper
│   ├── curriculum/
│   │   └── manager.py         # Goal decomposition + topic weighting
│   ├── search/
│   │   └── web_search.py      # DuckDuckGo search
│   ├── ingestion/
│   │   ├── fetcher.py         # HTML fetch + text chunking
│   │   └── pipeline.py        # Search → fetch → embed → store
│   ├── retrieval/
│   │   ├── vector_store.py    # ChromaDB wrapper
│   │   └── retriever.py       # Context retrieval
│   └── agents/
│       ├── teacher_agent.py   # Notes generation
│       ├── quiz_generator.py  # Quiz creation
│       ├── student_agent.py   # Quiz answering
│       ├── evaluator.py       # Answer grading
│       └── orchestrator.py    # Full cycle coordinator
├── data/
│   ├── logs/                  # Per-cycle JSON logs
│   ├── state/                 # Curriculum + session state
│   ├── notes/                 # Markdown + JSON notes
│   ├── quizzes/               # Quiz JSON files
│   └── vector_db/             # ChromaDB persistent storage
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure your LLM backend

**Option A — Groq (online, recommended):**
```bash
# Get free key: https://console.groq.com/keys
# Create .env file:
echo "GROQ_API_KEY=gsk_your_key_here" > .env
```

**Option B — Ollama (offline):**
```bash
# Install Ollama: https://ollama.ai
ollama pull llama3.2:3b
ollama serve   # start the server
```

### 3. Configure your learning goal

Edit `configs/settings.yaml`:
```yaml
goal: "Learn Python Data Structures and Algorithms"
domain: python
cycles: 3
llm:
  backend: groq   # or: ollama
```

---

## Usage

### Basic run (uses settings.yaml defaults)
```bash
python main.py
```

### Custom goal + Groq backend
```bash
python main.py --goal "Learn SQL for Data Analysis" --domain sql --cycles 3 --llm groq
```

### Fully offline with Ollama
```bash
python main.py --llm ollama --model llama3.2:3b --cycles 2
```

### Reset saved state and start fresh
```bash
python main.py --reset
```

### All CLI options
```
--goal, -g        Learning goal
--domain, -d      Domain (python, sql, linux, dsa, ...)
--cycles, -c      Number of learning cycles
--llm, -l         Backend: ollama | groq
--model, -m       Model name
--topics-per-cycle  Topics per cycle (default: 3)
--questions       Quiz questions per topic (default: 7)
--reset           Clear all saved state
--config          Path to settings YAML
```

---

## Learning Pipeline (One Cycle)

```
1. CurriculumManager → pick top-priority topics
2. WebSearcher       → DuckDuckGo search for each topic
3. ContentFetcher    → fetch + clean + chunk web content
4. VectorStore       → embed chunks with sentence-transformers → ChromaDB
5. Retriever         → retrieve top-k relevant chunks
6. TeacherAgent      → LLM generates structured notes
7. QuizGenerator     → LLM creates 7 mixed MCQ + short-answer questions
8. StudentAgent      → LLM attempts quiz (no notes context)
9. Evaluator         → LLM grades answers semantically
10. CurriculumManager → update weights (weak topics get higher priority)
11. Logger           → write JSON logs, notes, quizzes to disk
```

---

## Output Files

After running, you'll find:

| Path | Content |
|---|---|
| `data/notes/cycle_1/*.md` | Structured markdown notes per topic |
| `data/quizzes/cycle_1/*.json` | Quiz questions + answers |
| `data/logs/cycle_01_*.json` | Cycle performance log |
| `data/state/curriculum.json` | Updated topic priorities |
| `data/state/agent_state.json` | Full session history |

---

## Part 2 (Coming Soon)

- Streamlit dashboard with cycle visualization
- Score progression charts
- Notes browser + quiz viewer
- Live agent activity feed

---

## Requirements

- Python 3.10+
- Ollama installed (for offline mode)
- Groq API key (for online mode, free at console.groq.com)
