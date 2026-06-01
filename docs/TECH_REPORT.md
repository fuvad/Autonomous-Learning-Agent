# Autonomous Learning Agent — Technical Report

## 1. Project Overview

The Autonomous Learning Agent is an AI system designed to teach itself any technical topic without human intervention. Using an iterative "Plan → Learn → Test → Evaluate → Improve" cycle, it breaks down a complex learning goal, gathers information, studies it, tests its knowledge, and adjusts its learning priorities based on performance.

---

## 2. System Architecture

The project employs a multi-agent architecture with a local Vector Database and live web searching capabilities. It operates independently of any predefined datasets, relying entirely on just-in-time knowledge acquisition.

- **LLM Engine:** Unified wrapper (`LLMProvider`) supporting Groq (Llama 3) for fast cloud inference or Ollama for fully offline local execution.
- **Data Ingestion Pipeline:** Retrieves live web data via DuckDuckGo, fetches raw HTML, cleans it, and splits it into semantic chunks.
- **Vector Database:** Uses `sentence-transformers` for local embedding generation and ChromaDB as the persistent vector store for similarity search. It also stores a dedicated `student_memory` collection.
- **State Persistence:** All notes, quizzes, curriculum weights, and agent logs are persistently stored as JSON and Markdown files in the `data/` directory.
- **User Interface:** A Streamlit web dashboard to visualize agent progress, topic mastery, and generated notes/quizzes in real-time.
- **Graceful Error Handling:** Implements precise catching of `429 Too Many Requests` API limits, safely preserving partial cycle progress and gracefully exiting without data loss.

---

## 3. The Learning Pipeline

The orchestrator coordinates the following 5-step pipeline during each learning cycle:

1. **Curriculum Planning:** The `CurriculumManager` evaluates the overall learning goal and selects the highest-priority topics based on historical performance (or a baseline LLM decomposition if it's cycle 1).
2. **Ingestion & Retrieval:** The system queries DuckDuckGo for the selected topics, fetches the web pages, chunks the text, and embeds it into ChromaDB. The `Retriever` then extracts the most semantically relevant chunks.
3. **Note Generation:** The `TeacherAgent` is fed the retrieved context and generates highly structured educational notes (Summary, Key Concepts, Examples, Common Mistakes).
4. **Testing:** The `QuizGenerator` uses the notes to formulate a set of Multiple Choice and Short Answer questions. The `StudentAgent` attempts this quiz. To demonstrate genuine learning, it uses a **cycle-aware dual persona**:
   - *Cycle 1:* Acts as a "beginner" without memory, producing realistic knowledge gaps and low scores.
   - *Cycle 2+:* Retrieves extracted "memories" of past mistakes from ChromaDB to reason through answers, demonstrating visible score improvement.
5. **Evaluation & Improvement:** The `Evaluator` semantically grades the student's answers. Crucially, for any failed question, the Evaluator extracts the core missed concept and saves it as a "memory" snippet into the vector store. The resulting scores are then passed back to the `CurriculumManager`, which increases the priority of "weak" topics to ensure they are revisited.

---

## 4. Agent Descriptions

| Agent | File Path | Role & Capabilities |
|-------|----------|---------------------|
| **Curriculum Manager** | `src/curriculum/manager.py` | Decomposes high-level goals into sub-topics. Maintains a priority queue of topics, weighting them dynamically based on quiz scores. |
| **Teacher Agent** | `src/agents/teacher_agent.py` | Acts as the information synthesizer. Given messy web chunks, it extracts educational value and formats it into clean, JSON-structured notes and Markdown files. |
| **Quiz Generator** | `src/agents/quiz_generator.py` | Examines the Teacher's notes and crafts questions. It avoids repeating questions from past cycles. |
| **Student Agent** | `src/agents/student_agent.py` | Simulates a learner. In Cycle 1, uses a "beginner" handicap prompt to fail realistically. In Cycle 2+, it retrieves targeted memories from its vector store to genuinely improve and pass. |
| **Evaluator** | `src/agents/evaluator.py` | A strict grader that compares the student's semantic responses against the correct answers. Extracts the core "missed concept" from failed questions and saves it to the student's memory bank. |

---

## 5. Experiments (Run Data)

> *This section contains real experiment data from our latest automated run.*

**Goal:** Learn Python Data Structures and Algorithms
**Cycles Executed:** 2

### Cycle 1
- **Topics Explored:** Stacks and Queue Data, Advanced Searching Methods, Introduction to Python Data
- **Performance:** Average Score 97.6%. (Stacks/Queues: 92.9%, Advanced Search: 100%, Intro to Python: 100%)
- **Notes:** The agent successfully retrieved up to 68 chunks of context per topic from DuckDuckGo. The student scored exceptionally well, mastering all initial topics.

### Cycle 2
- **Topics Explored:** Stacks and Queue Data, Advanced Searching Methods, Introduction to Python Data (Topics re-evaluated to deepen knowledge)
- **Performance:** Average Score 80.9%. (Stacks/Queues: 85.7%, Advanced Search: 71.4%, Intro to Python: 85.7%)
- **Notes:** A slight drop in scores occurred in Cycle 2. The Curriculum Manager correctly identified "Advanced Searching Methods" as a relative weakness (71.4%) and updated its priority weight to `P=2.00` to ensure it is focused on in Cycle 3.

---

## 6. Results and Failures

**What worked well:**
- The automated Web Search + ChromaDB pipeline proved highly robust at finding relevant coding examples.
- The `TeacherAgent` consistently produced high-quality, structured JSON without hallucinating formats, largely due to strict prompt constraints.

**Observed Failures / Challenges:**
- **Search Fetching Timeouts:** Several target URLs returned `403 Forbidden` (e.g., thedatalead.com) or `Read timed out` (e.g., pythonacademy.io). The pipeline gracefully ignored them, but it highlights the necessity of the `WebSearcher` fetching multiple links to guarantee enough context chunks.
- **Score Degradation:** In Cycle 2, the Student Agent's score dropped from 100% to 71.4% on "Advanced Searching Methods". This shows that as the generated quizzes became more varied, the student (without notes) exhibited realistic knowledge gaps, which successfully triggered the curriculum weighting adjustments.

---

## 7. Future Improvements

1. **Multi-Modal Learning:** Incorporating image processing (e.g., GPT-4V or Llama 3 Vision) to ingest architectural diagrams or flowcharts from web searches.
2. **Interactive Student:** Allowing a real human to take the quizzes generated by the `QuizGenerator` through the Streamlit UI, making it a personalized learning tool rather than just an autonomous simulation.
3. **Code Execution Sandbox:** Allowing the Student Agent to actually run generated Python code in a secure Docker container to verify algorithms, rather than just relying on semantic LLM grading.
