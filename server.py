import asyncio
import json
import os
from typing import List, Dict, Any
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from main import load_config, merge_args, reset_state
from src.llm.provider import LLMProvider
from src.agents.orchestrator import LearningOrchestrator

app = FastAPI(title="Autonomous Learning Agent API")

# Allow CORS for React frontend (Vite defaults to 5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory state
current_run_status: List[Dict[str, Any]] = []
is_running = False

class StartRequest(BaseModel):
    goal: str
    cycles: int = 3
    domain: str = "python"

def run_agent(goal: str, cycles: int, domain: str):
    global is_running
    try:
        # Clear old state so we don't resume previous goals
        reset_state()
        
        # Build config similar to main.py
        config = load_config("configs/settings.yaml")
        config["goal"] = goal
        config["cycles"] = cycles
        config["domain"] = domain
        
        # Build LLM
        llm_cfg = config.get("llm", {})
        backend = llm_cfg.get("backend", "groq")
        if backend == "ollama":
            model = llm_cfg.get("ollama_model", "llama3.2:3b")
        else:
            model = llm_cfg.get("groq_model", "llama-3.3-70b-versatile")
            
        llm = LLMProvider(
            backend=backend,
            model=model,
            temperature=llm_cfg.get("temperature", 0.7),
            max_tokens=llm_cfg.get("max_tokens", 2048),
            fallback_to_groq=llm_cfg.get("fallback_to_groq", True),
            ollama_base_url=llm_cfg.get("ollama_base_url", "http://localhost:11434"),
        )
        
        def status_callback(status: Dict[str, Any]):
            current_run_status.append(status)
            
        orchestrator = LearningOrchestrator(config=config, llm=llm, status_callback=status_callback)
        orchestrator.run(n_cycles=cycles)
    except Exception as e:
        current_run_status.append({"type": "error", "message": str(e)})
    finally:
        is_running = False


@app.post("/api/start")
async def start_agent(req: StartRequest, background_tasks: BackgroundTasks):
    global is_running, current_run_status
    if is_running:
        return {"status": "error", "message": "Agent is already running"}
    
    is_running = True
    current_run_status = [] # reset
    background_tasks.add_task(run_agent, req.goal, req.cycles, req.domain)
    return {"status": "started"}

@app.get("/api/status")
async def get_status():
    return {
        "is_running": is_running,
        "events": current_run_status
    }

@app.get("/api/cycles")
async def get_cycles():
    logs_dir = "data/logs"
    if not os.path.exists(logs_dir):
        return []
        
    cycles = []
    for f in os.listdir(logs_dir):
        if f.startswith("cycle_") and f.endswith(".json"):
            try:
                with open(os.path.join(logs_dir, f), 'r') as fp:
                    cycles.append(json.load(fp))
            except:
                pass
                
    # Sort by cycle number
    cycles.sort(key=lambda x: x.get("cycle", 0))
    return cycles
