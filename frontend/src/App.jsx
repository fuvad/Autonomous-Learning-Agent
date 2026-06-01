import { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import { Play, Loader2, CheckCircle2, XCircle, AlertTriangle, BookOpen, Clock, Activity } from 'lucide-react';
import './index.css';

const PREDEFINED_GOALS = [
  "Learn Python Data Structures and Algorithms",
  "Master React Hooks and State Management",
  "Understand Machine Learning Basics",
  "Learn System Design and Architecture",
  "Master SQL and Database Normalization"
];

const API_BASE = "http://localhost:8000/api";

function App() {
  const [goal, setGoal] = useState(PREDEFINED_GOALS[0]);
  const [customGoal, setCustomGoal] = useState("");
  const [cycles, setCycles] = useState(3);
  
  const [isRunning, setIsRunning] = useState(false);
  const [events, setEvents] = useState([]);
  const [completedCycles, setCompletedCycles] = useState([]);
  
  const logContainerRef = useRef(null);

  // Derived: is user using a custom goal?
  const isCustomGoalActive = customGoal.trim() !== "";
  const activeGoal = isCustomGoalActive ? customGoal.trim() : goal;

  // Poll status when running
  useEffect(() => {
    let interval;
    if (isRunning) {
      interval = setInterval(async () => {
        try {
          const res = await axios.get(`${API_BASE}/status`);
          setEvents(res.data.events);
          
          if (!res.data.is_running && isRunning) {
            setIsRunning(false);
            fetchCompletedCycles();
          }
        } catch (error) {
          console.error("Error fetching status:", error);
        }
      }, 1000);
    }
    return () => clearInterval(interval);
  }, [isRunning]);

  // Auto-scroll logs
  useEffect(() => {
    if (logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [events]);

  const fetchCompletedCycles = async () => {
    try {
      const res = await axios.get(`${API_BASE}/cycles`);
      setCompletedCycles(res.data);
    } catch (error) {
      console.error("Error fetching cycles:", error);
    }
  };

  useEffect(() => {
    fetchCompletedCycles();
  }, []);

  const handleStart = async () => {
    if (isRunning) return;
    
    try {
      setIsRunning(true);
      setEvents([]);
      setCompletedCycles([]);
      const res = await axios.post(`${API_BASE}/start`, {
        goal: activeGoal,
        cycles: parseInt(cycles),
        domain: "generic"
      });

      // Backend returns HTTP 200 even on logical errors — check the body
      if (res.data.status === "error") {
        alert(`Could not start: ${res.data.message}`);
        setIsRunning(false);
      }
    } catch (error) {
      console.error("Error starting agent:", error);
      setIsRunning(false);
      alert("Failed to connect to backend. Is the server running?");
    }
  };

  const renderEvent = (event, i) => {
    switch (event.type) {
      case 'run_start':
        return <div key={i} className="log-item" style={{color: 'var(--primary-color)'}}>🚀 Starting run for goal: "{event.goal}"</div>;
      case 'cycle_start':
        return <div key={i} className="log-item" style={{color: 'var(--warning-color)'}}>🔄 --- Cycle {event.cycle} ---</div>;
      case 'topic_start':
        return <div key={i} className="log-item" style={{color: 'var(--text-primary)'}}>📚 Topic: {event.topic}</div>;
      case 'step':
        return <div key={i} className="log-item text-secondary" style={{paddingLeft: '20px'}}>↳ {event.step}</div>;
      case 'topic_score': {
        const color = event.status === 'PASS' ? 'var(--success-color)' : (event.status === 'WARN' ? 'var(--warning-color)' : 'var(--danger-color)');
        return <div key={i} className="log-item" style={{paddingLeft: '20px', color}}>✓ Score: {(event.score * 100).toFixed(1)}% [{event.status}]</div>;
      }
      case 'cycle_end':
        return <div key={i} className="log-item" style={{color: 'var(--success-color)'}}>🏁 Cycle {event.cycle} complete (Avg: {(event.avg_score * 100).toFixed(1)}%)</div>;
      case 'error':
        return <div key={i} className="log-item" style={{color: 'var(--danger-color)'}}>❌ Error: {event.message}</div>;
      default:
        return <div key={i} className="log-item text-secondary">{JSON.stringify(event)}</div>;
    }
  };

  return (
    <div>
      <h1>🧠 Autonomous Learning Agent</h1>
      
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '2rem' }}>
        {/* LEFT COLUMN: Controls & Live Progress */}
        <div className="flex-col gap-4">
          <div className="glass-panel">
            <h2>Configure Learning</h2>
            
            {/* Predefined Goal dropdown — dimmed when custom goal is typed */}
            <div className="input-group">
              <label className="input-label" style={{ opacity: isCustomGoalActive ? 0.4 : 1 }}>
                Select Predefined Goal&nbsp;
                {isCustomGoalActive && (
                  <span style={{color: 'var(--warning-color)', fontSize: '0.78rem'}}>
                    (overridden by custom goal below)
                  </span>
                )}
              </label>
              <select 
                className="custom-select"
                value={goal}
                onChange={(e) => setGoal(e.target.value)}
                disabled={isRunning || isCustomGoalActive}
                style={{
                  opacity: isCustomGoalActive ? 0.35 : 1,
                  cursor: (isRunning || isCustomGoalActive) ? 'not-allowed' : 'pointer'
                }}
              >
                {PREDEFINED_GOALS.map((g, i) => (
                  <option key={i} value={g}>{g}</option>
                ))}
              </select>
            </div>

            {/* Custom Goal input */}
            <div className="input-group">
              <label className="input-label">
                Or Enter Custom Goal&nbsp;
                {isCustomGoalActive && (
                  <span style={{color: 'var(--success-color)', fontSize: '0.78rem'}}>✓ Active</span>
                )}
              </label>
              <div style={{ position: 'relative' }}>
                <input 
                  type="text" 
                  className="custom-input"
                  placeholder="Type any topic you want to learn..."
                  value={customGoal}
                  onChange={(e) => setCustomGoal(e.target.value)}
                  disabled={isRunning}
                  style={{ width: '100%', paddingRight: customGoal ? '36px' : '16px' }}
                />
                {/* Clear button */}
                {customGoal && !isRunning && (
                  <button
                    onClick={() => setCustomGoal("")}
                    title="Clear custom goal"
                    style={{
                      position: 'absolute', right: '10px', top: '50%',
                      transform: 'translateY(-50%)', background: 'none',
                      border: 'none', color: 'var(--text-secondary)',
                      cursor: 'pointer', fontSize: '1.1rem', lineHeight: 1
                    }}
                  >✕</button>
                )}
              </div>
            </div>

            <div className="input-group">
              <label className="input-label">Learning Cycles ({cycles})</label>
              <input 
                type="range" 
                min="1" 
                max="5" 
                value={cycles}
                onChange={(e) => setCycles(e.target.value)}
                disabled={isRunning}
                style={{ cursor: 'pointer' }}
              />
            </div>

            {/* Active goal preview */}
            <div style={{
              background: 'rgba(99,102,241,0.08)', borderRadius: '8px',
              padding: '10px 14px', marginBottom: '1rem', fontSize: '0.85rem',
              color: 'var(--text-secondary)', border: '1px solid rgba(99,102,241,0.2)'
            }}>
              Will learn: <strong style={{ color: 'var(--text-primary)' }}>{activeGoal}</strong>
            </div>

            <button 
              className="btn" 
              style={{ width: '100%' }}
              onClick={handleStart}
              disabled={isRunning}
            >
              {isRunning
                ? <><Loader2 className="animate-spin" size={20} /> Agent Running...</>
                : <><Play size={20} /> Start Learning</>
              }
            </button>
          </div>

          {(isRunning || events.length > 0) && (
            <div className="glass-panel mt-4">
              <h2 className="flex items-center gap-2">
                <Activity size={24} style={{ color: 'var(--primary-color)' }}/> 
                Live Progress
              </h2>
              <div className="log-container" ref={logContainerRef}>
                {events.length === 0 && <div className="text-secondary">Waiting for agent to initialize...</div>}
                {events.map((ev, i) => renderEvent(ev, i))}
              </div>
            </div>
          )}
        </div>

        {/* RIGHT COLUMN: Results */}
        <div className="flex-col gap-4">
          <div className="glass-panel" style={{ height: '100%' }}>
            <h2>Completed Cycles</h2>
            {completedCycles.length === 0 ? (
              <div className="text-secondary text-center mt-4">
                No completed cycles yet. Run the agent to see results here!
              </div>
            ) : (
              <div className="flex-col gap-4">
                {completedCycles.map((cycle, idx) => (
                  <div key={idx} style={{ 
                    background: 'rgba(0,0,0,0.2)', 
                    padding: '16px', 
                    borderRadius: '8px',
                    borderLeft: `4px solid ${cycle.overall_score >= 0.8 ? 'var(--success-color)' : 'var(--warning-color)'}`
                  }}>
                    <div className="flex justify-between items-center mb-4">
                      <h3 style={{ margin: 0 }}>Cycle {cycle.cycle}</h3>
                      <div className="flex items-center gap-2" style={{ fontWeight: 'bold' }}>
                        <Clock size={16} /> {Math.round(cycle.elapsed_seconds || 0)}s
                      </div>
                    </div>
                    
                    <div style={{ fontSize: '1.2rem', marginBottom: '16px' }}>
                      Overall Score: <span style={{ color: cycle.overall_score >= 0.8 ? 'var(--success-color)' : (cycle.overall_score >= 0.6 ? 'var(--warning-color)' : 'var(--danger-color)') }}>
                        {(cycle.overall_score * 100).toFixed(1)}%
                      </span>
                    </div>

                    <div className="flex-col gap-2">
                      <div className="input-label mb-2">Topics Explored:</div>
                      {cycle.topics.map((t, ti) => {
                        const score = (cycle.topic_scores[t] || 0) * 100;
                        let Icon = XCircle;
                        let col = 'var(--danger-color)';
                        if (score >= 80) { Icon = CheckCircle2; col = 'var(--success-color)'; }
                        else if (score >= 60) { Icon = AlertTriangle; col = 'var(--warning-color)'; }
                        
                        return (
                          <div key={ti} className="flex justify-between items-center" style={{ background: 'rgba(255,255,255,0.03)', padding: '8px 12px', borderRadius: '4px' }}>
                            <span className="flex items-center gap-2">
                              <BookOpen size={16} style={{ color: 'var(--text-secondary)'}}/>
                              {t}
                            </span>
                            <span className="flex items-center gap-2" style={{ color: col, fontWeight: 'bold' }}>
                              {score.toFixed(1)}% <Icon size={18} />
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
