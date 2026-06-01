import os
import json
import streamlit as st

# Setup page config
st.set_page_config(
    page_title="Autonomous Learning Agent",
    page_icon="🧠",
    layout="wide"
)

# Constants
DATA_DIR = "data"
STATE_DIR = os.path.join(DATA_DIR, "state")
NOTES_DIR = os.path.join(DATA_DIR, "notes")
QUIZZES_DIR = os.path.join(DATA_DIR, "quizzes")
LOGS_DIR = os.path.join(DATA_DIR, "logs")

# Helper functions to load data
def load_json(path):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def get_cycles():
    if not os.path.exists(LOGS_DIR):
        return []
    logs = [f for f in os.listdir(LOGS_DIR) if f.startswith("cycle_") and f.endswith(".json")]
    # Extract cycle numbers and sort
    cycles = []
    for log in logs:
        try:
            parts = log.replace(".json", "").split("_")
            c_num = int(parts[1])
            cycles.append((c_num, log))
        except:
            pass
    return sorted(cycles, key=lambda x: x[0])

# Sidebar navigation
st.sidebar.title("🧠 Learning Agent")
st.sidebar.markdown("---")

app_mode = st.sidebar.radio("Navigation", ["Dashboard", "Cycle Explorer"])

if app_mode == "Dashboard":
    st.title("Agent Dashboard")
    
    # Load state data
    agent_state = load_json(os.path.join(STATE_DIR, "agent_state.json"))
    curriculum = load_json(os.path.join(STATE_DIR, "curriculum.json"))
    
    if not agent_state and not curriculum:
        st.warning("No learning data found. Run the agent first using `python main.py`")
    else:
        # Overview Cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            goal = curriculum.get("goal", "Unknown Goal") if curriculum else "Unknown"
            st.metric("Learning Goal", goal[:30] + ("..." if len(goal)>30 else ""))
            
        with col2:
            cycles_completed = len(agent_state.get("history", [])) if agent_state else 0
            st.metric("Cycles Completed", cycles_completed)
            
        with col3:
            if curriculum and "topics" in curriculum:
                topics_count = len(curriculum["topics"])
                mastered = sum(1 for t in curriculum["topics"].values() if t.get("mastered", False))
                st.metric("Topics Mastered", f"{mastered} / {topics_count}")
            else:
                st.metric("Topics Mastered", "0")
                
        st.markdown("---")
        
        # Curriculum Status
        st.subheader("📚 Curriculum Status")
        if curriculum and "topics" in curriculum:
            # Create a clean list for the table
            table_data = []
            for topic_name, data in curriculum["topics"].items():
                table_data.append({
                    "Topic": topic_name,
                    "Priority": round(data.get("priority", 0.0), 3),
                    "Best Score": f"{data.get('best_score', 0.0)*100:.1f}%",
                    "Status": "✅ Mastered" if data.get("mastered") else "🔄 Learning"
                })
            
            # Sort by priority descending
            table_data = sorted(table_data, key=lambda x: x["Priority"], reverse=True)
            st.table(table_data)

elif app_mode == "Cycle Explorer":
    st.title("Cycle Explorer")
    
    cycles = get_cycles()
    
    if not cycles:
        st.warning("No cycle data found.")
    else:
        cycle_options = {f"Cycle {c[0]}": c for c in cycles}
        selected_cycle_str = st.selectbox("Select Cycle", list(cycle_options.keys()))
        selected_cycle = cycle_options[selected_cycle_str]
        
        cycle_log = load_json(os.path.join(LOGS_DIR, selected_cycle[1]))
        
        if cycle_log:
            st.header(f"Results for Cycle {cycle_log.get('cycle', '?')}")
            
            # Metrics
            st.metric("Overall Cycle Score", f"{cycle_log.get('overall_score', 0.0)*100:.1f}%")
            
            st.markdown("---")
            
            topics = cycle_log.get("topics", [])
            
            if not topics:
                st.info("No topics explored in this cycle.")
            else:
                # Create tabs for each topic
                tabs = st.tabs(topics)
                
                for i, topic in enumerate(topics):
                    with tabs[i]:
                        st.subheader(f"Topic: {topic}")
                        score = cycle_log.get("topic_scores", {}).get(topic, 0.0)
                        
                        status = "✅ Pass" if score >= 0.8 else ("⚠️ Warn" if score >= 0.6 else "❌ Fail")
                        st.markdown(f"**Score:** {score*100:.1f}% ({status})")
                        
                        # Sub-tabs for Notes, Quiz, Evaluation
                        sub_tab1, sub_tab2, sub_tab3 = st.tabs(["📝 Notes", "❓ Quiz", "📊 Evaluation"])
                        
                        safe_topic = topic.replace(" ", "_").replace("/", "_")[:50]
                        cycle_num = cycle_log.get("cycle")
                        
                        with sub_tab1:
                            md_path = os.path.join(NOTES_DIR, f"cycle_{cycle_num}", f"{safe_topic}.md")
                            if os.path.exists(md_path):
                                with open(md_path, 'r', encoding='utf-8') as f:
                                    st.markdown(f.read())
                            else:
                                st.info("No notes found for this topic.")
                                
                        with sub_tab2:
                            quiz_path = os.path.join(QUIZZES_DIR, f"cycle_{cycle_num}", f"{safe_topic}.json")
                            quiz_data = load_json(quiz_path)
                            
                            if quiz_data:
                                for q in quiz_data:
                                    st.markdown(f"**Q{q.get('id', '?')}:** {q.get('question', '')}")
                                    if q.get('type') == 'mcq':
                                        for opt in q.get('options', []):
                                            st.markdown(f"- {opt}")
                                    st.markdown(f"*Correct Answer:* {q.get('correct_answer', '')}")
                                    st.markdown(f"*Explanation:* {q.get('explanation', '')}")
                                    st.markdown("---")
                            else:
                                st.info("No quiz found for this topic.")
                                
                        with sub_tab3:
                            eval_data = cycle_log.get("evaluations", {}).get(topic, {})
                            
                            if eval_data:
                                st.markdown(f"**Evaluator Feedback:**")
                                st.info(eval_data.get("feedback", "No overall feedback provided."))
                                
                                st.markdown("### Question Breakdown")
                                pairs = eval_data.get("graded_pairs", [])
                                for p in pairs:
                                    with st.expander(f"Q{p.get('id', '?')} - Score: {p.get('score', 0.0)*100:.0f}%"):
                                        st.markdown(f"**Question:** {p.get('question', '')}")
                                        st.markdown(f"**Student Answer:** {p.get('student', '')}")
                                        st.markdown(f"**Correct Answer:** {p.get('correct', '')}")
                                        st.markdown(f"**Feedback:** {p.get('feedback', '')}")
                            else:
                                st.info("No evaluation data found for this topic.")