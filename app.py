import streamlit as st
import requests
import json

API_URL = "http://localhost:8000"  # FastAPI backend

st.set_page_config(page_title="AI Tutor", layout="wide")

# -------------------------
# Session State
# -------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "user_email" not in st.session_state:
    st.session_state["user_email"] = None
if "latest_plan" not in st.session_state:
    st.session_state["latest_plan"] = {}

# -------------------------
# Sidebar: Authentication + Study Planner
# -------------------------
st.sidebar.header("🔑 Login")
user_email = st.sidebar.text_input("Enter your email", value=st.session_state["user_email"] or "")
if st.sidebar.button("Set Email"):
    if user_email.strip() == "":
        st.sidebar.warning("⚠ Please enter a valid email")
    else:
        st.session_state["user_email"] = user_email
        st.sidebar.success(f"✅ Email set: {user_email}")

if not st.session_state["user_email"]:
    st.warning("⚠ Please log in with email to continue")
    st.stop()

# -------------------------
# Study Planner Input
# -------------------------
st.sidebar.header("📚 Study Planner")
study_request = st.sidebar.text_area("Enter topic + days (optional)", "Plan OS in 5 days")

# -------------------------
# Generate Plan
# -------------------------
if st.sidebar.button("Generate Plan"):
    try:
        resp = requests.post(
            f"{API_URL}/studyplan",
            json={
                "user_input": str(study_request),
                "user_id": st.session_state["user_email"]
            }
        )
        if resp.status_code == 200:
            data = resp.json()
            st.sidebar.success(f"✅ Plan for {data.get('topic','N/A')} in {data.get('days','?')} days")
            st.sidebar.json(data.get("study_plan") or data.get("schedule") or {})
            st.session_state["latest_plan"] = data
        else:
            st.sidebar.error(f"❌ Failed to generate plan ({resp.status_code})")
    except Exception as e:
        st.sidebar.error(f"⚠️ Backend error: {e}")

# -------------------------
# Add to Google Calendar
# -------------------------
if st.sidebar.button("Add to Calendar"):
    if not st.session_state.get("latest_plan"):
        st.sidebar.warning("⚠ Generate a study plan first!")
    else:
        try:
            resp = requests.post(
                f"{API_URL}/studyplan",
                json={
                    "user_input": str(study_request),
                    "user_id": st.session_state["user_email"]
                }
            )
            if resp.status_code == 200:
                data = resp.json()
                st.sidebar.success("✅ Plan synced to Google Calendar!")

                # Display calendar nicely
                calendar_data = data.get("calendar") or {}
                st.subheader("📅 Study Schedule")
                if calendar_data:
                    for day, info in calendar_data.items():
                        topic = info.get("Topic", "N/A")
                        start = info.get("Start", "?")
                        end = info.get("End", "?")
                        duration = info.get("Duration", "?")
                        st.markdown(f"**{day}**: {topic} ⏰ {start} → {end} ({duration})")
                else:
                    st.info("No calendar events available yet.")
            else:
                st.sidebar.error(f"❌ Failed to add to calendar ({resp.status_code})")
        except Exception as e:
            st.sidebar.error(f"⚠️ Backend error: {e}")

# -------------------------
# File Upload for RAG
# -------------------------
st.subheader("📂 Upload Documents for RAG")
uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
if uploaded_file:
    files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
    with st.spinner("Processing document..."):
        try:
            resp = requests.post(f"{API_URL}/upload", files=files)
            if resp.status_code == 200:
                st.success(resp.json().get("message", f"✅ Uploaded {uploaded_file.name}"))
            else:
                st.error(resp.json().get("error", "❌ Upload failed"))
        except Exception as e:
            st.error(f"⚠️ Backend error: {e}")

# -------------------------
# Main Chat Section
# -------------------------
st.title("💬 AI Tutor Chat")

# Display chat history
for msg in st.session_state["messages"]:
    with st.chat_message("user" if msg["role"] == "user" else "ai"):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("Ask me anything..."):
    prompt = str(prompt)
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        resp = requests.post(
            f"{API_URL}/chat",
            json={
                "question": prompt,
                "context_mode": True,
                "user_id": st.session_state["user_email"]
            }
        )
        if resp.status_code == 200:
            answer = resp.json().get("answer", "⚠️ No response")
        else:
            answer = f"❌ Error ({resp.status_code})"
    except Exception as e:
        answer = f"⚠️ Backend error: {e}"

    st.session_state["messages"].append({"role": "ai", "content": answer})
    with st.chat_message("ai"):
        st.markdown(answer)

# -------------------------
# Study Schedule Viewer (Topic-wise)
# -------------------------
if st.session_state.get("latest_plan"):
    st.subheader("📅 Study Schedule (Topic-wise)")
    plan = st.session_state["latest_plan"]
    schedule = plan.get("schedule") or plan.get("day_mapping") or {}
    study_plan = plan.get("study_plan") or plan.get("plan") or {}

    if schedule:
        for day, sessions in schedule.items():
            st.markdown(f"### 📌 {day}")
            # Multiple sessions per day
            if isinstance(sessions, list):
                for i, sess in enumerate(sessions, start=1):
                    topic = sess.get("Topic") or sess.get("title") or f"Session {i}"
                    start = sess.get("Start", "?")
                    end = sess.get("End", "?")
                    duration = sess.get("Duration", "?")
                    st.markdown(f"- **{topic}** ⏰ {start} → {end} ({duration})")
            else:
                st.markdown(f"- {study_plan.get(day, 'No details available')}")
    else:
        st.info("No study schedule available yet.")
