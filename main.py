from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import os, tempfile, json, datetime, pytz, re
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

# Load environment variables
load_dotenv()
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_EMBED_DEPLOY = os.getenv("AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

# FastAPI Setup
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# LLM + VectorStore Setup
embeddings = AzureOpenAIEmbeddings(
    model="text-embedding-ada-002",
    deployment=AZURE_EMBED_DEPLOY,
    api_key=AZURE_KEY,
    azure_endpoint=AZURE_ENDPOINT,
    api_version=AZURE_API_VERSION
)

qdrant_client = QdrantClient(path="qdrant_db")
collection_name = "study_materials"
if collection_name not in [c.name for c in qdrant_client.get_collections().collections]:
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
    )

vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name=collection_name,
    embedding=embeddings
)

llm = AzureChatOpenAI(
    deployment_name=AZURE_DEPLOYMENT,
    api_key=AZURE_KEY,
    azure_endpoint=AZURE_ENDPOINT,
    api_version="2023-12-01-preview",
    temperature=0.7,
)

# Chatbot
bot_state = {"history": []}

class ChatRequest(BaseModel):
    question: str
    context_mode: bool = True
    user_id: str

@app.post("/chat")
def chat(request: ChatRequest):
    global bot_state
    user_question = request.question

    if request.context_mode:
        results = vector_store.similarity_search_with_score(user_question, k=3)
        context_text = "\n\n".join([doc.page_content for doc, _ in results]) if results else ""
        prompt = f"Answer based on the following context:\n{context_text}\nQuestion: {user_question}"
    else:
        prompt = user_question

    response = llm.invoke([HumanMessage(content=prompt)])
    answer = response.content

    bot_state["history"].append({"user": user_question, "assistant": answer})
    return {"answer": answer}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        suffix = ".pdf" if file.filename.endswith(".pdf") else ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path) if file.filename.endswith(".pdf") else TextLoader(tmp_path, encoding="utf-8")
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)
        vector_store.add_documents(chunks)

        return {"message": f"✅ Uploaded {file.filename}, stored {len(chunks)} chunks."}
    except Exception as e:
        return {"error": str(e)}

SCOPES = ['https://www.googleapis.com/auth/calendar']
IST = pytz.timezone("Asia/Kolkata")

def get_user_credentials(user_id: str):
    token_path = f"tokens/{user_id}_token.json"
    creds = None
    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=8080, access_type="offline", prompt="consent")
        os.makedirs("tokens", exist_ok=True)
        with open(token_path, "w") as token:
            token.write(creds.to_json())
    return creds

def extract_topic_days(state: dict) -> dict:
    user_text = state.get("user_input", "")
    current_date = datetime.datetime.now(IST).replace(hour=0, minute=0, second=0, microsecond=0)
    
    prompt = f"""
    Extract from: "{user_text}"
    - Topic: the main study topic
    - Target date: YYYY-MM-DD or null if not specified
    - Number of days: integer if specified, else null
    - Preferred start hour: 0-23 integer if specified, else null
    - Preferred end hour: 0-23 integer if specified, else null
    - Daily study hours: float if specified, else null
    Return strict JSON: {{"topic":"...","target_date": "YYYY-MM-DD" or null, "num_days": int or null, "start_hour": int or null, "end_hour": int or null, "daily_hours": float or null}}
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    try:
        parsed = json.loads(response.content)
        topic = parsed.get("topic", user_text)
        target_date_str = parsed.get("target_date")
        if target_date_str:
            try:
                target_date = datetime.datetime.strptime(target_date_str, "%Y-%m-%d")
                target_date = IST.localize(target_date.replace(hour=0, minute=0, second=0, microsecond=0))
                days = max((target_date - current_date).days, 1)
                if days < 1:
                    days = 5
            except ValueError:
                days = parsed.get("num_days") or 5
        else:
            days = parsed.get("num_days") or 5
        start_hour = parsed.get("start_hour") or 4
        end_hour = parsed.get("end_hour") or 23
        daily_hours = parsed.get("daily_hours") or None
    except:
        topic = user_text
        days = 5
        start_hour = 4
        end_hour = 23
        daily_hours = None

    state["topic"] = topic
    state["days"] = days
    state["start_hour"] = start_hour
    state["end_hour"] = end_hour
    state["daily_hours"] = daily_hours
    base_date = current_date.replace(hour=start_hour, minute=0, second=0, microsecond=0) + datetime.timedelta(days=1)
    state["start_date"] = base_date
    return state


def generate_study_plan(state: dict) -> dict:

    topic = state.get("topic")
    days = state.get("days", 5)
    daily_hours = state.get("daily_hours")

    if daily_hours:
        prompt = f"""
        You are an expert study planner.
        Create a structured {days}-day study plan for the topic "{topic}".
        Break it down into {days} *progressive and non-overlapping* subtopics that are core components of "{topic}".

        Each day must have exactly:
          - "Topic": the subtopic name (short and precise, 1–5 words)
          - "Time Allocation": fixed "{daily_hours} hours"

        Return only strict JSON in this format (no extra text):
        {{
          "Day 1": {{"Topic": "subtopic", "Time Allocation": "{daily_hours} hours"}},
          "Day 2": {{"Topic": "subtopic", "Time Allocation": "{daily_hours} hours"}},
          ...
        }}
        """
    else:
        prompt = f"""
        You are an expert study planner.
        Create a structured {days}-day study plan for the topic "{topic}".
        Break it down into {days} *progressive and non-overlapping* subtopics that are core components of "{topic}".
        Each subtopic must build upon the previous one logically.

        Each day must have exactly:
          - "Topic": the subtopic name 
          - "Time Allocation": between 1–4 hours

        Return only strict JSON in this format (no extra text):
        {{
          "Day 1": {{"Topic": "subtopic", "Time Allocation": "X hours"}},
          "Day 2": {{"Topic": "subtopic", "Time Allocation": "X hours"}},
          ...
        }}
        """

    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        state["study_plan"] = json.loads(response.content)
    except Exception as e:
        # fallback if JSON parse fails
        default_hours = daily_hours or 2
        state["study_plan"] = {
            f"Day {i+1}": {
                "Topic": f"{topic} Part {i+1}",
                "Time Allocation": f"{default_hours} hours"
            }
            for i in range(days)
        }

    return state


def add_to_calendar(state: dict) -> dict:
    study_plan = state.get("study_plan", {})
    user_id = state.get("user_id")
    if not user_id:
        raise ValueError("user_id required")

    creds = get_user_credentials(user_id)
    service = build('calendar', 'v3', credentials=creds)
    calendar_id = "primary"

    day_mapping = {}  # store events per day

    for day, item in study_plan.items():
        topic = item.get("Topic")
        hours = float(item.get("Time Allocation", "1").split()[0])
        # Create start and end times for each day
        start_time = (state.get("start_date") + datetime.timedelta(days=int(day.split()[1])-1))
        end_time = start_time + datetime.timedelta(hours=hours)

        event = {
            "summary": topic,
            "start": {"dateTime": start_time.isoformat(), "timeZone": "Asia/Kolkata"},
            "end": {"dateTime": end_time.isoformat(), "timeZone": "Asia/Kolkata"},
        }

        created_event = service.events().insert(calendarId=calendar_id, body=event).execute()
        # Store the event info in day_mapping
        day_mapping[day] = {
            "Topic": topic,
            "Start": start_time.isoformat(),
            "End": end_time.isoformat(),
            "Duration": f"{hours} hours"
        }

    state["calendar"] = day_mapping  # ✅ Save all assigned events
    return state


   
graph = StateGraph(dict)
graph.add_node("extract", extract_topic_days)
graph.add_node("generate_plan", generate_study_plan)
graph.add_node("calendar", add_to_calendar)
graph.add_edge(START, "extract")
graph.add_edge("extract", "generate_plan")
graph.add_edge("generate_plan", "calendar")
graph.add_edge("calendar", END)

study_app = graph.compile()

class StudyRequest(BaseModel):
    user_input: str
    user_id: str

# ...existing code...
@app.post("/studyplan")
def studyplan(req: StudyRequest):
    inputs = {"user_input": req.user_input, "user_id": req.user_id}
    result = study_app.invoke(inputs)
    return {
        "topic": result.get("topic"),
        "days": result.get("days"),
        "calendar": result.get("calendar"),
        "schedule": result.get("day_mapping")
    }
# ...existing code...
