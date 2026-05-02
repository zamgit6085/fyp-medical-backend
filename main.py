from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import google.generativeai as genai
from dotenv import load_dotenv
import sqlite3
from datetime import datetime

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Startup / Shutdown lifespan
# ─────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    print("\n" + "=" * 60)
    print("🚀 AI MEDICAL CHATBOT BACKEND LIVE")
    print("=" * 60 + "\n")
    yield

app = FastAPI(
    title="AI-Driven Medical Chatbot API",
    description="Backend API for the AI Medical Chatbot FYP — PMAS-Arid Agriculture University 2026",
    version="2.0.0",
    lifespan=lifespan,
)

# ─────────────────────────────────────────────────────────────────────────────
# CORS — reads allowed origins from environment variable for production
# Set ALLOWED_ORIGIN in Railway to your Vercel frontend URL
# e.g.  ALLOWED_ORIGIN=https://ai-medical-bot.vercel.app
# ─────────────────────────────────────────────────────────────────────────────
FRONTEND_URL = os.getenv("ALLOWED_ORIGIN", "http://localhost:5173")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        FRONTEND_URL,
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Gemini AI setup
# ─────────────────────────────────────────────────────────────────────────────
GEMINI_MODEL = "gemini-1.5-flash"

API_KEY = os.getenv("GOOGLE_API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)
    print("✅ Gemini API Key Loaded!")
else:
    print("⚠️  WARNING: GOOGLE_API_KEY not set in environment variables!")

# ─────────────────────────────────────────────────────────────────────────────
# SQLite Database
# ─────────────────────────────────────────────────────────────────────────────
DB_NAME = "chat_history.db"

def init_db():
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patient_records (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp    DATETIME,
                user_input   TEXT,
                allergies    TEXT,
                ai_diagnosis TEXT
            )
        """)
        conn.commit()
        conn.close()
        print("🗄️  SQLite Database initialised!")
    except Exception as e:
        print(f"⚠️  DB Init Error: {e}")

def save_to_db(symptoms: str, allergies: str, ai_response: str):
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO patient_records (timestamp, user_input, allergies, ai_diagnosis) VALUES (?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), symptoms, allergies, ai_response),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"⚠️  DB Save Error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Pydantic models
# ─────────────────────────────────────────────────────────────────────────────
class ConsultationRequest(BaseModel):
    symptoms:  str
    allergies: str = "None"

class ConsultationResponse(BaseModel):
    ai_response: str
    timestamp:   str

# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/")
def health_check():
    return {
        "status":   "Active",
        "database": "SQLite Connected",
        "model":    GEMINI_MODEL,
        "version":  "2.0.0",
    }


@app.post("/api/consultation", response_model=ConsultationResponse)
def get_diagnosis(request: ConsultationRequest):
    """
    Accepts patient symptoms and known allergies.
    Returns an AI-generated structured medical consultation
    and saves the record to SQLite.
    """
    if not API_KEY:
        raise HTTPException(status_code=500, detail="Server configuration error: API key missing.")
    if not request.symptoms.strip():
        raise HTTPException(status_code=400, detail="Symptoms field cannot be empty.")

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)

        prompt = f"""
        You are a professional Medical AI Assistant.
        Patient Input: {request.symptoms}
        Known Allergies: {request.allergies}

        RULES:
        1. If input is NOT medical, respond politely in plain text only.
        2. If input IS medical, follow the STRICT FORMAT below.
        3. NO ASTERISKS — do not use * anywhere.
        4. Use • for bullet points.
        5. Write all MEDICINE NAMES in UPPERCASE.

        STRICT FORMAT:

        🩺 DIAGNOSIS / CONDITION
        ──────────────────────────────
        (Brief, clear diagnosis)

        💊 RECOMMENDED OTC MEDICINES
        ──────────────────────────────
        • MEDICINE_NAME (dosage info)
        (Strictly avoid any medicine the patient is allergic to)

        🛡️ PRECAUTIONS & HOME CARE
        ──────────────────────────────
        • Precaution 1
        • Precaution 2

        ⚠️ IMPORTANT MEDICAL ADVICE
        ──────────────────────────────
        (Always advise consulting a real doctor for serious cases)
        """

        print(f"⏳ Processing: {request.symptoms[:60]}...")
        response  = model.generate_content(prompt)
        ai_reply  = response.text.strip()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        save_to_db(request.symptoms, request.allergies, ai_reply)

        return ConsultationResponse(ai_response=ai_reply, timestamp=timestamp)

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise HTTPException(status_code=503, detail="AI service unavailable. Please try again.")


@app.get("/api/history")
def get_history(limit: int = 20):
    """Returns the last N consultation records from the database."""
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, timestamp, user_input, allergies, ai_diagnosis "
            "FROM patient_records ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        rows = cursor.fetchall()
        conn.close()
        return {
            "records": [
                {
                    "id":           r[0],
                    "timestamp":    r[1],
                    "symptoms":     r[2],
                    "allergies":    r[3],
                    "ai_diagnosis": r[4],
                }
                for r in rows
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
