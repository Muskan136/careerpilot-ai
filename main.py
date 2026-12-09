import os, re, json, sqlite3
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
app = FastAPI(title="CareerPilot AI")
SKILLS = ["python","java","c++","javascript","typescript","react","node","express","fastapi","django","flask","sql","mongodb","postgresql",
          "docker","kubernetes","aws","azure","gcp","git","machine learning","deep learning","nlp","pandas","numpy","scikit-learn",
          "tensorflow","pytorch","llm","rag","langchain","langgraph","power bi","tableau","statistics","data structures","rest api","ci/cd"]

def db():
    c = sqlite3.connect("careerpilot.db")
    c.execute("create table if not exists sessions(id integer primary key, role text, score real, created text default current_timestamp)")
    c.execute("create table if not exists answers(id integer primary key, sid int, question text, answer text, score int, feedback text)")
    return c

def llm(prompt):
    key = os.getenv("GROQ_API_KEY")
    if not key: raise HTTPException(500, "Add GROQ_API_KEY to .env")
    r = Groq(api_key=key).chat.completions.create(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        response_format={"type": "json_object"}, messages=[{"role": "user", "content": prompt}])
    return json.loads(r.choices[0].message.content)

def skills(t): t = t.lower(); return {s for s in SKILLS if re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", t)}

class Analyze(BaseModel): resume: str; jd: str; role: str = "Software Engineer"

@app.post("/api/analyze")
def analyze(r: Analyze):
    if len(r.resume) < 50 or len(r.jd) < 50: raise HTTPException(400, "Paste a longer resume and job description")
    sim = cosine_similarity(TfidfVectorizer(stop_words="english").fit_transform([r.resume, r.jd]))[0, 1]
    rs, js = skills(r.resume), skills(r.jd)
    cover = len(rs & js) / len(js) if js else sim
    score = round(100 * (0.5 * sim + 0.5 * cover), 1)
    with db() as c: sid = c.execute("insert into sessions(role,score) values(?,?)", (r.role, score)).lastrowid
    q = llm(f"Role: {r.role}\nJD: {r.jd[:3000]}\nResume: {r.resume[:3000]}\nReturn JSON {{\"questions\": [6 interview questions mixing technical, project-based and HR, tailored to gaps]}}")
    return {"sid": sid, "score": score, "matched": sorted(rs & js), "missing": sorted(js - rs), "questions": q["questions"]}

class Answer(BaseModel): question: str; answer: str

@app.post("/api/evaluate/{sid}")
def evaluate(sid: int, a: Answer):
    e = llm(f"Evaluate this interview answer strictly.\nQ: {a.question}\nA: {a.answer}\nReturn JSON {{\"score\": 0-10 integer, \"feedback\": \"2 sentences\", \"better_answer\": \"model answer under 80 words\"}}")
    with db() as c: c.execute("insert into answers(sid,question,answer,score,feedback) values(?,?,?,?,?)", (sid, a.question, a.answer, e["score"], e["feedback"]))
    return e

@app.get("/api/progress")
def progress():
    rows = db().execute("select s.id, s.role, s.score, s.created, avg(a.score) from sessions s left join answers a on a.sid=s.id group by s.id order by s.id").fetchall()
    return [dict(id=i, role=r, match=m, created=t, interview=round(v * 10, 1) if v is not None else None) for i, r, m, t, v in rows]

app.mount("/", StaticFiles(directory="static", html=True), name="static")
