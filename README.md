# CareerPilot AI — Resume Match & AI Mock Interviews

Full-stack AI career coach: scores your resume against any job description, highlights skill gaps, generates tailored interview questions with Llama 3.3, grades each answer with feedback and a model answer, and tracks progress over time.

**Stack:** FastAPI · SQLite · scikit-learn (TF-IDF + cosine similarity) · Groq LLM (JSON mode) · Chart.js · Vanilla JS

## Run locally
```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # add your Groq key
uvicorn main:app --reload
```
Open http://127.0.0.1:8000
