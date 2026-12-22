# KLH Academic Rules Assistant (Problem 1: RAG Web Portal)

A production-ready Retrieval-Augmented Generation (RAG) web portal for querying university academic regulations PDFs (e.g., `KLH_Document.pdf`). It extracts both prose and structured tables, stores local dense embeddings in MongoDB, and answers questions strictly grounded in the retrieved passages with **Section Name** and **Page Number** citations.

## Architecture Overview

- **Backend:** FastAPI (`backend/main.py`)
  - `backend/ingest.py` — Hybrid `pdfplumber` (tables → Markdown) + `PyMuPDF` (color/font-aware text & section headings, Vision OCR for embedded image tables, cross-page clause stitching), semantic overlapping chunking (`~800` chars / `150` overlap), **Gemini Embedding API (`gemini-embedding-001`, 768-d, L2-normalized)** for lightweight serverless/Vercel deployment, MongoDB batch storage (`RAG_app`).
  - `backend/rag.py` — NumPy cosine similarity retrieval over MongoDB + lightweight exact-term/number keyword boosting (top 6 chunks), modular LLM generation (`gemini-2.5-flash` via `google-genai`; swappable to Groq).
  - `backend/config.py` — Centralized `.env` configuration.
- **Frontend:** Responsive HTML/CSS/JS portal (`frontend/`) served directly by FastAPI (zero Node build step required).
  - Live MongoDB connection badge & active document indicator.
  - Drag-and-drop PDF upload with live ingestion progress (pages, chunks, tables, text) and inline-confirmed clear button.
  - 10 quick-test evaluation buttons (`frontend/eval_questions.json`) that run live RAG queries.
  - Clean Markdown rendering (including tables & citation chips) + collapsible **Retrieved Sources (MongoDB)** panel under every answer.

## Project Structure

```text
├── api/
│   └── index.py             # Vercel Serverless entrypoint
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── rag.py
│   └── main.py
├── frontend/
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── eval_questions.json
├── vercel.json              # Vercel deployment config (60s timeout, bundles frontend/backend)
├── .env.example
├── .gitignore
├── requirements.txt
├── ARCHITECTURE_NOTE.md
└── README.md
```

## Setup & Run Instructions

### 1. Create and activate a virtual environment (optional, recommended)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your credentials:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
MONGODB_DB_NAME=GENesis_db
MONGODB_COLLECTION=RAG_app
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

> **Note:** No manual Atlas Vector Search index setup is required — cosine similarity is computed in NumPy over the stored embeddings in `academic_chunks`, so it works immediately on any MongoDB Atlas or local MongoDB instance.

> **Swapping to Groq (optional):** Uncomment `LLM_PROVIDER=groq` and set `GROQ_API_KEY` in `.env` — no code changes needed.

### 4. Start the server

```powershell
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser. Interactive API docs are available at **http://localhost:8000/docs**.

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/status` | MongoDB connection status, active documents, chunk stats, LLM config, and live ingestion progress. |
| `POST` | `/upload` | Multipart PDF upload (`file`, optional `replace_existing=true`). Extracts text/tables, embeds locally, stores in MongoDB. |
| `POST` | `/chat` | JSON `{ "question": "...", "doc_name": null, "top_k": 6 }`. Retrieves top 6 chunks and returns a strictly grounded answer + sources. |
| `POST` / `DELETE` | `/clear` | Deletes stored chunks from `academic_chunks` (all, or filtered by `doc_name`). |

## Deploy to Vercel (via GitHub Import)

This repo is pre-configured for zero-config Vercel deployment (`api/index.py`, `vercel.json`, and lightweight `gemini-embedding-001` embeddings — no `torch` or `transformers`):

1. Go to **https://vercel.com/new** and import **`s-yaswanthkumar/RAG-app`**.
2. Under **Environment Variables**, add:
   - `MONGODB_URI` — your MongoDB Atlas connection string
   - `MONGODB_DB_NAME` — `GENesis_db`
   - `MONGODB_COLLECTION` — `RAG_app`
   - `GEMINI_API_KEY` — your Google Gemini API key
   - `GEMINI_MODEL` — `gemini-2.5-flash`
   - `EMBEDDING_MODEL_NAME` — `gemini-embedding-001`
   - `EMBEDDING_DIM` — `768`
3. In **MongoDB Atlas → Network Access**, allow `0.0.0.0/0` so Vercel serverless IPs can connect.
4. Click **Deploy**.

> **Note:** Vercel Serverless Functions have a 4.5 MB request body limit and 60s max duration on Hobby/Pro. Gemini's Free Tier caps embeddings at 100 chunks/min, so large PDFs (like a 28-page handbook) should be ingested locally against the same MongoDB database; live querying (`/chat`) on Vercel uses only 1 embedding call per query and responds in seconds.

## MongoDB Document Schema (`GENesis_db.RAG_app`)

```json
{
  "doc_name": "KLH_Document.pdf",
  "page_number": 12,
  "section_name": "3.2 Grading System",
  "content": "| Letter Grade | Grade Points | ... |",
  "embedding": [0.0123, -0.0456, "... 384 floats ..."],
  "is_table": true
}
```

## Customizing the 10 Quick-Test Evaluation Questions

Edit [frontend/eval_questions.json](frontend/eval_questions.json) with the exact 10 evaluation questions from your hackathon handout — changes reflect immediately on page refresh. Every button executes a live RAG request against `/chat` (zero hardcoded answers).
