"""FastAPI server for Problem 1: KLH Academic Rules Assistant (RAG + MongoDB)."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import config
from backend.ingest import (
    check_mongo_connection,
    clear_all_chunks,
    get_ingest_progress,
    ingest_pdf_to_mongodb,
)
from backend.rag import answer_question, invalidate_retrieval_cache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="KLH Academic Rules Assistant API",
    description="RAG-powered Academic Regulations Assistant backed by MongoDB, local SentenceTransformers, and Gemini.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    doc_name: Optional[str] = Field(default=None)
    top_k: int = Field(default=config.TOP_K, ge=1, le=12)


class ClearRequest(BaseModel):
    doc_name: Optional[str] = Field(default=None)


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/status")
def status():
    """Return MongoDB connection status, active document(s), chunk stats, and config."""
    mongo = check_mongo_connection()
    return {
        "mongodb": mongo,
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.GROQ_MODEL if config.LLM_PROVIDER == "groq" else config.GEMINI_MODEL,
        "llm_configured": bool(
            config.GROQ_API_KEY if config.LLM_PROVIDER == "groq" else config.GEMINI_API_KEY
        ),
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "top_k": config.TOP_K,
        "ingest_progress": get_ingest_progress(),
    }


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    replace_existing: bool = Form(True),
):
    """Upload an academic regulations PDF, extract text + tables, embed locally,
    and store chunks in MongoDB collection `academic_chunks`.
    """
    filename = Path(file.filename or "").name
    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files (.pdf) are supported.")

    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    temp_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            temp_path = Path(tmp.name)
            total_bytes = 0
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size of {config.MAX_UPLOAD_MB} MB.",
                    )
                tmp.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        result = await asyncio.to_thread(
            ingest_pdf_to_mongodb,
            pdf_path=temp_path,
            doc_name=filename,
            replace_existing=replace_existing,
        )
        invalidate_retrieval_cache()
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("PDF ingestion failed for '%s'", filename)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


@app.post("/chat")
def chat(payload: ChatRequest):
    """Run live RAG retrieval against MongoDB and generate a strictly grounded answer."""
    try:
        result = answer_question(
            question=payload.question,
            doc_name=payload.doc_name,
            top_k=payload.top_k,
        )
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("RAG chat request failed")
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {exc}")


@app.post("/clear")
def clear_chunks(payload: Optional[ClearRequest] = None):
    """Clear stored chunks from MongoDB `academic_chunks` (all or for one doc_name)."""
    try:
        doc_name = payload.doc_name if payload else None
        result = clear_all_chunks(doc_name=doc_name)
        invalidate_retrieval_cache()
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to clear MongoDB chunks")
        raise HTTPException(status_code=500, detail=f"Clear failed: {exc}")


@app.delete("/clear")
def clear_chunks_delete(doc_name: Optional[str] = None):
    """DELETE alias for `/clear` for convenience."""
    try:
        result = clear_all_chunks(doc_name=doc_name)
        invalidate_retrieval_cache()
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed to clear MongoDB chunks")
        raise HTTPException(status_code=500, detail=f"Clear failed: {exc}")


# ---------------------------------------------------------------------------
# Static Frontend Hosting
# ---------------------------------------------------------------------------

if config.FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(config.FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = config.FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return {"message": "KLH Academic Rules Assistant API is running. Frontend not found."}
    return FileResponse(str(index_file))
