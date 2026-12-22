"""Centralized configuration loaded from environment variables / .env."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

# Load .env if present (does not override already-exported environment variables).
load_dotenv(dotenv_path=ENV_PATH, override=False)

# MongoDB
MONGODB_URI: str = os.getenv("MONGODB_URI", "").strip()
MONGODB_DB_NAME: str = os.getenv("MONGODB_DB_NAME", "GENesis_db").strip() or "GENesis_db"
MONGODB_COLLECTION: str = os.getenv("MONGODB_COLLECTION", "RAG_app").strip() or "RAG_app"

# Embeddings (Gemini Embedding API — lightweight & Vercel-compatible, zero torch/transformers)
EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "gemini-embedding-001").strip() or "gemini-embedding-001"
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "768"))

# Chunking parameters
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
MAX_TABLE_CHUNK_SIZE: int = int(os.getenv("MAX_TABLE_CHUNK_SIZE", "2400"))

# Retrieval
TOP_K: int = int(os.getenv("TOP_K", "6"))

# LLM configuration (Gemini default; Groq swappable)
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

# Optional Groq fallback / swap
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

# Upload limits
MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "50"))
FRONTEND_DIR: Path = BASE_DIR / "frontend"

# Exact fallback required by specification
NOT_AVAILABLE_MESSAGE = "The requested information is not available in the provided document."
