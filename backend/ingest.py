"""PDF extraction (text + structured Markdown tables), semantic chunking,
local SentenceTransformer embeddings, and MongoDB ingestion pipeline.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import pymupdf  # PyMuPDF
import numpy as np
import pdfplumber
from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

from backend import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared lazy singletons for Embeddings & MongoDB
# ---------------------------------------------------------------------------

_mongo_lock = threading.Lock()
_mongo_client: Optional[MongoClient] = None
_mongo_uri_in_use: Optional[str] = None

# In-memory progress snapshot so the UI can optionally inspect live status
_ingest_progress_lock = threading.Lock()
_ingest_progress: dict[str, Any] = {
    "active": False,
    "stage": "idle",
    "message": "",
    "doc_name": "",
    "pages_processed": 0,
    "total_pages": 0,
    "chunks_created": 0,
    "chunks_stored": 0,
}


def set_ingest_progress(**kwargs: Any) -> None:
    with _ingest_progress_lock:
        _ingest_progress.update(kwargs)


def get_ingest_progress() -> dict[str, Any]:
    with _ingest_progress_lock:
        return dict(_ingest_progress)


def _get_genai_client():
    """Return a configured google-genai Client for Gemini embeddings."""
    if not config.GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Add it to your environment / .env file."
        )
    from google import genai

    return genai.Client(api_key=config.GEMINI_API_KEY)


def _l2_normalize_matrix(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-12, norms)
    return (arr / norms).astype(np.float32)


def _parse_retry_delay_seconds(exc: Exception, default: float = 20.0) -> float:
    """Extract retry delay seconds from a Gemini 429 RESOURCE_EXHAUSTED error message."""
    msg = str(exc)
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
    if m:
        return min(75.0, float(m.group(1)) + 2.0)
    m2 = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+)", msg, re.IGNORECASE)
    if m2:
        return min(75.0, float(m2.group(1)) + 2.0)
    return default


def embed_texts(texts: list[str], batch_size: int = 40) -> list[list[float]]:
    """Compute L2-normalized dense vector embeddings via Gemini Embedding API.

    Respects Free Tier rate limits (100 embed requests/min) by parsing server-provided
    retry delays and retrying automatically on HTTP 429 / transient errors.
    """
    if not texts:
        return []

    from google.genai import types

    client = _get_genai_client()
    all_vecs: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        last_err: Optional[Exception] = None
        for attempt in range(5):
            try:
                res = client.models.embed_content(
                    model=config.EMBEDDING_MODEL_NAME,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=config.EMBEDDING_DIM,
                    ),
                )
                vecs = [list(e.values) for e in res.embeddings]
                all_vecs.extend(vecs)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait_s = _parse_retry_delay_seconds(exc, default=20.0 + 10.0 * attempt)
                else:
                    wait_s = 2.0 * (attempt + 1)
                logger.warning(
                    "Embedding batch %d-%d failed (attempt %d/5); waiting %.1fs: %s",
                    start,
                    start + len(batch),
                    attempt + 1,
                    wait_s,
                    err_str[:180],
                )
                time.sleep(wait_s)
        if last_err is not None:
            raise last_err

    matrix = _l2_normalize_matrix(np.asarray(all_vecs, dtype=np.float32))
    return matrix.tolist()


def embed_query(query: str) -> np.ndarray:
    """Compute an L2-normalized query embedding vector as a 1D float32 array."""
    from google.genai import types

    client = _get_genai_client()
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            res = client.models.embed_content(
                model=config.EMBEDDING_MODEL_NAME,
                contents=[query],
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=config.EMBEDDING_DIM,
                ),
            )
            vec = np.asarray(res.embeddings[0].values, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            return (vec / norm).astype(np.float32) if norm > 0 else vec
        except Exception as exc:
            last_err = exc
            if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                time.sleep(_parse_retry_delay_seconds(exc, default=10.0))
            else:
                time.sleep(1.0 * (attempt + 1))
    raise last_err  # type: ignore[misc]


def get_mongo_collection(uri_override: Optional[str] = None) -> Collection:
    """Return the MongoDB collection handle for `academic_chunks`."""
    global _mongo_client, _mongo_uri_in_use
    uri = (uri_override or config.MONGODB_URI).strip()
    if not uri:
        raise ValueError(
            "MONGODB_URI is not configured. Add it to your .env file and restart the server."
        )

    with _mongo_lock:
        if _mongo_client is None or _mongo_uri_in_use != uri:
            if _mongo_client is not None:
                try:
                    _mongo_client.close()
                except Exception:
                    pass
            _mongo_client = MongoClient(
                uri,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
                socketTimeoutMS=15000,
            )
            _mongo_uri_in_use = uri

        db = _mongo_client[config.MONGODB_DB_NAME]
        return db[config.MONGODB_COLLECTION]


def check_mongo_connection() -> dict[str, Any]:
    """Ping MongoDB and return status, active documents, and chunk counts."""
    if not config.MONGODB_URI:
        return {
            "connected": False,
            "error": "MONGODB_URI is missing in .env",
            "db_name": config.MONGODB_DB_NAME,
            "collection": config.MONGODB_COLLECTION,
            "total_chunks": 0,
            "table_chunks": 0,
            "text_chunks": 0,
            "documents": [],
            "active_document": None,
        }

    try:
        collection = get_mongo_collection()
        collection.database.client.admin.command("ping")

        total_chunks = collection.count_documents({})
        table_chunks = collection.count_documents({"is_table": True})
        text_chunks = total_chunks - table_chunks

        pipeline = [
            {
                "$group": {
                    "_id": "$doc_name",
                    "chunk_count": {"$sum": 1},
                    "table_count": {"$sum": {"$cond": ["$is_table", 1, 0]}},
                    "min_page": {"$min": "$page_number"},
                    "max_page": {"$max": "$page_number"},
                }
            },
            {"$sort": {"_id": 1}},
        ]
        doc_rows = list(collection.aggregate(pipeline))
        documents = [
            {
                "doc_name": row["_id"],
                "chunk_count": row["chunk_count"],
                "table_count": row["table_count"],
                "pages": f"{row['min_page']}-{row['max_page']}" if row["min_page"] != row["max_page"] else str(row["min_page"]),
                "max_page": row["max_page"],
            }
            for row in doc_rows
            if row.get("_id")
        ]

        active_document = documents[0]["doc_name"] if len(documents) == 1 else (
            ", ".join(d["doc_name"] for d in documents) if documents else None
        )

        return {
            "connected": True,
            "error": None,
            "db_name": config.MONGODB_DB_NAME,
            "collection": config.MONGODB_COLLECTION,
            "total_chunks": total_chunks,
            "table_chunks": table_chunks,
            "text_chunks": text_chunks,
            "documents": documents,
            "active_document": active_document,
        }
    except (PyMongoError, ValueError) as exc:
        return {
            "connected": False,
            "error": str(exc),
            "db_name": config.MONGODB_DB_NAME,
            "collection": config.MONGODB_COLLECTION,
            "total_chunks": 0,
            "table_chunks": 0,
            "text_chunks": 0,
            "documents": [],
            "active_document": None,
        }


# ---------------------------------------------------------------------------
# PDF Parsing Helpers (Hybrid pdfplumber Tables + PyMuPDF Text/Headings)
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
_PAGE_NUMBER_ONLY_RE = re.compile(r"^\s*(?:page\s*)?\d+\s*(?:of\s*\d+)?\s*$", re.IGNORECASE)
_SECTION_PATTERN_RE = re.compile(
    r"^(?:"
    r"(?:SECTION|CHAPTER|ANNEXURE|APPENDIX|ARTICLE|CLAUSE|PART|UNIT|REGULATION|RULE)\s+[IVXLC0-9A-Z]+(?:[.:)\-\s].*)?"
    r"|\d+(?:\.\d+){0,3}\.?\s+[A-Z][^\n]{2,100}"
    r"|[A-Z]\.\s+[A-Z][^\n]{2,100}"
    r")$"
)
_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:Table|Schedule|Annexure|Appendix|Grading\s+Scale|Evaluation\s+(?:Pattern|Scheme|Split))\s*[0-9A-Za-z.\-:]*",
    re.IGNORECASE,
)


@dataclass
class PageElement:
    """Ordered block extracted from a single PDF page."""

    y0: float
    kind: str  # "heading" | "text" | "table"
    content: str
    page_number: int
    printed_page: Optional[int] = None


@dataclass
class ExtractedChunk:
    doc_name: str
    page_number: int
    section_name: str
    content: str
    is_table: bool
    printed_page: Optional[int] = None


def _clean_cell(cell: Any) -> str:
    if cell is None:
        return ""
    text = str(cell).replace("\r\n", "\n").replace("\r", "\n").strip()
    # Replace internal newlines with space to keep Markdown rows valid & compact.
    text = re.sub(r"\s*\n+\s*", " ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    # Escape literal pipes so Markdown columns do not shift.
    text = text.replace("|", "\\|")
    return text.strip()


def _table_rows_to_markdown(rows: list[list[Any]]) -> tuple[str, list[str], list[list[str]], list[str]]:
    """Convert raw pdfplumber table rows into a clean GFM Markdown table.

    Drops leading bogus single-cell prose rows (which pdfplumber sometimes grabs
    from surrounding borders) and returns them separately so prose is kept as text.
    Returns (markdown_string, header_cells, data_rows, dropped_prose_rows).
    """
    cleaned_rows: list[list[str]] = []
    for row in rows:
        if not row:
            continue
        cleaned = [_clean_cell(c) for c in row]
        if any(cell for cell in cleaned):
            cleaned_rows.append(cleaned)

    dropped_prose: list[str] = []
    while cleaned_rows:
        non_empty_vals = [c for c in cleaned_rows[0] if c]
        if len(non_empty_vals) == 1 and len(non_empty_vals[0]) >= 140:
            dropped_prose.append(non_empty_vals[0].replace("\\|", "|"))
            cleaned_rows.pop(0)
        else:
            break

    if len(cleaned_rows) < 2:
        return "", [], [], dropped_prose

    max_cols = max(len(r) for r in cleaned_rows)
    if max_cols < 2:
        return "", [], [], dropped_prose

    # Check non-empty cell density to reject spurious boxes/borders
    total_cells = len(cleaned_rows) * max_cols
    non_empty = sum(1 for r in cleaned_rows for c in r if c)
    if total_cells == 0 or (non_empty / total_cells) < 0.22:
        return "", [], [], dropped_prose

    normalized = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    # Ensure every header column has a non-empty label
    header = [cell if cell else f"Col {idx + 1}" for idx, cell in enumerate(normalized[0])]
    data_rows = normalized[1:]

    sep = ["---"] * max_cols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in data_rows:
        lines.append("| " + " | ".join(r) + " |")

    return "\n".join(lines), header, data_rows, dropped_prose


def _estimate_body_font_size(doc: pymupdf.Document) -> float:
    """Estimate the dominant body font size across the PDF."""
    size_counts: Counter[float] = Counter()
    for page in doc:
        blocks = page.get_text("dict").get("blocks", [])
        for block in blocks:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if not text:
                        continue
                    size = round(float(span.get("size", 10.0)), 1)
                    size_counts[size] += len(text)
    if not size_counts:
        return 10.0
    return size_counts.most_common(1)[0][0]


def _norm_margin_text(text: str) -> str:
    """Normalize a running header/footer line by stripping variable page numbers."""
    norm = _WHITESPACE_RE.sub(" ", text).strip().lower()
    norm = re.sub(r"\bpage\s*\d+(?:\s*of\s*\d+)?\b", "", norm)
    norm = re.sub(r"(?:^\d+\s+|\s+\d+$)", "", norm).strip()
    return norm


def _detect_repeated_margin_lines(doc: pymupdf.Document) -> set[str]:
    """Detect running headers/footers that repeat across pages (ignoring page numbers)."""
    if len(doc) < 3:
        return set()
    counts: Counter[str] = Counter()
    for page in doc:
        height = page.rect.height or 1.0
        seen_on_page: set[str] = set()
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                y0, y1 = line["bbox"][1], line["bbox"][3]
                if y0 < height * 0.09 or y1 > height * 0.91:
                    text = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                    norm = _norm_margin_text(text)
                    if norm and len(norm) <= 130:
                        seen_on_page.add(norm)
        for item in seen_on_page:
            counts[item] += 1

    threshold = max(3, int(len(doc) * 0.45))
    return {line for line, c in counts.items() if c >= threshold}


def _detect_printed_page_number(fitz_page: pymupdf.Page, pdf_page_num: int) -> int:
    """Extract the printed page number from the page's top/bottom margin, defaulting to pdf_page_num."""
    height = fitz_page.rect.height or 1.0
    candidates: list[int] = []
    for block in fitz_page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            y0, y1 = line["bbox"][1], line["bbox"][3]
            if y0 < height * 0.09 or y1 > height * 0.91:
                text = _WHITESPACE_RE.sub(" ", "".join(s.get("text", "") for s in line.get("spans", []))).strip()
                if not text:
                    continue
                m_only = re.match(r"^(?:page\s*)?(\d{1,4})(?:\s*of\s*\d+)?$", text, re.IGNORECASE)
                if m_only:
                    candidates.append(int(m_only.group(1)))
                    continue
                m_end = re.search(r"\s(\d{1,4})$", text)
                if m_end:
                    val = int(m_end.group(1))
                    if 1 <= val <= 999 and abs(val - pdf_page_num) <= 25:
                        candidates.append(val)
    return candidates[0] if candidates else pdf_page_num


def _detect_repeated_image_xrefs(doc: pymupdf.Document) -> set[int]:
    """Identify logos/watermarks repeated across >= 3 pages so Vision OCR skips them."""
    if len(doc) < 3:
        return set()
    counts: Counter[int] = Counter()
    for page in doc:
        seen = {info["xref"] for info in page.get_image_info(xrefs=True) if info.get("xref")}
        for xref in seen:
            counts[xref] += 1
    return {xref for xref, c in counts.items() if c >= 3}


def _ocr_image_table_with_gemini(png_bytes: bytes, page_number: int) -> str:
    """Use Gemini 2.5 Flash multimodal vision to extract embedded image tables as GFM Markdown."""
    if not config.GEMINI_API_KEY:
        return ""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=config.GEMINI_API_KEY)
        prompt = (
            "Extract all tables and text visible in this image verbatim as clean GitHub-Flavored Markdown. "
            "Keep exact column headers, numbers, grade letters, percentage ranges, symbols (μ, σ, ≥, ≤, >=, <=), "
            "and formulas. Do NOT summarize, explain, or invent anything. "
            "If this image contains only a logo, icon, or decorative graphic with no informational text/table, reply with: EMPTY"
        )
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text or text.upper() == "EMPTY":
            return ""
        # Strip accidental markdown code fences if the model wrapped the table
        text = re.sub(r"^```(?:markdown|md)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
        return text
    except Exception as exc:
        logger.warning("Gemini image-table OCR failed on page %d: %s", page_number, exc)
        return ""


def _is_colored_span(span: dict[str, Any]) -> bool:
    """Return True if a text span uses a distinctly non-black / non-gray RGB color."""
    color_int = span.get("color")
    if not isinstance(color_int, int):
        return False
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    spread = max(r, g, b) - min(r, g, b)
    # Ignore pure black/gray and near-white text
    return spread >= 45 and min(r, g, b) < 200


def _inside_any_bbox(bbox: tuple[float, float, float, float], table_bboxes: list[tuple[float, float, float, float]], margin: float = 3.0) -> bool:
    """Return True if the center of `bbox` falls inside any table bbox."""
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if (tx0 - margin) <= cx <= (tx1 + margin) and (ty0 - margin) <= cy <= (ty1 + margin):
            return True
    return False


def _is_heading_line(
    text: str,
    avg_size: float,
    is_bold: bool,
    is_colored: bool,
    body_size: float,
) -> bool:
    """Adaptive heading detection supporting font-size, bold, AND colored headings."""
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if not cleaned or len(cleaned) < 3 or len(cleaned) > 120:
        return False
    if _PAGE_NUMBER_ONLY_RE.match(cleaned):
        return False
    # Ignore lone bullets, Q/A FAQ markers, clause items, or prose labels containing colons
    if cleaned.startswith(("•", "◦", "▪", "-", "*", "–", "—", "Q:", "A:", "q:", "a:")):
        return False
    if re.match(r"^(?:Note|Clause|Penalty|Example|Hint|Tip|Entry|Exit)\b\s*\d*\s*:", cleaned, re.IGNORECASE):
        return False
    if re.match(r"^\([a-z0-9ivx]+\)\s", cleaned, re.IGNORECASE):
        return False
    if cleaned.endswith((".", ",", ";", "?")):
        if not (len(cleaned) <= 50 and _SECTION_PATTERN_RE.match(cleaned.rstrip("."))):
            return False
    # Treat table captions (e.g., "Table 2.1: Letter Grading Scale") as captions, not section headings
    if avg_size < body_size * 1.25 and _TABLE_CAPTION_RE.match(cleaned) and not re.match(r"^(?:ANNEXURE|APPENDIX)\b", cleaned, re.IGNORECASE):
        return False
    if sum(ch.isalpha() for ch in cleaned) < 2:
        return False

    # Reject inline bullet-style definitions like "Minimum Attendance: 85% is required..."
    if ":" in cleaned:
        after_colon = cleaned.split(":", 1)[1].strip()
        if after_colon and not is_colored and avg_size < body_size * 1.15:
            return False

    # Strongly larger font than body text
    if avg_size >= body_size * 1.15:
        return True

    # Colored heading (e.g., orange/red/navy section titles common in university handbooks)
    if is_colored and len(cleaned) <= 85 and len(cleaned.split()) <= 12 and not cleaned.endswith(":"):
        return True

    # Slightly larger + bold
    if is_bold and avg_size >= body_size * 1.04:
        return True

    # Bold short line matching section numbering or ALL CAPS title
    if is_bold and len(cleaned) <= 95:
        if _SECTION_PATTERN_RE.match(cleaned):
            return True
        alpha_chars = [c for c in cleaned if c.isalpha()]
        if alpha_chars and (sum(c.isupper() for c in alpha_chars) / len(alpha_chars)) >= 0.85:
            return True
        if len(cleaned.split()) <= 8 and not cleaned.endswith(":") and not re.search(r"\b(?:is|are|was|were|can|may|will|must|shall)\b", cleaned.lower()):
            return True

    # Explicit academic section heading regex even if font isn't bolded in PDF
    if len(cleaned) <= 90 and re.match(
        r"^(?:SECTION|CHAPTER|ANNEXURE|APPENDIX|ARTICLE|PART)\s+[IVXLC0-9A-Z]+(?:\s*[:.\-].*)?$",
        cleaned,
        re.IGNORECASE,
    ):
        return True

    return False


def _clean_section_title(text: str) -> str:
    title = _WHITESPACE_RE.sub(" ", text).strip()
    title = title.strip(":–—- ")
    return title[:120] if title else "General Regulations"


def _extract_page_elements(
    fitz_page: pymupdf.Page,
    plumber_page: pdfplumber.page.Page,
    page_number: int,
    printed_page: int,
    body_size: float,
    repeated_margins: set[str],
    repeated_xrefs: set[int],
) -> list[PageElement]:
    """Extract ordered headings, text blocks, vector tables, and image-embedded tables."""
    elements: list[PageElement] = []
    table_bboxes: list[tuple[float, float, float, float]] = []

    # 1. Extract structured vector tables via pdfplumber
    try:
        detected_tables = plumber_page.find_tables()
    except Exception as exc:
        logger.warning("Table detection failed on page %d: %s", page_number, exc)
        detected_tables = []

    for tbl in detected_tables:
        try:
            raw_rows = tbl.extract()
        except Exception:
            continue
        md_table, _, _, dropped_prose = _table_rows_to_markdown(raw_rows)
        bbox = tuple(float(v) for v in tbl.bbox)
        # Preserve any bogus top prose row that pdfplumber accidentally swallowed
        if dropped_prose:
            elements.append(
                PageElement(
                    y0=bbox[1] - 1.0,
                    kind="text",
                    content="\n\n".join(dropped_prose),
                    page_number=page_number,
                    printed_page=printed_page,
                )
            )
        if not md_table:
            continue
        table_bboxes.append(bbox)
        elements.append(
            PageElement(
                y0=bbox[1],
                kind="table",
                content=md_table,
                page_number=page_number,
                printed_page=printed_page,
            )
        )

    # 1b. Multimodal Vision OCR fallback for large non-repeated embedded images (e.g., pasted table screenshots)
    try:
        img_infos = fitz_page.get_image_info(xrefs=True)
    except Exception:
        img_infos = []

    for info in img_infos:
        xref = info.get("xref")
        if xref and xref in repeated_xrefs:
            continue
        bbox = tuple(float(v) for v in info.get("bbox", (0, 0, 0, 0)))
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        if width < 180 or height < 65:
            continue
        if _inside_any_bbox(bbox, table_bboxes, margin=6.0):
            continue
        # Only OCR if no real vector table overlaps this region
        try:
            clip = pymupdf.Rect(*bbox).intersect(fitz_page.rect)
            if clip.is_empty:
                continue
            pix = fitz_page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(2, 2), alpha=False)
            ocr_md = _ocr_image_table_with_gemini(pix.tobytes("png"), page_number=page_number)
            if ocr_md:
                logger.info("Extracted embedded image table/text via Vision OCR on page %d (%d chars)", page_number, len(ocr_md))
                table_bboxes.append(bbox)
                elements.append(
                    PageElement(
                        y0=bbox[1],
                        kind="table" if "|" in ocr_md else "text",
                        content=ocr_md,
                        page_number=page_number,
                        printed_page=printed_page,
                    )
                )
        except Exception as exc:
            logger.warning("Image crop OCR skipped on page %d: %s", page_number, exc)

    # 2. Extract text blocks outside table bounding boxes via PyMuPDF
    page_height = fitz_page.rect.height or 1.0
    blocks = fitz_page.get_text("dict").get("blocks", [])

    for block in blocks:
        if block.get("type") != 0:
            continue

        block_lines_text: list[str] = []
        block_y0: Optional[float] = None

        for line in block.get("lines", []):
            line_bbox = tuple(float(v) for v in line["bbox"])
            if _inside_any_bbox(line_bbox, table_bboxes):
                continue

            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue

            line_text = "".join(s.get("text", "") for s in line.get("spans", []))
            line_text = _WHITESPACE_RE.sub(" ", line_text).strip()
            if not line_text or line_text in {"•", "◦", "▪", "·"}:
                continue

            # Drop standalone page numbers and repeated running headers/footers (ignoring page digits)
            norm_line = _norm_margin_text(line_text)
            in_margin = line_bbox[1] < page_height * 0.09 or line_bbox[3] > page_height * 0.91
            if in_margin and (_PAGE_NUMBER_ONLY_RE.match(line_text) or norm_line in repeated_margins):
                continue
            if _PAGE_NUMBER_ONLY_RE.match(line_text) and len(line_text) <= 10:
                continue

            # Weighted font size, bold ratio, and color ratio across spans
            total_chars = sum(len(s.get("text", "").strip()) for s in spans) or 1
            avg_size = sum(float(s.get("size", body_size)) * len(s.get("text", "").strip()) for s in spans) / total_chars
            bold_chars = sum(
                len(s.get("text", "").strip())
                for s in spans
                if (int(s.get("flags", 0)) & 16)
                or re.search(r"bold|black|heavy|semibold|demi|medi", str(s.get("font", "")).lower())
            )
            colored_chars = sum(
                len(s.get("text", "").strip())
                for s in spans
                if _is_colored_span(s)
            )
            is_bold = (bold_chars / total_chars) >= 0.65
            is_colored = (colored_chars / total_chars) >= 0.65

            if _is_heading_line(line_text, avg_size, is_bold, is_colored, body_size):
                if block_lines_text:
                    para = "\n".join(block_lines_text).strip()
                    if para:
                        elements.append(
                            PageElement(
                                y0=block_y0 if block_y0 is not None else line_bbox[1],
                                kind="text",
                                content=para,
                                page_number=page_number,
                                printed_page=printed_page,
                            )
                        )
                    block_lines_text = []
                    block_y0 = None
                elements.append(
                    PageElement(
                        y0=line_bbox[1],
                        kind="heading",
                        content=_clean_section_title(line_text),
                        page_number=page_number,
                        printed_page=printed_page,
                    )
                )
            else:
                if block_y0 is None:
                    block_y0 = line_bbox[1]
                block_lines_text.append(line_text)

        if block_lines_text:
            para = "\n".join(block_lines_text).strip()
            if para:
                elements.append(
                    PageElement(
                        y0=block_y0 if block_y0 is not None else float(block["bbox"][1]),
                        kind="text",
                        content=para,
                        page_number=page_number,
                        printed_page=printed_page,
                    )
                )

    # Sort elements top-to-bottom so text & tables preserve visual reading order
    elements.sort(key=lambda el: (round(el.y0, 1), 0 if el.kind == "heading" else (1 if el.kind == "text" else 2)))
    return elements


# ---------------------------------------------------------------------------
# Semantic Chunking
# ---------------------------------------------------------------------------

def _split_long_paragraph(text: str, chunk_size: int) -> list[str]:
    """Split a long paragraph along sentence boundaries, falling back to words."""
    if len(text) <= chunk_size:
        return [text]

    sentences = _SENTENCE_SPLIT_RE.split(text)
    pieces: list[str] = []
    current = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                pieces.append(current)
            if len(sent) <= chunk_size:
                current = sent
            else:
                # Word-level hard split fallback for extraordinarily long sentences
                words = sent.split()
                wbuf = ""
                for w in words:
                    wc = f"{wbuf} {w}".strip() if wbuf else w
                    if len(wc) <= chunk_size:
                        wbuf = wc
                    else:
                        if wbuf:
                            pieces.append(wbuf)
                        wbuf = w
                current = wbuf
    if current:
        pieces.append(current)
    return pieces


def _tail_overlap(text: str, overlap: int) -> str:
    """Return roughly the last `overlap` characters snapped to a clean word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    snippet = text[-overlap:]
    # Snap forward to first whitespace so we don't slice mid-word
    space_idx = snippet.find(" ")
    if 0 <= space_idx < len(snippet) - 20:
        snippet = snippet[space_idx + 1 :]
    return snippet.strip()


def _chunk_text_segment(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """Split a section's text into overlapping semantic chunks."""
    text = _MULTI_NL_RE.sub("\n\n", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for p in paragraphs:
        units.extend(_split_long_paragraph(p, chunk_size))

    chunks: list[str] = []
    current = ""

    for unit in units:
        sep = "\n\n" if current and len(unit) > 120 else (" " if current else "")
        candidate = f"{current}{sep}{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
                overlap_text = _tail_overlap(current, chunk_overlap)
                current = f"{overlap_text}\n{unit}".strip() if overlap_text else unit
                # Guard against overlap + unit exceeding chunk_size by too much
                if len(current) > int(chunk_size * 1.25):
                    current = unit
            else:
                chunks.append(unit.strip())
                current = ""

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if len(c.strip()) >= 15]


def _chunk_markdown_table(
    md_table: str,
    caption: str = "",
    max_size: int = config.MAX_TABLE_CHUNK_SIZE,
) -> list[str]:
    """Keep a Markdown table intact in one chunk whenever possible.
    If oversized, split by rows while repeating the header + separator row.
    """
    prefix = f"{caption.strip()}\n\n" if caption.strip() else ""
    full = f"{prefix}{md_table}".strip()
    if len(full) <= max_size:
        return [full]

    lines = [ln for ln in md_table.splitlines() if ln.strip()]
    if len(lines) <= 3:
        return [full]

    header_block = "\n".join(lines[:2])
    data_lines = lines[2:]

    chunks: list[str] = []
    buf: list[str] = []
    base_len = len(prefix) + len(header_block) + 2

    for row in data_lines:
        projected = base_len + sum(len(r) + 1 for r in buf) + len(row)
        if buf and projected > max_size:
            chunks.append(f"{prefix}{header_block}\n" + "\n".join(buf))
            buf = [row]
        else:
            buf.append(row)

    if buf:
        chunks.append(f"{prefix}{header_block}\n" + "\n".join(buf))

    return chunks


def extract_chunks_from_pdf(
    pdf_path: str | Path,
    doc_name: Optional[str] = None,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> tuple[list[ExtractedChunk], int]:
    """Extract semantic text chunks and intact Markdown table chunks from a PDF.

    Returns (chunks, total_pages).
    """
    path = Path(pdf_path)
    name = (doc_name or path.name).strip()

    chunks: list[ExtractedChunk] = []
    current_section = "General Regulations"
    text_buffer: list[str] = []
    buffer_page: int = 1
    buffer_printed_page: int = 1
    pending_caption: str = ""
    prev_page_tail: str = ""
    prev_page_num: int = 0
    prev_page_section: str = ""

    def flush_text_buffer() -> str:
        nonlocal text_buffer, pending_caption
        if not text_buffer:
            return ""
        combined = "\n\n".join(text_buffer).strip()
        # Strip stray orphan bullet markers produced by some PDF exporters
        combined = re.sub(r"(?:^|\n)\s*[•◦▪]\s*(?=\n|$)", "\n", combined)
        combined = re.sub(r"\s+•\s*$", "", combined).strip()
        text_buffer = []
        if not combined:
            return ""
        for piece in _chunk_text_segment(combined, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            chunks.append(
                ExtractedChunk(
                    doc_name=name,
                    page_number=buffer_page,
                    printed_page=buffer_printed_page,
                    section_name=current_section,
                    content=piece,
                    is_table=False,
                )
            )
        return combined

    with pymupdf.open(str(path)) as fitz_doc, pdfplumber.open(str(path)) as plumber_doc:
        total_pages = len(fitz_doc)
        body_size = _estimate_body_font_size(fitz_doc)
        repeated_margins = _detect_repeated_margin_lines(fitz_doc)
        repeated_xrefs = _detect_repeated_image_xrefs(fitz_doc)
        logger.info(
            "Parsing '%s' (%d pages, body_font=%.1fpt, repeated_margins=%d, repeated_imgs=%d)",
            name,
            total_pages,
            body_size,
            len(repeated_margins),
            len(repeated_xrefs),
        )

        for idx in range(total_pages):
            page_num = idx + 1
            printed_page = _detect_printed_page_number(fitz_doc[idx], page_num)
            elements = _extract_page_elements(
                fitz_page=fitz_doc[idx],
                plumber_page=plumber_doc.pages[idx],
                page_number=page_num,
                printed_page=printed_page,
                body_size=body_size,
                repeated_margins=repeated_margins,
                repeated_xrefs=repeated_xrefs,
            )

            # Flush across page boundary so page_number remains exact for every chunk
            if text_buffer and buffer_page != page_num:
                flush_text_buffer()
                pending_caption = ""

            page_text_emitted = False
            last_page_text = ""

            for el in elements:
                if el.kind == "heading":
                    flushed = flush_text_buffer()
                    if flushed:
                        last_page_text = flushed
                    current_section = el.content
                    pending_caption = ""
                elif el.kind == "table":
                    caption = pending_caption
                    if text_buffer:
                        last_lines = text_buffer[-1].splitlines()
                        if last_lines and _TABLE_CAPTION_RE.match(last_lines[-1]) and len(last_lines[-1]) <= 140:
                            if not caption:
                                caption = last_lines[-1].strip()
                            remaining = "\n".join(last_lines[:-1]).strip()
                            if remaining:
                                text_buffer[-1] = remaining
                            else:
                                text_buffer.pop()
                    flushed = flush_text_buffer()
                    if flushed:
                        last_page_text = flushed
                    pending_caption = ""
                    for table_piece in _chunk_markdown_table(el.content, caption=caption):
                        chunks.append(
                            ExtractedChunk(
                                doc_name=name,
                                page_number=el.page_number,
                                printed_page=printed_page,
                                section_name=current_section,
                                content=table_piece,
                                is_table=True,
                            )
                        )
                else:
                    if not text_buffer:
                        buffer_page = el.page_number
                        buffer_printed_page = printed_page
                    # Cross-page clause continuity: e.g., "Clause 3: Copying..." ending p.20 followed by "Penalty: ... Rs. 1000" on p.21
                    content_to_add = el.content
                    if not page_text_emitted and prev_page_tail and current_section == prev_page_section:
                        starts_continuation = bool(
                            re.match(r"^(?:Penalty:|Explanation:|Note:|[a-z])", content_to_add.strip())
                            or re.search(r"Clause\s+\d+:", prev_page_tail)
                        )
                        if starts_continuation:
                            content_to_add = f"[Continued from PDF Page {prev_page_num}]\n{prev_page_tail}\n\n{content_to_add}"
                    page_text_emitted = True

                    if len(el.content) <= 130 and _TABLE_CAPTION_RE.match(el.content) and "\n" not in el.content:
                        pending_caption = el.content.strip()
                    else:
                        pending_caption = ""
                    text_buffer.append(content_to_add)
                    last_page_text = el.content

            flushed = flush_text_buffer()
            if flushed:
                last_page_text = flushed

            # Save trailing snippet (~280 chars) for cross-page clause continuity
            prev_page_tail = _tail_overlap(last_page_text.strip(), 280) if last_page_text.strip() else ""
            prev_page_num = page_num
            prev_page_section = current_section

            if progress_cb:
                progress_cb(page_num, total_pages)

    return chunks, total_pages


# ---------------------------------------------------------------------------
# Full Ingestion Pipeline -> MongoDB `academic_chunks`
# ---------------------------------------------------------------------------

def ingest_pdf_to_mongodb(
    pdf_path: str | Path,
    doc_name: str,
    replace_existing: bool = True,
) -> dict[str, Any]:
    """Extract PDF text & tables, generate local embeddings, and store in MongoDB."""
    start = time.perf_counter()
    clean_name = Path(doc_name).name

    set_ingest_progress(
        active=True,
        stage="extracting",
        message=f"Extracting text & tables from {clean_name}...",
        doc_name=clean_name,
        pages_processed=0,
        total_pages=0,
        chunks_created=0,
        chunks_stored=0,
    )

    try:
        def _on_page(page_num: int, total: int) -> None:
            set_ingest_progress(
                pages_processed=page_num,
                total_pages=total,
                message=f"Extracting page {page_num} of {total}...",
            )

        chunks, total_pages = extract_chunks_from_pdf(
            pdf_path=pdf_path,
            doc_name=clean_name,
            progress_cb=_on_page,
        )

        if not chunks:
            raise ValueError(
                "No readable text or tables could be extracted from this PDF. "
                "If it is a scanned image PDF, OCR is required before ingestion."
            )

        set_ingest_progress(
            stage="embedding",
            chunks_created=len(chunks),
            message=f"Generating local embeddings for {len(chunks)} chunks ({config.EMBEDDING_MODEL_NAME})...",
        )

        # Include section name prefix in embedding input for richer semantic matching
        texts_to_embed = [
            f"Section: {c.section_name}\n{c.content}" for c in chunks
        ]
        embeddings = embed_texts(texts_to_embed)

        set_ingest_progress(
            stage="storing",
            message=f"Storing {len(chunks)} chunks into MongoDB collection '{config.MONGODB_COLLECTION}'...",
        )

        collection = get_mongo_collection()
        collection.database.client.admin.command("ping")

        # Ensure lightweight lookup indexes exist
        collection.create_index([("doc_name", ASCENDING)])
        collection.create_index([("page_number", ASCENDING)])

        deleted_count = 0
        if replace_existing:
            res = collection.delete_many({"doc_name": clean_name})
            deleted_count = res.deleted_count

        # Exact required schema:
        # { "doc_name": str, "page_number": int, "section_name": str,
        #   "content": str, "embedding": list[float], "is_table": bool }
        documents = [
            {
                "doc_name": c.doc_name,
                "page_number": int(c.page_number),
                "printed_page": int(c.printed_page) if c.printed_page is not None else int(c.page_number),
                "section_name": c.section_name,
                "content": c.content,
                "embedding": emb,
                "is_table": bool(c.is_table),
            }
            for c, emb in zip(chunks, embeddings)
        ]

        stored = 0
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            collection.insert_many(batch)
            stored += len(batch)
            set_ingest_progress(
                chunks_stored=stored,
                message=f"Stored {stored} / {len(documents)} chunks in MongoDB...",
            )

        elapsed = round(time.perf_counter() - start, 2)
        table_chunks = sum(1 for c in chunks if c.is_table)
        text_chunks = len(chunks) - table_chunks

        set_ingest_progress(
            active=False,
            stage="done",
            message=f"Ingested {len(chunks)} chunks from {total_pages} pages in {elapsed}s.",
            chunks_stored=stored,
        )

        return {
            "status": "success",
            "doc_name": clean_name,
            "total_pages": total_pages,
            "total_chunks": len(chunks),
            "table_chunks": table_chunks,
            "text_chunks": text_chunks,
            "replaced_chunks": deleted_count,
            "elapsed_seconds": elapsed,
            "collection": config.MONGODB_COLLECTION,
            "embedding_model": config.EMBEDDING_MODEL_NAME,
            "message": f"Successfully ingested {len(chunks)} chunks ({text_chunks} text, {table_chunks} table) from {total_pages} pages into MongoDB.",
        }
    except Exception as exc:
        set_ingest_progress(
            active=False,
            stage="error",
            message=str(exc),
        )
        raise


def clear_all_chunks(doc_name: Optional[str] = None) -> dict[str, Any]:
    """Delete chunks from MongoDB `academic_chunks` (all or for a specific doc)."""
    collection = get_mongo_collection()
    query = {"doc_name": doc_name} if doc_name else {}
    result = collection.delete_many(query)
    remaining = collection.count_documents({})
    return {
        "status": "success",
        "deleted_count": result.deleted_count,
        "remaining_chunks": remaining,
        "doc_name": doc_name,
        "message": (
            f"Cleared {result.deleted_count} chunks"
            + (f" for '{doc_name}'" if doc_name else " from MongoDB")
            + f". ({remaining} remaining.)"
        ),
    }
