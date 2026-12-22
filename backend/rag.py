"""RAG retrieval (NumPy cosine similarity + lightweight keyword boost over MongoDB)
and strictly grounded LLM generation (Gemini 2.5 Flash via google-genai, modular for Groq).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Optional

import httpx
import numpy as np

from backend import config
from backend.ingest import embed_query, get_mongo_collection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strict Grounding System Prompt
# ---------------------------------------------------------------------------

STRICT_SYSTEM_PROMPT = f"""You are the KLH Academic Rules Assistant. Your sole task is to answer questions about the university's academic regulations using ONLY the retrieved context passages provided by the user.

STRICT RULES (NO EXCEPTIONS):
1. Answer strictly and exclusively using the provided context passages.
2. Do NOT use external knowledge, prior training knowledge, or make assumptions/extrapolations beyond what is explicitly stated in the context.
3. Always cite the **Section Name** and **Page Number** for every fact, rule, number, threshold, or condition in your answer:
   - If the source header provides both PDF Page and Printed Page and they differ, use: (Section: <section_name>, PDF Page <page_number>, Printed Page <printed_page>).
   - Otherwise use: (Section: <section_name>, Page <page_number>).
4. Carefully match each rule, clause number, and penalty to its OWN exact label (for example, NEVER assign Clause 2's penalty to Clause 3).
5. If a question asks whether a specific value meets a stated threshold (e.g., 78% vs 85% minimum with up to 10% condonation), give a clear Yes/No conclusion and show the exact simple subtraction/comparison from the stated rule, citing the source.
6. If the answer spans a Markdown table in the context, preserve exact figures, grades, grade points, percentages, and credit limits accurately.
7. For multi-part questions, if the context answers one part but genuinely lacks another part, answer the supported part completely with citations and explicitly state which part is not available in the provided document.
8. If the provided context does NOT contain enough information to answer ANY part of the question, reply with this EXACT sentence and nothing else:
{config.NOT_AVAILABLE_MESSAGE}"""


# ---------------------------------------------------------------------------
# Lightweight Keyword / Exact-Term Boost Scoring
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "get", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "may", "me", "much", "many", "must", "my", "no", "not",
    "of", "on", "or", "our", "out", "per", "should", "so", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "under",
    "was", "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your", "student", "students", "university", "klh", "rule",
    "rules", "regulation", "regulations", "policy", "document", "explain", "tell",
    "give", "list", "describe", "maximum", "minimum", "allowed", "required",
}

_EXACT_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?(?:\s*-\s*\d+(?:\.\d+)?%?)?\b|\b\d+%\b")
_QUOTED_RE = re.compile(r'["\']([^"\']{2,60})["\']')
_WORD_RE = re.compile(r"[a-zA-Z0-9%+\-]+")


def _normalize_spelling(text: str) -> str:
    """Normalize British/US spelling variants so keyword matching never misses exact rules."""
    out = (text or "").lower()
    replacements = {
        "unauthorised": "unauthorized",
        "authorised": "authorized",
        "honours": "honors",
        "counselling": "counseling",
        "programme": "program",
        "favour": "favor",
        "re-evaluation": "revaluation",
        "sem-end": "semester-end",
        "sem-in": "semester-in",
        "organisation": "organization",
        "canceled": "cancelled",
    }
    for src, dst in replacements.items():
        if src in out:
            out = out.replace(src, dst)
    return out


def _extract_query_signals(query: str) -> tuple[list[str], list[str], list[str]]:
    """Extract (exact_numbers, phrases, keywords) from the user query."""
    q_lower = _normalize_spelling(query)

    # Exact percentages & numbers (e.g., "78%", "75%", "3.0", "160")
    exact_numbers: list[str] = []
    for match in re.findall(r"\d+(?:\.\d+)?%?", q_lower):
        # Ignore bare single digits unless paired with % (e.g., "10" or "78%" are useful)
        if len(match) >= 2 or match.endswith("%"):
            if match not in exact_numbers:
                exact_numbers.append(match)

    # Explicit quoted phrases + high-value multi-word academic phrases
    phrases: list[str] = [p.strip().lower() for p in _QUOTED_RE.findall(query) if p.strip()]

    domain_phrases = [
        "double major",
        "minor degree",
        "minor program",
        "credit transfer",
        "grade point",
        "attendance shortage",
        "medical leave",
        "condonation",
        "detention",
        "supplementary exam",
        "re-evaluation",
        "revaluation",
        "betterment",
        "improvement exam",
        "impersonation",
        "malpractice",
        "academic dishonesty",
        "plagiarism",
        "course withdrawal",
        "drop course",
        "summer term",
        "backlogs",
        "honours",
        "honors",
        "pass percentage",
        "end semester",
        "in semester",
        "internal assessment",
        "external exam",
        "grading scale",
        "grading system",
        "letter grade",
        "sgpa",
        "cgpa",
        "debarred",
        "expelled",
        "rusticated",
        "project work",
        "internship",
        "migration",
        "re-admission",
        "readmission",
    ]
    for dp in domain_phrases:
        if dp in q_lower and dp not in phrases:
            phrases.append(dp)

    # Individual meaningful tokens
    raw_tokens = [tok.strip("-").lower() for tok in _WORD_RE.findall(q_lower)]
    keywords: list[str] = []
    for tok in raw_tokens:
        if not tok or tok in _STOPWORDS:
            continue
        if len(tok) < 3 and tok not in {"o", "f", "s", "a+", "b+", "c+", "d+"}:
            continue
        if tok not in keywords:
            keywords.append(tok)

    # Also capture consecutive keyword bigrams from the query
    for i in range(len(keywords) - 1):
        bg = f"{keywords[i]} {keywords[i + 1]}"
        if bg not in phrases:
            phrases.append(bg)

    return exact_numbers, phrases, keywords


def _compute_keyword_boost(
    query_signals: tuple[list[str], list[str], list[str]],
    section_name: str,
    content: str,
    is_table: bool,
    idf_map: Optional[dict[str, float]] = None,
) -> tuple[float, list[str]]:
    """Compute a transparent, IDF-aware capped additive boost for exact terms/numbers."""
    exact_numbers, phrases, keywords = query_signals
    sec_lower = _normalize_spelling(section_name)
    content_lower = _normalize_spelling(content)
    combined = f"{sec_lower}\n{content_lower}"

    boost = 0.0
    matched_terms: list[str] = []

    # 1. Exact numbers / percentages (e.g., "78%", "75%", "72%")
    for num in exact_numbers:
        pattern = re.escape(num)
        if not num.endswith("%"):
            pattern = rf"(?<!\d){pattern}(?!\d)"
        if re.search(pattern, combined):
            boost += 0.11 if num.endswith("%") else 0.05
            matched_terms.append(num)
        elif num.endswith("%"):
            bare = num[:-1]
            if re.search(rf"(?<!\d){re.escape(bare)}(?:\s*%|\s+percent)", combined):
                boost += 0.09
                matched_terms.append(num)

    # 2. Exact phrase matches (e.g., "double major", "first class", "absolute grading")
    for phrase in phrases:
        phrase_norm = _normalize_spelling(phrase)
        phrase_tokens = [t for t in _WORD_RE.findall(phrase_norm) if t]
        # Downweight generic phrases using average IDF when available
        if idf_map and phrase_tokens:
            avg_idf = sum(idf_map.get(t, 1.0) for t in phrase_tokens) / len(phrase_tokens)
            weight = min(1.35, max(0.35, avg_idf / 2.2))
        else:
            weight = 1.0
        if phrase_norm in sec_lower:
            boost += 0.11 * weight
            matched_terms.append(phrase_norm)
        elif phrase_norm in content_lower:
            boost += 0.065 * weight
            matched_terms.append(phrase_norm)

    # 3. IDF-weighted keyword overlap & section-name boost
    if keywords:
        total_weight = sum(idf_map.get(kw, 1.0) for kw in keywords) if idf_map else float(len(keywords))
        matched_weight = 0.0
        for kw in keywords:
            w = idf_map.get(kw, 1.0) if idf_map else 1.0
            pat = rf"\b{re.escape(kw)}\b" if re.match(r"^[a-z0-9]+$", kw) else re.escape(kw)
            in_sec = bool(re.search(pat, sec_lower))
            in_content = bool(re.search(pat, content_lower))
            if in_sec:
                boost += 0.06 * min(1.8, w / 1.8)
                matched_weight += w
                if kw not in matched_terms:
                    matched_terms.append(kw)
            elif in_content:
                # Extra boost for rare, highly discriminative terms (e.g., "betterment", "impersonation")
                if idf_map and w >= 3.2:
                    boost += 0.09
                matched_weight += w
                if kw not in matched_terms:
                    matched_terms.append(kw)
        if total_weight > 0:
            boost += 0.11 * (matched_weight / total_weight)

    # Slight boost for structured table chunks on grading/numeric/weightage queries
    if is_table and any(
        w in keywords for w in ("grade", "grades", "grading", "scale", "table", "weightage", "credits", "credit", "split", "marks", "evaluation", "cgpa", "sgpa", "letter", "point")
    ):
        boost += 0.04

    # Cap total boost so dense semantic similarity remains primary
    return round(min(0.45, boost), 4), matched_terms[:8]


# ---------------------------------------------------------------------------
# Retrieval from MongoDB via NumPy Cosine Similarity
# ---------------------------------------------------------------------------

# Lightweight in-process retrieval cache (speeds up warm Vercel & local requests)
_cache_lock = threading.Lock()
_retrieval_cache: dict[str, tuple[float, list[dict[str, Any]], np.ndarray]] = {}
_CACHE_TTL_SECONDS = 30.0


def invalidate_retrieval_cache() -> None:
    """Clear the cached chunk/embedding matrix (call after upload or clear)."""
    with _cache_lock:
        _retrieval_cache.clear()


def _load_chunks_and_matrix(
    doc_name: Optional[str],
    expected_dim: int,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Fetch chunks from MongoDB (with short TTL cache) and build normalized matrix."""
    cache_key = f"{(doc_name or '').strip()}|{expected_dim}"
    now = time.monotonic()

    with _cache_lock:
        entry = _retrieval_cache.get(cache_key)
        if entry and (now - entry[0]) < _CACHE_TTL_SECONDS:
            return entry[1], entry[2]

    collection = get_mongo_collection()
    mongo_filter: dict[str, Any] = {}
    if doc_name and doc_name.strip():
        mongo_filter["doc_name"] = doc_name.strip()

    docs = list(
        collection.find(
            mongo_filter,
            {
                "_id": 0,
                "doc_name": 1,
                "page_number": 1,
                "printed_page": 1,
                "section_name": 1,
                "content": 1,
                "embedding": 1,
                "is_table": 1,
            },
        )
    )

    valid_docs: list[dict[str, Any]] = []
    emb_list: list[list[float]] = []
    for d in docs:
        emb = d.get("embedding")
        if isinstance(emb, list) and len(emb) == expected_dim:
            # Strip raw embedding from cached metadata dict to save memory
            doc_meta = {k: v for k, v in d.items() if k != "embedding"}
            valid_docs.append(doc_meta)
            emb_list.append(emb)

    if not valid_docs:
        return [], np.empty((0, expected_dim), dtype=np.float32)

    matrix = np.asarray(emb_list, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-12, norms)
    norm_matrix = (matrix / norms).astype(np.float32)

    with _cache_lock:
        _retrieval_cache[cache_key] = (now, valid_docs, norm_matrix)

    return valid_docs, norm_matrix


def retrieve_top_chunks(
    query: str,
    top_k: int = config.TOP_K,
    doc_name: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve the top-k most relevant chunks from MongoDB using NumPy cosine
    similarity plus a lightweight keyword/exact-number boost.
    """
    q_vec = embed_query(query)
    expected_dim = len(q_vec)

    valid_docs, norm_matrix = _load_chunks_and_matrix(doc_name=doc_name, expected_dim=expected_dim)
    if not valid_docs:
        return []

    q_norm = np.linalg.norm(q_vec)
    norm_q = q_vec / (q_norm if q_norm > 0 else 1e-12)

    semantic_scores = norm_matrix @ norm_q
    query_signals = _extract_query_signals(query)

    # Compute lightweight IDF weights across stored chunks so rare exact terms
    # (e.g. "betterment", "impersonation") decisively outrank common words ("degree", "course").
    import math
    n_docs = len(valid_docs)
    idf_map: dict[str, float] = {}
    _, _, q_keywords = query_signals
    if q_keywords and n_docs > 0:
        norm_texts = [
            _normalize_spelling(f"{d.get('section_name', '')} {d.get('content', '')}")
            for d in valid_docs
        ]
        for kw in q_keywords:
            df = sum(1 for txt in norm_texts if kw in txt)
            idf_map[kw] = math.log((n_docs + 1) / (df + 1)) + 1.0

    scored: list[dict[str, Any]] = []
    for doc, sem_score in zip(valid_docs, semantic_scores):
        sem = float(sem_score)
        kw_boost, matched_terms = _compute_keyword_boost(
            query_signals=query_signals,
            section_name=doc.get("section_name", ""),
            content=doc.get("content", ""),
            is_table=bool(doc.get("is_table", False)),
            idf_map=idf_map,
        )
        combined = sem + kw_boost
        p_num = int(doc.get("page_number", 0))
        printed_p = int(doc["printed_page"]) if doc.get("printed_page") is not None else p_num
        scored.append(
            {
                "doc_name": doc.get("doc_name", ""),
                "page_number": p_num,
                "printed_page": printed_p,
                "section_name": doc.get("section_name", "General Regulations"),
                "content": doc.get("content", ""),
                "is_table": bool(doc.get("is_table", False)),
                "semantic_score": round(sem, 4),
                "keyword_boost": round(kw_boost, 4),
                "score": round(combined, 4),
                "matched_terms": matched_terms,
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def format_context_for_llm(chunks: list[dict[str, Any]]) -> str:
    """Format ONLY retrieved chunks with explicit Section Name and Page Number headers."""
    blocks: list[str] = []
    for i, ch in enumerate(chunks, start=1):
        chunk_type = "TABLE" if ch.get("is_table") else "TEXT"
        pdf_page = ch["page_number"]
        printed_page = ch.get("printed_page")
        page_label = (
            f"PDF Page: {pdf_page} | Printed Page: {printed_page}"
            if printed_page and printed_page != pdf_page
            else f"Page: {pdf_page}"
        )
        header = (
            f"[Source {i} | Type: {chunk_type} | Document: {ch['doc_name']} "
            f"| Section: {ch['section_name']} | {page_label}]"
        )
        blocks.append(f"{header}\n{ch['content']}")
    return "\n\n---\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Modular LLM Generation (Gemini 2.5 Flash default; Groq swappable)
# ---------------------------------------------------------------------------

def _generate_with_gemini(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Call Google Gemini via the official google-genai SDK with transient retry."""
    if not config.GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Add it to your .env file and restart the server."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    last_err: Optional[Exception] = None

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.0,
                    top_p=0.9,
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                return config.NOT_AVAILABLE_MESSAGE, config.GEMINI_MODEL
            return text, config.GEMINI_MODEL
        except Exception as exc:
            last_err = exc
            err_msg = str(exc)
            if any(code in err_msg for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500")):
                wait_s = 1.5 * (attempt + 1)
                logger.warning("Gemini generate transient error (attempt %d/3); retrying in %.1fs: %s", attempt + 1, wait_s, err_msg[:160])
                time.sleep(wait_s)
                continue
            raise

    raise last_err  # type: ignore[misc]


def _generate_with_groq(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Optional modular swap for Groq via OpenAI-compatible HTTP endpoint."""
    if not config.GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is not configured. Add it to your .env file or switch LLM_PROVIDER=gemini."
        )

    payload = {
        "model": config.GROQ_MODEL,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    text = data["choices"][0]["message"]["content"].strip()
    return (text or config.NOT_AVAILABLE_MESSAGE), config.GROQ_MODEL


def generate_grounded_answer(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Dispatch to the configured LLM provider (modular for Gemini <-> Groq)."""
    provider = config.LLM_PROVIDER
    if provider == "groq":
        return _generate_with_groq(system_prompt, user_prompt)
    return _generate_with_gemini(system_prompt, user_prompt)


# ---------------------------------------------------------------------------
# End-to-End RAG Query Pipeline
# ---------------------------------------------------------------------------

def answer_question(
    question: str,
    doc_name: Optional[str] = None,
    top_k: int = config.TOP_K,
) -> dict[str, Any]:
    """Embed question, retrieve top-k chunks from MongoDB, and generate a strictly
    grounded answer citing Section Name and Page Number for every fact.
    """
    start = time.perf_counter()
    clean_q = question.strip()
    if not clean_q:
        raise ValueError("Question cannot be empty.")

    retrieval_start = time.perf_counter()
    sources = retrieve_top_chunks(query=clean_q, top_k=top_k, doc_name=doc_name)
    retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 1)

    if not sources:
        return {
            "answer": config.NOT_AVAILABLE_MESSAGE,
            "sources": [],
            "model": config.GROQ_MODEL if config.LLM_PROVIDER == "groq" else config.GEMINI_MODEL,
            "provider": config.LLM_PROVIDER,
            "grounded": False,
            "retrieval_ms": retrieval_ms,
            "generation_ms": 0.0,
            "total_ms": round((time.perf_counter() - start) * 1000, 1),
            "note": "No chunks are currently stored in MongoDB. Upload and ingest a PDF first.",
        }

    context_block = format_context_for_llm(sources)
    user_prompt = (
        "CONTEXT PASSAGES:\n"
        f"{context_block}\n\n"
        f"USER QUESTION:\n{clean_q}\n\n"
        "Remember: Answer strictly from the context passages above, cite Section Name and Page Number for every fact, "
        f'and if the answer is not in the context reply exactly: "{config.NOT_AVAILABLE_MESSAGE}"'
    )

    gen_start = time.perf_counter()
    answer_text, model_used = generate_grounded_answer(
        system_prompt=STRICT_SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )
    gen_ms = round((time.perf_counter() - gen_start) * 1000, 1)

    is_not_found = answer_text.strip().rstrip(".") == config.NOT_AVAILABLE_MESSAGE.rstrip(".")
    if is_not_found:
        answer_text = config.NOT_AVAILABLE_MESSAGE

    return {
        "answer": answer_text,
        "sources": sources,
        "model": model_used,
        "provider": config.LLM_PROVIDER,
        "grounded": not is_not_found,
        "retrieval_ms": retrieval_ms,
        "generation_ms": gen_ms,
        "total_ms": round((time.perf_counter() - start) * 1000, 1),
    }
