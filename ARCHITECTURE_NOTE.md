# Architecture Note — KLH Academic Rules Assistant (Problem 1)

## 1. System Pipeline

```text
PDF Upload ──► pdfplumber (Tables → GFM Markdown) + PyMuPDF (Text & Headings)
           ──► Section/Page-Aware Semantic Chunking (~800 chars, 150 overlap; tables intact)
           ──► Gemini Embedding API (gemini-embedding-001, 768-d, L2-normalized)
           ──► MongoDB `RAG_app` ({doc_name, page_number, printed_page, section_name, content, embedding, is_table})

User Query ──► Gemini Query Embedding (gemini-embedding-001, task_type=RETRIEVAL_QUERY)
           ──► NumPy Cosine Similarity + Exact-Term/Number Keyword Boost (Top-6)
           ──► Strict Grounding Prompt + Gemini 2.5 Flash (temperature=0.0)
           ──► Cited Answer + Collapsible Source Evidence Panel
```

## 2. Table Extraction & Hybrid PDF Parsing

Academic regulations rely heavily on structured tables (grading scales, credit limits, internal/external evaluation splits, malpractice penalties). Standard plain-text extraction scrambles column alignment, breaking downstream retrieval and LLM reasoning.

To prevent this, `backend/ingest.py` pairs **two complementary parsers** per page:
1. **`pdfplumber.find_tables()`** locates bordered tables, rejects low-density/single-column false positives, escapes embedded pipes, and serializes rows into clean **GitHub-Flavored Markdown tables**.
2. **`PyMuPDF` (`pymupdf`)** extracts text blocks with font size and bold metadata while **excluding any lines whose centers fall inside detected table bounding boxes**, eliminating duplicate garbled table text.
3. All elements (headings, paragraphs, tables) are sorted top-to-bottom by vertical coordinate (`y0`) to preserve visual reading order. Running headers/footers repeated across ≥45% of pages and standalone margin page numbers are stripped automatically.

## 3. Section Detection & Chunking Strategy

- **Adaptive Heading Detection:** A first pass computes the document's dominant body font size. Lines significantly larger, bold and title-like, or matching regulation numbering patterns (`SECTION`, `CHAPTER`, `ANNEXURE`, `1.2.3 ...`) update `current_section`, which carries forward across pages until the next heading appears.
- **Overlapping Text Chunks (`CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 150`):** Text buffers flush on section changes, page boundaries (keeping `page_number` exact for every chunk), and before/after tables. Long sections split on paragraph → sentence → word boundaries with ~150-character word-aligned tail overlap to avoid severing rules mid-clause.
- **Intact Table Chunks (`is_table: true`):** Tables remain whole inside dedicated chunks (up to 2,400 chars) so grading scales and evaluation splits are never split mid-row. Trailing captions (e.g., `Table 3.1: Grading System`) are attached above the table. Oversized tables split by rows while repeating the Markdown header + separator row in every chunk.
- **Lightweight Serverless Embeddings (`gemini-embedding-001`, 768-d):** Each chunk is embedded as `"Section: <section_name>\n<content>"` using `gemini-embedding-001` (`task_type="RETRIEVAL_DOCUMENT"`, L2-normalized). Removing `torch` and `transformers` keeps the deployment bundle under Vercel's 250 MB serverless limit with fast cold starts and zero GPU/RAM overhead.

## 4. MongoDB Storage & Hybrid Retrieval

Chunks are stored in `academic_chunks` with the exact schema `{ doc_name, page_number, section_name, content, embedding, is_table }`.

- **Index-Free Vector Search:** At query time, stored embeddings are retrieved from MongoDB and scored with **NumPy matrix-vector cosine similarity** (safe L2 normalization handles any externally inserted vectors). This works out-of-the-box on any MongoDB Atlas cluster or local instance with zero manual Atlas Search index setup.
- **Exact-Term / Number Keyword Boost (capped at `+0.32`):** Dense embeddings alone can blur exact thresholds (e.g., `"78%"` vs `"75%"`) or rare regulatory terms (`"betterment"`, `"Double Major"`, `"impersonation"`). Our hybrid ranker adds transparent, bounded boosts for:
  - Exact percentages/numbers (`+0.10` for exact `%`, `+0.05` for numbers)
  - Exact quoted/academic phrases and query bigrams (`+0.10` in `section_name`, `+0.06` in `content`)
  - Keyword overlap ratio + `section_name` bonus + subtle table boost for grading/credit/split queries
- The **top 6** chunks are passed to the LLM and displayed transparently in the UI's collapsible *Retrieved Sources (MongoDB)* panel with semantic score, boost, and matched terms.

## 5. Strict Grounding & Anti-Hallucination Prompt Design

Only the top 6 retrieved passages — each explicitly tagged with `Type`, `Document`, `Section`, and `Page` — are sent to **Gemini 2.5 Flash** (`google-genai`, `temperature=0.0`). The system prompt enforces:
1. Exclusive reliance on retrieved context passages (zero external knowledge or assumptions).
2. Mandatory inline citation `(Section: <section_name>, Page <page_number>)` for every fact, threshold, or condition.
3. Exact preservation of figures and table values.
4. Exact refusal fallback when evidence is missing: *"The requested information is not available in the provided document."*

The LLM layer is abstracted behind `generate_grounded_answer()` in `backend/rag.py`, allowing a zero-code environment toggle (`LLM_PROVIDER=groq`) if an alternate provider is needed during judging.
