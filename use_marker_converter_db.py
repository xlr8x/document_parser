
# document_pipeline/main.py
import sys, traceback, re
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
import config as cfg
from logging_utils import setup_logging
from marker_converter import get_converter, split_markdown_into_pages
from text_chunking import split_text_into_chunks, make_chunk_id
from text_embeddings import embed_texts
from store_mongodb import (
    get_db, ensure_table_indexes, ensure_text_indexes, ensure_vector_search_index,
    upsert_tables, upsert_text_chunks
)
from store_chromadb import get_chroma_collection, upsert_text_chunks_chroma
from use_marker_converter import parse_markdown_tables_with_context, extract_table_auto

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def list_pdfs(root: Path, recursive: bool = True):
    pattern = "**/*.pdf" if recursive else "*.pdf"
    return sorted(root.glob(pattern))

def human_size(num_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if num_bytes < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PB"

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

def normalize_text(s: str) -> str:
    s = s or ""
    s = s.lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def build_table_signature(table: Dict[str, Any]) -> str:
    """
    Construct a compact signature to find the table within a page block:
      1) title
      2) first 2 distinct headers
      3) first row text
    """
    title = normalize_text(table.get("title", ""))
    if title:
        return title[:300]

    headers = []
    for c in table.get("cells", []):
        h = c.get("header", "")
        if h:
            h_norm = normalize_text(h)
            if h_norm:
                headers.append(h_norm)
    if headers:
        uniq = []
        for h in headers:
            if h not in uniq:
                uniq.append(h)
            if len(uniq) >= 2:
                break
        return " ".join(uniq)[:300]

    row0 = [normalize_text(c.get("text", "")) for c in table.get("cells", []) if c.get("row", 0) == 0]
    if row0:
        return " ".join(row0)[:300]

    return ""  # last resort

def find_page_for_signature(signature: str, page_chunks: List[Tuple[int, str]]) -> Tuple[Optional[int], Optional[int], float]:
    """
    Returns (page_start_1_based, page_end_1_based, confidence) using only Marker Markdown page chunks.
    If signature appears in multiple chunks, we span start..end.
    """
    if not signature or not page_chunks:
        return None, None, 0.0

    sig_norm = normalize_text(signature)
    hits = []

    # Try exact-contains first
    for (pidx, ptxt) in page_chunks:
        if sig_norm in normalize_text(ptxt):
            hits.append(pidx)

    if hits:
        start = min(hits) + 1  # 1-based
        end = max(hits) + 1
        return start, end, 0.9 if len(hits) > 1 else 0.85

    # Fallback: token-based matching (light fuzzy)
    tokens = [t for t in re.split(r"\W+", sig_norm) if len(t) > 3]
    if not tokens:
        return None, None, 0.0

    hits = []
    for (pidx, ptxt) in page_chunks:
        norm = normalize_text(ptxt)
        count = sum(1 for t in tokens if t in norm)
        if count >= max(2, len(tokens) // 3):
            hits.append(pidx)

    if not hits:
        return None, None, 0.2

    start = min(hits) + 1
    end = max(hits) + 1
    return start, end, 0.5


def process_pdf(pdf_path: Path, db):
    pdf_name = pdf_path.stem
    pdf_file = pdf_path.name
    source_path = str(pdf_path.resolve())
    pdf_output_dir = cfg.OUTPUT_ROOT / pdf_name
    ensure_dir(pdf_output_dir)
    failures = []
    total_placeholders = 0
    docs_to_insert = []    

    # --- Marker render ---
    converter = get_converter(pdf_path, force_markdown=cfg.FORCE_MARKDOWN_FOR_CITATIONS)
    rendered = converter(str(pdf_path))
    markdown = getattr(rendered, "markdown", "") or ""
    saved_images = []
    images = getattr(rendered, "images", None)
    if images:
        for img_name, img_obj in images.items():
            img_path = pdf_output_dir / img_name
            try:
                if isinstance(img_obj, bytes):
                    img_path.write_bytes(img_obj)
                else:
                    img_obj.save(img_path)
                saved_images.append(str(img_path))
            except Exception as e:
                print(f"[{pdf_file}] WARN: Failed to save image {img_name}: {e}")

    # --- Tables (you already have this logic; call your existing parser here) ---
    # tables = parse_markdown_tables_with_context(markdown) -> ... then normalized dicts
    tables = []  # plug in your own extraction; keeping empty here for brevity
    try:
        if hasattr(rendered, "markdown") and rendered.markdown:
            markdown_tables = parse_markdown_tables_with_context(rendered.markdown) or []
            for t_idx, t in enumerate(markdown_tables):
                title = t.get("title", "") if isinstance(t, dict) else ""
                table_info = extract_table_auto(t, table_index=len(tables), source="markdown", title=title)
                tables.append(table_info)
        elif hasattr(rendered, "tables"):
            for idx, t in enumerate(rendered.tables):
                t["source"] = "json"
                t["title"] = t.get("title", "")
                tables.append(t)
    except Exception as e:
        print(f"[{pdf_path.name}] ERROR parsing tables: {e}")
        if cfg.DEBUG_MODE:
            traceback.print_exc()    

    # --- Page chunks ---
    page_chunks = split_markdown_into_pages(markdown)

    try:
            ingested_at = utc_now_iso()
            stat = pdf_path.stat()
            file_size = stat.st_size
            modified_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z")


            for idx, table in enumerate(tables):
                signature = build_table_signature(table)

                # Use only Marker’s page markers; no PyPDF2 fallback
                if page_chunks:
                    page_start, page_end, confidence = find_page_for_signature(signature, page_chunks)
                    page_method = "marker-markdown"
                else:
                    # No markers available → leave empty
                    page_start, page_end, confidence = None, None, 0.0
                    page_method = "no-markdown-markers"

                cleaned = dict(table)
                cleaned.pop("index", None)
                cleaned.pop("_id", None)

                doc = {
                    **cleaned,
                    "pdf_name": pdf_name,
                    "pdf_file": pdf_file,
                    "source_path": source_path,
                    "ingested_at": ingested_at,
                    "table_index": idx,
                    "file_size_bytes": file_size,
                    "modified_at": modified_at,
                    "images_saved": [str(p) for p in saved_images],
                    # Page grounding (from Marker Markdown only)
                    "page_start": page_start,
                    "page_end": page_end if page_end is not None else page_start,
                    "page_confidence": confidence,
                    "page_evidence": {
                        "signature": (signature or "")[:300],
                        "method": page_method,
                    },
                }

                # Optional: store a short preview of the page text (audit/debug)
                if page_chunks and page_start is not None:
                    pidx0 = page_start - 1
                    preview = next((txt for (idx_pg, txt) in page_chunks if idx_pg == pidx0), "")
                    if preview:
                        doc["page_evidence"]["page_text_preview"] = preview[:1000]

                docs_to_insert.append(doc)
    # --- Upserts tables ---
            if docs_to_insert:
                upsert_tables(db, cfg.TABLES_COLLECTION, docs_to_insert)
            else:
                if cfg.PLACEHOLDER_FOR_EMPTY:
                    placeholder = {
                        "pdf_name": pdf_name,
                        "pdf_file": pdf_file,
                        "source_path": source_path,
                        "ingested_at": ingested_at,
                        "tables_found": 0,
                        "status": "no_tables"
                    }
                    upsert_tables(db, cfg.TABLES_COLLECTION, placeholder)
                    total_placeholders += 1
                    print(f"[{pdf_file}] No tables detected. Inserted placeholder.")

            if cfg.SAVE_MARKDOWN and markdown:
                md_path = pdf_output_dir / f"{pdf_name}.md"
                with open(md_path, "w", encoding="utf-8") as f:
                    f.write(markdown)
                print(f"[{pdf_file}] Markdown saved -> {md_path}")

    except Exception as e:
            failures.append({"pdf": pdf_file, "error": str(e)})
            print(f"[{pdf_file}] ERROR: {e}")
            if cfg.DEBUG_MODE:
                traceback.print_exc()

    # Build tables_by_page index from docs_to_insert
    tables_by_page = {}
    for doc in docs_to_insert:
        pstart = doc.get("page_start")
        pend = doc.get("page_end") or pstart
        if pstart is None:
            continue
        for p in range(pstart, (pend or pstart) + 1):
            tables_by_page.setdefault(p, []).append({"table_index": doc.get("table_index", 0)})


    # --- Text chunks & embeddings ---
    text_docs = []
    if markdown and page_chunks:
        for (page_idx0, page_text) in page_chunks:
            page_num = page_idx0 + 1
            chunks = split_text_into_chunks(page_text, cfg.TEXT_CHUNK_MIN_CHARS, cfg.TEXT_CHUNK_MAX_CHARS)
            if not chunks:
                continue
            embeddings = embed_texts(chunks, cfg.EMBEDDING_MODEL_NAME)
            table_refs = tables_by_page.get(page_num, [])
            for i, (txt, emb) in enumerate(zip(chunks, embeddings)):
                text_docs.append({
                    "_id": make_chunk_id(pdf_name, page_num, i),
                    "pdf_id": pdf_name,
                    "pdf_name": pdf_name,
                    "pdf_file": pdf_file,
                    "page_number": page_num,
                    "text": txt,
                    "embedding": emb,
                    "tables_on_page": table_refs,
                    "model": cfg.EMBEDDING_MODEL_NAME,
                    "source_path": source_path,
                })

    # --- Upserts text ---
    if text_docs:
        upsert_text_chunks(db, cfg.TEXT_COLLECTION, text_docs)
        chroma_coll = get_chroma_collection(cfg.CHROMA_PERSIST_DIR, cfg.CHROMA_COLLECTION)
        upsert_text_chunks_chroma(chroma_coll, text_docs)

def main():
    setup_logging(cfg.DEBUG_MODE)
    if not cfg.PDF_ROOT.exists():
        print(f"ERROR: PDF_ROOT not found: {cfg.PDF_ROOT}", file=sys.stderr)
        sys.exit(1)
    ensure_dir(cfg.OUTPUT_ROOT)
    db = get_db(cfg.MONGO_URI, cfg.DB_NAME)

    # Ensure indexes
    ensure_table_indexes(db, cfg.TABLES_COLLECTION)
    ensure_text_indexes(db, cfg.TEXT_COLLECTION)
    ensure_vector_search_index(db, cfg.TEXT_COLLECTION, cfg.ATLAS_INDEX_NAME, num_dims=384)

    pdfs = list_pdfs(cfg.PDF_ROOT, recursive=cfg.RECURSIVE)
    if not pdfs:
        print("No PDFs found.")
        return
    print(f"Found {len(pdfs)} PDFs.")

    for pdf in pdfs:
        print(f"\nProcessing: {pdf.name}")
        process_pdf(pdf, db)

if __name__ == "__main__":
    main()