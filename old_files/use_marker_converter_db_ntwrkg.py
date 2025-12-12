
# document_pipeline/main.py
import sys
from pathlib import Path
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

def process_pdf(pdf_path: Path, db):
    pdf_name = pdf_path.stem
    pdf_file = pdf_path.name
    source_path = str(pdf_path.resolve())
    pdf_output_dir = cfg.OUTPUT_ROOT / pdf_name
    ensure_dir(pdf_output_dir)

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

    # --- Page chunks ---
    page_chunks = split_markdown_into_pages(markdown)

    # Build tables_by_page index (if you computed page_start/page_end per table)
    tables_by_page = {}
    for t in tables:
        pstart = t.get("page_start")
        pend = t.get("page_end", pstart)
        for p in range(pstart or 0, (pend or pstart) + 1):
            tables_by_page.setdefault(p, []).append({"table_index": t.get("table_index", 0)})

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

    # --- Upserts ---
    if tables:
        upsert_tables(db, cfg.TABLES_COLLECTION, tables)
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