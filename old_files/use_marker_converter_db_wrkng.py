
import os
import sys
import json
import traceback
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
from pymongo import MongoClient, UpdateOne

# Marker imports
from marker.converters.pdf import PdfConverter
from marker.converters.table import TableConverter
from marker.models import create_model_dict
from marker.config.parser import ConfigParser

# Your custom helpers
from use_marker_converter import parse_markdown_tables_with_context, extract_table_auto

# =============================================================================
# CONFIGURATION
# =============================================================================
PDF_ROOT = Path("./dont_sync/Study Reports/DN23114/Input/Source Files")
OUTPUT_ROOT = Path("./results_2")
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "document_management"
COLLECTION_NAME = "parsed_tables"

# Behavior toggles
RECURSIVE = True
CREATE_INDEXES = True
SAVE_MARKDOWN = True
PLACEHOLDER_FOR_EMPTY = True
DEBUG_MODE = False

# If you want to force Markdown (PdfConverter) to always get page markers:
FORCE_MARKDOWN_FOR_CITATIONS = False  # set True if you want consistent pagination for all PDFs


# =============================================================================
# UTILS
# =============================================================================
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

def list_pdfs(root: Path, recursive: bool = True) -> List[Path]:
    pattern = "**/*.pdf" if recursive else "*.pdf"
    return sorted(root.glob(pattern))

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def human_size(num_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if num_bytes < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PB"


# =============================================================================
# MARKER CONFIG / CONVERTER
# =============================================================================
def build_marker_config(pdf_path: Path) -> dict:
    """
    Build Marker config. paginate_output=True ensures Markdown contains page markers.
    """
    config = {
        "output_format": "json",
        "paginate_output": True,
        "disable_image_extraction": True,
    }
    name = pdf_path.name.lower()

    if FORCE_MARKDOWN_FOR_CITATIONS:
        config["output_format"] = "markdown"
    else:
        # Heuristics: use PdfConverter for mixed-content; TableConverter for table-heavy
        if "protocol" in name or "path" in name:
            config["output_format"] = "markdown"

    return config

def get_converter(pdf_path: Path, model_dict: dict) -> object:
    config = build_marker_config(pdf_path)
    cfg = ConfigParser(config)
    if config.get("output_format") == "markdown":
        # PdfConverter → produces Markdown with `{N}------------------------------------------------` page markers
        return PdfConverter(
            artifact_dict=model_dict,
            config=cfg.generate_config_dict(),
            processor_list=cfg.get_processors(),
            renderer=cfg.get_renderer(),
            llm_service=cfg.get_llm_service()
        )
    else:
        # TableConverter → structured tables (JSON), may not have page markers
        config["force_layout_block"] = "Table"
        cfg = ConfigParser(config)
        return TableConverter(
            artifact_dict=model_dict,
            config=cfg.generate_config_dict()
        )


# =============================================================================
# PAGE MARKER PARSING (Marker Markdown)
# =============================================================================
import re

PAGE_SPLIT_RE = re.compile(r"^\{(\d+)\}[-]{48}\s*$", re.MULTILINE)

def normalize_text(s: str) -> str:
    s = s or ""
    s = s.lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def split_markdown_into_pages(md: str) -> List[Tuple[int, str]]:
    """
    Splits Marker markdown into pages using `{N}------------------------------------------------`.
    Returns list of (page_index_0_based, page_text).
    """
    if not md:
        return []

    matches = list(PAGE_SPLIT_RE.finditer(md))
    if not matches:
        # No explicit markers—return a single chunk
        return [(0, md)]

    pages = []
    for i, m in enumerate(matches):
        page_idx = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        page_text = md[start:end].strip()
        pages.append((page_idx, page_text))
    return pages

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


# =============================================================================
# EXTRACTION (Marker → Tables/Markdown/Images)
# =============================================================================
def extract_all_tables_from_pdf(pdf_path: Path, output_dir: Path, converter) -> tuple:
    rendered = converter(str(pdf_path))
    markdown = getattr(rendered, "markdown", "") or ""
    saved_images = []

    # Save images if any
    images = getattr(rendered, "images", None)
    if images:
        for img_name, img_obj in images.items():
            img_path = output_dir / img_name
            try:
                if isinstance(img_obj, bytes):
                    with open(img_path, "wb") as f:
                        f.write(img_obj)
                else:
                    img_obj.save(img_path)
                saved_images.append(img_path)
            except Exception as e:
                print(f"[{pdf_path.name}] WARN: Failed to save image {img_name}: {e}")

    # Parse tables (Markdown → parse_markdown_tables_with_context; JSON → structured)
    tables = []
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
        if DEBUG_MODE:
            traceback.print_exc()

    # NEW: compute page chunks once from Markdown
    page_chunks = split_markdown_into_pages(markdown)

    return tables, markdown, saved_images, page_chunks


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main():
    if not PDF_ROOT.exists():
        print(f"ERROR: PDF_ROOT not found: {PDF_ROOT}", file=sys.stderr)
        sys.exit(1)

    ensure_dir(OUTPUT_ROOT)

    # MongoDB
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]

    # Indexes
    if CREATE_INDEXES:
        # Existing indexes (safe if already present)
        try:
            collection.drop_index("index_1")
        except Exception:
            pass
        collection.create_index([("pdf_name", 1), ("table_index", 1)], unique=True, name="uniq_pdf_table_index")
        collection.create_index([("pdf_name", 1), ("ingested_at", -1)])
        collection.create_index([("pdf_file", 1)])
        # New optional page indexes for future citations
        collection.create_index([("pdf_name", 1), ("page_start", 1)], name="pdf_page_start_1")
        collection.create_index([("pdf_name", 1), ("page_end", 1)], name="pdf_page_end_1")
        print("Indexes ensured.")

    # Marker model
    print("Initializing marker model...")
    model_dict = create_model_dict()
    print("Marker initialized.")

    pdf_files = list_pdfs(PDF_ROOT, recursive=RECURSIVE)
    if not pdf_files:
        print("No PDFs found...")
        return
    print(f"Found {len(pdf_files)} PDFs.")

    total_upserts = 0
    total_placeholders = 0
    failures = []

    for pdf_path in pdf_files:
        pdf_name = pdf_path.stem
        pdf_file = pdf_path.name
        source_path = str(pdf_path.resolve())
        pdf_output_dir = OUTPUT_ROOT / pdf_name
        ensure_dir(pdf_output_dir)

        print(f"\n Processing: {pdf_file} ")

        # IMPORTANT: create converter per file (it was missing previously)
        converter = get_converter(pdf_path, model_dict)

        try:
            tables, markdown, saved_images, page_chunks = extract_all_tables_from_pdf(pdf_path, pdf_output_dir, converter)

            ingested_at = utc_now_iso()
            stat = pdf_path.stat()
            file_size = stat.st_size
            modified_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z")

            docs_to_insert = []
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

            if docs_to_insert:
                ops = [
                    UpdateOne(
                        {"pdf_name": pdf_name, "table_index": d["table_index"]},
                        {"$set": d},
                        upsert=True
                    ) for d in docs_to_insert
                ]
                res = collection.bulk_write(ops, ordered=False)
                total_upserts += res.upserted_count + res.modified_count
                print(f"[{pdf_file}] Upserted: {res.upserted_count}, Modified: {res.modified_count}")
            else:
                if PLACEHOLDER_FOR_EMPTY:
                    placeholder = {
                        "pdf_name": pdf_name,
                        "pdf_file": pdf_file,
                        "source_path": source_path,
                        "ingested_at": ingested_at,
                        "tables_found": 0,
                        "status": "no_tables"
                    }
                    collection.update_one(
                        {"pdf_name": pdf_name, "status": "no_tables"},
                        {"$set": placeholder},
                        upsert=True
                    )
                    total_placeholders += 1
                    print(f"[{pdf_file}] No tables detected. Inserted placeholder.")

            if SAVE_MARKDOWN and markdown:
                md_path = pdf_output_dir / f"{pdf_name}.md"
                with open(md_path, "w", encoding="utf-8") as f:
                    f.write(markdown)
                print(f"[{pdf_file}] Markdown saved -> {md_path}")

        except Exception as e:
            failures.append({"pdf": pdf_file, "error": str(e)})
            print(f"[{pdf_file}] ERROR: {e}")
            if DEBUG_MODE:
                traceback.print_exc()

    print("\n Summary ")
    print(f"Total PDFs processed: {len(pdf_files)}")
    print(f"Total upserts: {total_upserts}")
    print(f"Total placeholders: {total_placeholders}")
    if failures:
        print(f"Failures: {json.dumps(failures, indent=2)}")

if __name__ == "__main__":
    main()
