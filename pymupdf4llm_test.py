# import pymupdf4llm
# import config as cfg
# md_text = pymupdf4llm.to_markdown(cfg.SAMPLE_PDF)

# import pathlib
# pathlib.Path("./output/sample5_output.md").write_bytes(md_text.encode())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Single-file pipeline: PDF -> Markdown (PyMuPDF4LLM with layout) -> Tables + Text Chunks (no tables) -> MongoDB Atlas.

Features:
- Selective page processing (CLI --pages in 1-based form; normalized to 0-based for PyMuPDF4LLM).
- Markdown per page via PyMuPDF4LLM (page_chunks=True), images saved to OUTPUT_ROOT/<pdf_name>.
- Robust Markdown table extraction (GitHub-style tables with '|' and header separators).
- Text chunking that EXCLUDES table blocks, preserving headings and paragraph boundaries.
- Upserts tables and text chunks to Atlas collections with basic indexes.

References:
- PyMuPDF4LLM usage & parameters (pages, page_chunks, write_images): https://pypi.org/project/pymupdf4llm/ , https://deepwiki.com/pymupdf/pymupdf4llm/7-examples-and-use-cases
- Enabling PyMuPDF Layout for improved detection: https://pypi.org/project/pymupdf4llm/ , https://pymupdf4llm.readthedocs.io/
"""

import argparse
import os
import re
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

# ---- Enable PyMuPDF Layout (IMPORTANT: import before pymupdf4llm for layout mode)
try:
    import pymupdf.layout  # noqa: F401
except Exception:
    # Layout mode is optional. If not installed, pipeline still works in legacy mode.
    pass

import pymupdf4llm  # pip install -U pymupdf4llm
from pymongo import MongoClient, ASCENDING, TEXT

PAGE_BREAK = "\n\n<<<PAGE_BREAK>>>\n\n"


# --------------------------- Utility helpers ---------------------------

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

def human_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    for u in units:
        if num_bytes < 1024.0 or u == units[-1]:
            return f"{num_bytes:.1f} {u}"
        num_bytes /= 1024.0

def list_pdfs(root: Path, recursive: bool = True) -> List[Path]:
    pattern = "**/*.pdf" if recursive else "*.pdf"
    return sorted(root.glob(pattern))

def normalize_pages_to_zero_based(pages_spec: str) -> List[int]:
    """Convert 1-based spec like '1-3,7,10-12' -> [0,1,2,6,9,10,11]. Empty => []"""
    if not pages_spec:
        return []
    out = []
    for part in pages_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            try:
                start = int(a) - 1
                end = int(b) - 1
                if start < 0 or end < 0 or start > end:
                    continue
                out.extend(range(start, end + 1))
            except ValueError:
                continue
        else:
            try:
                p0 = int(part) - 1
                if p0 >= 0:
                    out.append(p0)
            except ValueError:
                continue
    return sorted(set(out))


# --------------------------- MongoDB helpers ---------------------------

@dataclass
class MongoCfg:
    uri: str
    db_name: str
    tables_coll: str
    text_coll: str

def get_db(mcfg: MongoCfg):
    client = MongoClient(mcfg.uri)
    return client[mcfg.db_name]

def ensure_indexes(db, tables_coll: str, text_coll: str):
    tcol = db[tables_coll]
    xcol = db[text_coll]
    # Tables indexes
    tcol.create_index([("pdf_name", ASCENDING), ("table_index", ASCENDING)], unique=False, name="tbl_pdf_tableidx")
    tcol.create_index([("page_start", ASCENDING), ("page_end", ASCENDING)], name="tbl_pages")
    tcol.create_index([("title", TEXT)], name="tbl_title_text")
    # Text indexes
    xcol.create_index([("pdf_name", ASCENDING), ("page_number", ASCENDING)], name="txt_pdf_page")
    xcol.create_index([("text", TEXT)], name="txt_text")


# --------------------------- Markdown page splitter ---------------------------

def split_markdown_into_pages(markdown: str) -> List[Tuple[int, str]]:
    """Split by PAGE_BREAK marker into [(page_idx0, page_md_text)]."""
    if not markdown:
        return []
    parts = markdown.split(PAGE_BREAK)
    return [(i, parts[i]) for i in range(len(parts))]


# --------------------------- Markdown table extraction ---------------------------

_table_sep_re = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")  # header separator like |---|---|
_table_line_re = re.compile(r"^\s*\|.*\|\s*$")

def parse_markdown_tables_with_context(page_md: str) -> Tuple[List[Dict[str, Any]], str]:
    """
    Extract GitHub-style tables from a single page's Markdown and return:
      - tables: list of dicts with 'title', 'headers', 'rows'
      - text_without_tables: page_md string with table blocks removed
    We detect contiguous table blocks starting with a table line and containing at least one separator line.
    """
    lines = page_md.splitlines()
    tables: List[Dict[str, Any]] = []

    out_lines: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _table_line_re.match(line):
            # Collect candidate block
            start = i
            block = [lines[i]]
            i += 1
            has_sep = False
            while i < len(lines) and _table_line_re.match(lines[i]):
                block.append(lines[i])
                if _table_sep_re.match(lines[i]):
                    has_sep = True
                i += 1
            if has_sep:
                # Parse table block
                headers, rows = _parse_gfm_table_block(block)
                # Title: previous heading or "Table" prefix line (best-effort)
                title = _infer_table_title(lines, start)
                tables.append({"title": title, "headers": headers, "rows": rows})
                # Skip adding these lines to out_lines (we remove tables from text)
                continue
            else:
                # Not a real table block (no separator) → treat as normal text
                out_lines.append(line)
                continue
        else:
            out_lines.append(line)
            i += 1

    return tables, "\n".join(out_lines)

def _infer_table_title(lines: List[str], start_idx: int) -> str:
    """Best-effort: check previous few lines for a Markdown heading or 'Table' prefix."""
    lookback = max(0, start_idx - 3)
    candidates = lines[lookback:start_idx]
    candidates = [c.strip() for c in candidates if c.strip()]
    candidates.reverse()
    for c in candidates:
        if c.startswith("#"):
            return c.lstrip("#").strip()
        if re.match(r"^table\b[:\- ]", c.lower()):
            return c
    return ""

def _parse_gfm_table_block(block_lines: List[str]) -> Tuple[List[str], List[List[str]]]:
    """
    Parse a GitHub-style Markdown table block:
    - First non-separator line = header row
    - Separator line = alignment markers
    - Remaining lines = data rows
    """
    # Strip outer pipes and split by '|'
    def split_row(s: str) -> List[str]:
        s = s.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [c.strip() for c in s.split("|")]

    # Find header and separator
    header_line = None
    sep_idx = None
    for idx, l in enumerate(block_lines):
        if _table_sep_re.match(l):
            sep_idx = idx
            break
    # Header is above sep_idx
    headers = []
    rows = []
    if sep_idx is not None:
        # Find first non-separator above sep
        for j in range(sep_idx - 1, -1, -1):
            if not _table_sep_re.match(block_lines[j]):
                header_line = block_lines[j]
                break
        if header_line:
            headers = split_row(header_line)
        # Data rows are below sep
        for k in range(sep_idx + 1, len(block_lines)):
            if _table_line_re.match(block_lines[k]):
                rows.append(split_row(block_lines[k]))
    else:
        # Fallback: treat first line as header if looks tabular
        header_line = block_lines[0]
        headers = split_row(header_line)
        for k in range(1, len(block_lines)):
            rows.append(split_row(block_lines[k]))
    return headers, rows


# --------------------------- Text chunking (no tables) ---------------------------

def split_text_into_chunks(md_text: str,
                           min_chars: int = 600,
                           max_chars: int = 1200) -> List[str]:
    """
    Chunk Markdown text (with tables already removed) by headings and paragraph boundaries,
    respecting min/max character targets.
    """
    if not md_text:
        return []

    # Split by top-level markers to preserve structure
    paragraphs = re.split(r"\n{2,}", md_text.strip())
    chunks: List[str] = []
    buf: List[str] = []
    cur_len = 0

    def flush():
        nonlocal buf, cur_len
        if buf:
            ch = "\n\n".join(buf).strip()
            if ch:
                chunks.append(ch)
        buf = []
        cur_len = 0

    for p in paragraphs:
        plen = len(p)
        # Hard split on very large paragraphs
        if plen > max_chars * 1.5:
            # Split by sentence boundaries as a fallback
            parts = re.split(r"(?<=[\.\?!])\s+", p)
            for part in parts:
                if cur_len + len(part) + 2 > max_chars and cur_len >= min_chars:
                    flush()
                buf.append(part)
                cur_len += len(part) + 2
            continue

        if cur_len + plen + 2 > max_chars and cur_len >= min_chars:
            flush()
        buf.append(p)
        cur_len += plen + 2

    flush()
    return chunks


# --------------------------- Converter wrapper (PyMuPDF4LLM) ---------------------------


def convert_pdf_to_markdown_pages(
    pdf_path: Path,
    pages_0: Optional[List[int]],
    output_dir: Path,
    write_images: bool = True
) -> Tuple[str, List[Tuple[int, str]], List[str]]:
    """
    Use PyMuPDF4LLM to render the PDF to per-page Markdown, optionally save images, and return:
      - full_markdown (joined by PAGE_BREAK),
      - page_chunks: [(page_idx0, page_md_text)],
      - saved_images: list[str] of PNG paths (empty if images disabled or failed).
    If an image save error occurs, we retry conversion with image extraction disabled.
    """
    ensure_dir(output_dir)
    before = set(os.listdir(output_dir))

    def run_convert(write_imgs: bool, ignore_imgs: bool) -> List[Dict[str, Any]]:
        # Important:
        # - pages: 0-based indices or None (all pages)
        # - filename: ensure a clean base so PyMuPDF4LLM doesn't embed directories in the image name
        # - image_path: where PNGs are written when write_images=True
        return pymupdf4llm.to_markdown(
            str(pdf_path),
            pages=pages_0 or None,
            page_chunks=True,
            write_images=write_imgs,
            embed_images=False,          # avoid huge base64 strings in MD
            ignore_images=ignore_imgs,   # hard-disable image handling when True
            image_path=str(output_dir),
            filename=pdf_path.name,      # CRITICAL: use just the basename, not the full path
            # image_format="png"         # optional (default png)
        )

    saved_images: List[str] = []

    # First attempt: follow the caller's write_images preference
    try:
        chunks = run_convert(write_imgs=write_images, ignore_imgs=not write_images)
    except Exception as e:
        # If saving images throws (e.g., Windows path issue), retry with images disabled
        print(f"[{pdf_path.name}] WARN: image save failed: {e}. Retrying with images disabled...")
        chunks = run_convert(write_imgs=False, ignore_imgs=True)

    # Build full markdown with explicit page breaks
    full_md = PAGE_BREAK.join(chunk.get("text", "") for chunk in chunks)

    # Detect newly saved images (if we actually tried to save them)
    if write_images:
        after = set(os.listdir(output_dir))
        new_files = sorted(list(after - before))
        saved_images = [
            str(output_dir / f)
            for f in new_files
            if f.lower().endswith(".png") and f.startswith(pdf_path.name)
        ]

    # Prepare page chunk tuples (0-based index, text)
    page_chunks = [(idx, chunks[idx].get("text", "")) for idx in range(len(chunks))]
    return full_md, page_chunks, saved_images



# --------------------------- Main processing ---------------------------

def process_pdf(pdf_path: Path,
                db,
                tables_coll: str,
                text_coll: str,
                output_root: Path,
                pages_0: Optional[List[int]],
                min_chars: int,
                max_chars: int,
                save_markdown: bool,
                no_images: bool = False):
    pdf_name = pdf_path.stem
    pdf_file = pdf_path.name
    source_path = str(pdf_path.resolve())
    out_dir = output_root / pdf_name
    ensure_dir(out_dir)

    print(f"\nProcessing: {pdf_file}")

    # Render via PyMuPDF4LLM (layout mode enabled via import)
    try:
        markdown, page_chunks, saved_images = convert_pdf_to_markdown_pages(
            pdf_path=pdf_path,
            pages_0=pages_0,
            output_dir=out_dir,
            write_images=not no_images,
        )
    except Exception as e:
        print(f"[{pdf_file}] ERROR during PyMuPDF4LLM conversion: {e}")
        traceback.print_exc()
        return

    # Save full markdown (optional)
    if save_markdown and markdown:
        md_path = out_dir / f"{pdf_name}.md"
        md_path.write_text(markdown, encoding="utf-8")
        print(f"[{pdf_file}] Markdown saved -> {md_path}")

    # Stat metadata
    stat = pdf_path.stat()
    file_size = stat.st_size
    modified_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    ingested_at = utc_now_iso()

    # Extract tables & text
    tables_docs: List[Dict[str, Any]] = []
    text_docs: List[Dict[str, Any]] = []
    tables_by_page: Dict[int, List[Dict[str, Any]]] = {}

    # Per-page processing: extract tables and clean text
    for (page_idx0, page_md) in page_chunks:
        page_num = page_idx0 + 1  # store as 1-based

        # --- Parse tables on this page & remove them from text
        try:
            page_tables, text_wo_tables = parse_markdown_tables_with_context(page_md)
        except Exception as e:
            print(f"[{pdf_file}] WARN: Table parse failed on page {page_num}: {e}")
            page_tables, text_wo_tables = [], page_md

        # Build table docs
        for t_idx, t in enumerate(page_tables):
            doc = {
                "pdf_name": pdf_name,
                "pdf_file": pdf_file,
                "source_path": source_path,
                "ingested_at": ingested_at,
                "file_size_bytes": file_size,
                "modified_at": modified_at,
                "images_saved": saved_images,
                "table_index": len(tables_docs),  # global index across document
                "page_start": page_num,
                "page_end": page_num,
                "page_confidence": 1.0,  # direct page grounding via page_chunks
                "page_evidence": {
                    "method": "pymupdf4llm",
                    "page_text_preview": page_md[:800],
                    "title": t.get("title", ""),
                },
                "title": t.get("title", ""),
                "headers": t.get("headers", []),
                "rows": t.get("rows", []),
                "source": "markdown",
            }
            tables_docs.append(doc)
            tables_by_page.setdefault(page_num, []).append({"table_index": doc["table_index"]})

        # --- Chunk text WITHOUT tables
        chunks = split_text_into_chunks(text_wo_tables, min_chars=min_chars, max_chars=max_chars)
        if not chunks:
            continue

        for i, txt in enumerate(chunks):
            text_docs.append({
                "_id": f"{pdf_name}::p{page_num}::c{i}",
                "pdf_id": pdf_name,
                "pdf_name": pdf_name,
                "pdf_file": pdf_file,
                "page_number": page_num,
                "text": txt,
                "tables_on_page": tables_by_page.get(page_num, []),  # references, but text excludes table content
                "source_path": source_path,
                "ingested_at": ingested_at,
                "file_size_bytes": file_size,
                "modified_at": modified_at,
            })

    # Upsert to MongoDB Atlas
    try:
        if tables_docs:
            db[tables_coll].insert_many(tables_docs, ordered=False)
            print(f"[{pdf_file}] Upserted tables: {len(tables_docs)}")
        else:
            print(f"[{pdf_file}] No tables detected.")

        if text_docs:
            # Use upsert semantics via replace_one for stable _id; or bulk insert if IDs unique
            for d in text_docs:
                db[text_coll].replace_one({"_id": d["_id"]}, d, upsert=True)
            print(f"[{pdf_file}] Upserted text chunks: {len(text_docs)}")
        else:
            print(f"[{pdf_file}] No text chunks produced.")
    except Exception as e:
        print(f"[{pdf_file}] ERROR during Mongo upsert: {e}")
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser("PDF -> Markdown -> Tables & Text (no tables) -> MongoDB Atlas")
    parser.add_argument("--mongo_uri", type=str, required=True, help="MongoDB Atlas URI")
    parser.add_argument("--db_name", type=str, required=True, help="Database name")
    parser.add_argument("--tables_coll", type=str, default="tables", help="Tables collection name")
    parser.add_argument("--text_coll", type=str, default="text_chunks", help="Text collection name")
    parser.add_argument("--pdf_root", type=Path, required=True, help="Folder containing PDFs")
    parser.add_argument("--output_root", type=Path, required=True, help="Output folder for Markdown/images")
    parser.add_argument("--recursive", action="store_true", help="Recurse into subfolders for PDFs")
    parser.add_argument("--pages", type=str, default="", help="1-based page ranges, e.g. '1-3,7,10-12'. Empty = all pages.")
    parser.add_argument("--min_chars", type=int, default=600, help="Min chars per text chunk")
    parser.add_argument("--max_chars", type=int, default=1200, help="Max chars per text chunk")
    parser.add_argument("--save_markdown", action="store_true", help="Save combined Markdown per PDF")
    parser.add_argument(
    "--no-images",
    action="store_true",
    help="Disable image extraction / saving in PyMuPDF4LLM."
)

    args = parser.parse_args()

    # Prepare Mongo
    mcfg = MongoCfg(
        uri=args.mongo_uri,
        db_name=args.db_name,
        tables_coll=args.tables_coll,
        text_coll=args.text_coll,
    )
    db = get_db(mcfg)
    ensure_indexes(db, args.tables_coll, args.text_coll)

    # IO
    if not args.pdf_root.exists():
        print(f"ERROR: pdf_root not found: {args.pdf_root}", file=sys.stderr)
        sys.exit(1)
    ensure_dir(args.output_root)

    # Pages (normalize 1-based -> 0-based for PyMuPDF4LLM) ── source docs: pages are 0-based
    pages_0 = normalize_pages_to_zero_based(args.pages)

    pdfs = list_pdfs(args.pdf_root, recursive=args.recursive)
    if not pdfs:
        print("No PDFs found.")
        return

    print(f"Found {len(pdfs)} PDFs in {args.pdf_root}.")
    for pdf in pdfs:
        process_pdf(
            pdf_path=pdf,
            db=db,
            tables_coll=args.tables_coll,
            text_coll=args.text_coll,
            output_root=args.output_root,
            pages_0=pages_0 or None,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            save_markdown=args.save_markdown,
            no_images=args.no_images,  # <-- NEW
        )
    print("Done.")


if __name__ == "__main__":
    main()
