
# document_pipeline/text_chunking.py
import re

def split_text_into_chunks(page_text: str, min_chars: int, max_chars: int) -> list[str]:
    """Greedy paragraph-based chunking. Returns non-empty chunks."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", page_text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 1 <= max_chars:
            buf = f"{buf}\n{p}".strip()
        else:
            if len(buf) >= min_chars:
                chunks.append(buf)
            buf = p
    if buf and len(buf) >= min_chars:
        chunks.append(buf)
    return chunks or ([page_text] if page_text.strip() else [])

def make_chunk_id(pdf_name: str, page_num: int, idx: int) -> str:
    return f"{pdf_name}_p{page_num}_c{idx}"
