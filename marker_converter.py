
# document_pipeline/marker_converter.py
import re
from pathlib import Path
from marker.converters.pdf import PdfConverter
from marker.converters.table import TableConverter
from marker.models import create_model_dict
from marker.config.parser import ConfigParser

PAGE_SPLIT_RE = re.compile(r"^\{\((\d+)\)\[-]{48}\}\s*$", re.MULTILINE)

def build_marker_config(pdf_path: Path, force_markdown: bool = False) -> dict:
    cfg = {
        "output_format": "json",
        "paginate_output": True,
        "disable_image_extraction": True,
        "page_range":"1-5"
    }
    if force_markdown:
        cfg["output_format"] = "markdown"
        return cfg
    name = pdf_path.name.lower()
    # Heuristic: use markdown for mixed content
    if "protocol" in name or "protocol" in name:
        cfg["output_format"] = "markdown"
    return cfg

def get_converter(pdf_path: Path, force_markdown: bool = False):
    model_dict = create_model_dict()
    cfg = build_marker_config(pdf_path, force_markdown=force_markdown)
    parser = ConfigParser(cfg)
    if cfg.get("output_format") == "markdown":
        return PdfConverter(
            artifact_dict=model_dict,
            config=parser.generate_config_dict(),
            processor_list=parser.get_processors(),
            renderer=parser.get_renderer(),
            llm_service=parser.get_llm_service()
        )
    # Table-heavy
    cfg["force_layout_block"] = "Table"
    parser = ConfigParser(cfg)
    return TableConverter(artifact_dict=model_dict, config=parser.generate_config_dict())

def split_markdown_into_pages(md: str):
    """Returns list of (page_idx0, page_text). Page numbers are 0-based here."""
    if not md:
        return []
    matches = list(PAGE_SPLIT_RE.finditer(md))
    if not matches:
        return [(0, md)]
    pages = []
    for i, m in enumerate(matches):
        page_idx = int(m.group(1))  # already zero-based in your pattern
        start = m.end()
        end = matches[i+1].start() if i+1 < len(matches) else len(md)
        pages.append((page_idx, md[start:end].strip()))
    return pages