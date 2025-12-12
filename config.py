
# document_pipeline/config.py
from pathlib import Path

# Input / Output
PDF_ROOT = Path("./dont_sync/Study Reports/DN23114/Input/Source Files")
PROTOCOL_PDF= "./dont_sync/Study Reports/DN23114/Input/Source Files/dn23114-protocol-amend04.pdf"
SAMPLE_PDF= "./input/sample-5.pdf"
OUTPUT_ROOT = Path("./results_2")

# Mongo
MONGO_URI = "mongodb://localhost:62792/?directConnection=true"
DB_NAME = "document_management"
TABLES_COLLECTION = "parsed_tables_protocol"
TEXT_COLLECTION = "pdf_text_embeddings_protocol"

# Marker
RECURSIVE = True
SAVE_MARKDOWN = True
DEBUG_MODE = False
FORCE_MARKDOWN_FOR_CITATIONS = False
PLACEHOLDER_FOR_EMPTY = True

# Text chunking & embeddings
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # 384 dims
TEXT_CHUNK_MIN_CHARS = 300
TEXT_CHUNK_MAX_CHARS = 1200

# Atlas Vector Search index name
ATLAS_INDEX_NAME = "vector_index"

# Chroma
CHROMA_PERSIST_DIR = r"C:\chroma_db"
CHROMA_COLLECTION = "pdf_text_embeddings"