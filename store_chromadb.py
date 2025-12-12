
# document_pipeline/store_chromadb.py
import chromadb
from chromadb.config import Settings
from typing import List, Dict

def get_chroma_collection(persist_dir: str, collection_name: str):
    client = chromadb.Client(Settings(persist_directory=persist_dir))
    return client.get_or_create_collection(collection_name)

def upsert_text_chunks_chroma(chroma_coll, docs: List[Dict]):
    ids        = [d["_id"] for d in docs]
    documents  = [d["text"] for d in docs]
    metadatas  = [{"pdf_id": d["pdf_id"], "pdf_name": d["pdf_name"], "page_number": d["page_number"], "model": d["model"]}
                  for d in docs]
    embeddings = [d["embedding"] for d in docs]
    chroma_coll.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    print(f"[Chroma] upserted {len(ids)} chunks")
