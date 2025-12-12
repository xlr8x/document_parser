
# document_pipeline/text_embeddings.py
from typing import List
from sentence_transformers import SentenceTransformer

_model = None

def get_model(name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(name)
    return _model

def embed_texts(texts: List[str], name: str = "all-MiniLM-L6-v2") -> List[List[float]]:
    model = get_model(name)
    vecs = model.encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vecs]
