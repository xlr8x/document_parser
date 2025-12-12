
# document_pipeline/store_mongodb.py
from typing import List, Dict
from pymongo import MongoClient, UpdateOne
from pymongo.operations import SearchIndexModel

def get_db(uri: str, db_name: str):
    client = MongoClient(uri)
    return client[db_name]

def ensure_table_indexes(db, tables_collection: str):
    coll = db[tables_collection]
    coll.create_index([("pdf_name", 1), ("table_index", 1)], unique=True, name="uniq_pdf_table_index")
    coll.create_index([("pdf_name", 1), ("ingested_at", -1)], name="pdf_ingested")
    coll.create_index([("pdf_file", 1)], name="pdf_file")
    coll.create_index([("pdf_name", 1), ("page_start", 1)], name="pdf_page_start")
    coll.create_index([("pdf_name", 1), ("page_end", 1)], name="pdf_page_end")

def ensure_text_indexes(db, text_collection: str):
    coll = db[text_collection]
    coll.create_index([("pdf_id", 1)], name="pdf_id")
    coll.create_index([("pdf_name", 1), ("page_number", 1)], name="pdf_page")

def ensure_vector_search_index(db, text_collection: str, index_name: str, num_dims: int = 384):
    """Create Atlas Vector Search index programmatically (Atlas Local supports this).
       If you use Atlas UI, you can skip this.
    """
    coll = db[text_collection]
    try:
        model = SearchIndexModel(
            definition={
                "fields": [
                    {"type": "vector", "path": "embedding", "numDimensions": num_dims, "similarity": "cosine"},
                    {"type": "filter", "path": "pdf_id"},
                    {"type": "filter", "path": "page_number"},
                ]
            },
            name=index_name,
            type="vectorSearch",
        )
        coll.create_search_index(model=model)  # async creation
    except Exception as e:
        # In POCs, it's fine to rely on the Atlas UI if driver creation isn't available
        print(f"[Mongo] Vector Search index creation skipped or failed: {e}")

def upsert_tables(db, tables_collection: str, docs: List[Dict]):
    coll = db[tables_collection]
    ops = [
        UpdateOne({"pdf_name": d["pdf_name"], "table_index": d["table_index"]}, {"$set": d}, upsert=True)
        for d in docs
    ]
    if ops:
        res = coll.bulk_write(ops, ordered=False)
        print(f"[Tables] upserted={len(res.upserted_ids)} modified={res.modified_count}")

def upsert_text_chunks(db, text_collection: str, docs: List[Dict]):
    coll = db[text_collection]
    ops = [UpdateOne({"_id": d["_id"]}, {"$set": d}, upsert=True) for d in docs]
    if ops:
        res = coll.bulk_write(ops, ordered=False)
        print(f"[Text] upserted={len(res.upserted_ids)} modified={res.modified_count}")
