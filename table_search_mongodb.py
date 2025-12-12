
# Unified Table Search Engine (MongoDB-first)
# Every search hits MongoDB; no in-memory indices.

from pymongo import MongoClient
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
from dataclasses import dataclass
import re

# === Keep your existing enums and dataclasses ===
class SearchMode(Enum):
    EXACT = "exact"
    CONTAINS = "contains"
    STARTS_WITH = "starts_with"
    ENDS_WITH = "ends_with"
    REGEX = "regex"
    FUZZY = "fuzzy"

@dataclass
class SearchResult:
    table_index: int
    table_source: str
    table_title: str
    table_type: str  # "vertical" or "horizontal"
    row: int
    col: int
    header: str
    header_levels: List[str]
    cell_text: str
    match_score: float = 1.0
    match_type: str = "cell"
    matched_header_level: Optional[int] = None
    context: Optional[Dict[str, Any]] = None

# === New Mongo-based engine ===
class UnifiedTableSearchEngine:
    def __init__(
        self,
        collection,
        *,
        filter_by_pdf_name: Optional[str] = None
    ):
        """
        Initialize with a PyMongo collection.
        Optionally apply a persistent filter (e.g., pdf_name).
        """
        self.collection = collection
        self.base_match = {}
        if filter_by_pdf_name:
            self.base_match["pdf_name"] = filter_by_pdf_name  # matches your script option
        # no in-memory indices

    # -- Helpers ---------------------------------------------------------------
    def _regex_for_mode(self, query: str, mode: SearchMode, case_sensitive: bool) -> Optional[Dict[str, Any]]:
        """Translate SearchMode into a Mongo $regex dict, or None for EXACT."""
        flags = "" if case_sensitive else "i"

        if mode == SearchMode.EXACT:
            return None  # handled by equality
        elif mode == SearchMode.CONTAINS:
            return {"$regex": re.escape(query), "$options": flags}
        elif mode == SearchMode.STARTS_WITH:
            return {"$regex": "^" + re.escape(query), "$options": flags}
        elif mode == SearchMode.ENDS_WITH:
            return {"$regex": re.escape(query) + "$", "$options": flags}
        elif mode == SearchMode.REGEX:
            # user-provided regex; do not escape
            return {"$regex": query, "$options": flags}
        elif mode == SearchMode.FUZZY:
            # crude pre-filter (contains), refined later by Levenshtein client-side
            return {"$regex": re.escape(query), "$options": flags}
        return {"$regex": re.escape(query), "$options": flags}

    def _levenshtein_score(self, query: str, text: str) -> float:
        """Same logic as your _fuzzy_match_score; used client-side to post-filter."""
        if not query or not text:
            return 0.0
        len_q, len_t = len(query), len(text)
        if len_q > len_t:
            query, text = text, query
            len_q, len_t = len_t, len_q
        current_row = list(range(len_q + 1))
        for i in range(1, len_t + 1):
            previous_row, current_row = current_row, [i] + [0] * len_q
            for j in range(1, len_q + 1):
                add, delete, change = previous_row[j] + 1, current_row[j - 1] + 1, previous_row[j - 1]
                if text[i - 1] != query[j - 1]:
                    change += 1
                current_row[j] = min(add, delete, change)
        distance = current_row[len_q]
        max_len = max(len(query), len(text))
        return 1 - (distance / max_len)

    def _apply_fuzzy(self, query: str, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Post-filter results with fuzzy scoring; keep score > 0.6."""
        scored = []
        for d in docs:
            score = self._levenshtein_score(query, d["cells"]["text"])
            if score > 0.6:
                d["_match_score"] = score
                scored.append(d)
        return scored

    # -- Searches --------------------------------------------------------------
    def search_by_key_value(
        self,
        key_query: str,
        table_title: Optional[str] = None,
        mode: SearchMode = SearchMode.EXACT,
        case_sensitive: bool = False
    ) -> List[SearchResult]:
        """
        Vertical tables: find rows where col=0 matches key; return value columns in that row.
        """
        title_match = None
        if table_title:
            title_match = {"$regex": re.escape(table_title), "$options": "i"}

        key_cond: Dict[str, Any] = {"table_type": "vertical"}  # table_type field exists in your docs
        if title_match:
            key_cond["title"] = title_match
        key_cond.update(self.base_match)

        # Build cell match
        cell_filter = {"cells.col": 0}
        regex = self._regex_for_mode(key_query, mode, case_sensitive)
        if regex is None:
            # EXACT
            cell_filter["cells.text"] = key_query
        else:
            cell_filter["cells.text"] = regex

        pipeline = [
            {"$match": key_cond},
            {"$addFields": {"cells_all": "$cells"}},      # preserve all cells before unwind
            {"$unwind": "$cells"},
            {"$match": cell_filter},
            # For each matched key cell (col=0), collect all cells in the same row
            {
                "$addFields": {
                    "row_cells": {
                        "$filter": {
                            "input": "$cells_all",
                            "as": "c",
                            "cond": {"$eq": ["$$c.row", "$cells.row"]}
                        }
                    }
                }
            },
            # Return one doc per value cell in that row (excluding col=0)
            {"$unwind": "$row_cells"},
            {"$match": {"row_cells.col": {"$gt": 0}}},
            {
                "$project": {
                    "_id": 0,
                    "table_index": "$table_index",
                    "table_source": "$source",
                    "table_title": "$title",
                    "table_type": "$table_type",
                    "row": "$cells.row",
                    "col": "$row_cells.col",
                    "header": "$row_cells.header",
                    "header_levels": "$row_cells.header_levels",
                    "cell_text": "$row_cells.text",
                    "_key_text": "$cells.text"
                }
            }
        ]

        docs = list(self.collection.aggregate(pipeline))
        # Fuzzy post-filter (if needed)
        if mode == SearchMode.FUZZY:
            docs = self._apply_fuzzy(key_query, [{"cells": {"text": d["_key_text"]}, **d} for d in docs])

        return [
            SearchResult(
                table_index=d["table_index"],
                table_source=d.get("table_source", "unknown"),
                table_title=d.get("table_title", ""),
                table_type=d["table_type"],
                row=d["row"],
                col=d["col"],
                header=d.get("header", ""),
                header_levels=d.get("header_levels", []),
                cell_text=d.get("cell_text", ""),
                match_score=d.get("_match_score", 1.0 if mode != SearchMode.FUZZY else d.get("_match_score", 1.0)),
                match_type="key_value",
                context={
                    "key": d.get("_key_text", ""),
                    "key_column": "col=0",
                    "value_column": d.get("header", "")
                }
            )
            for d in docs
        ]

    def search_by_column(
        self,
        column_name: str,
        value_query: Optional[str] = None,
        table_title: Optional[str] = None,
        mode: SearchMode = SearchMode.CONTAINS,
        case_sensitive: bool = False
    ) -> List[SearchResult]:
        """
        Horizontal tables: match a column by header/header_levels; optionally match value.
        """
        title_match = None
        if table_title:
            title_match = {"$regex": re.escape(table_title), "$options": "i"}

        base = {"table_type": "horizontal"}
        if title_match:
            base["title"] = title_match
        base.update(self.base_match)

        # Column match: header == column_name OR header_levels contains column_name (case-insensitive)
        col_name_ci = column_name.lower()

        pipeline = [
            {"$match": base},
            {"$unwind": "$cells"},
            {
                "$match": {
                    "$or": [
                        {"cells.header": column_name},  # exact header
                        {"cells.header_levels": column_name},  # exact in levels
                        # case-insensitive contains in header_levels
                        {
                            "$expr": {
                                "$gt": [
                                    {
                                        "$size": {
                                            "$filter": {
                                                "input": "$cells.header_levels",
                                                "as": "lvl",
                                                "cond": {
                                                    "$regexMatch": {
                                                        "input": {"$toString": "$$lvl"},
                                                        "regex": re.escape(col_name_ci),
                                                        "options": "i"
                                                    }
                                                }
                                            }
                                        }
                                    },
                                    0
                                ]
                            }
                        }
                    ]
                }
            }
        ]

        # Optional value match in cell.text
        if value_query is not None:
            regex = self._regex_for_mode(value_query, mode, case_sensitive)
            if regex is None:
                pipeline.append({"$match": {"cells.text": value_query}})
            else:
                pipeline.append({"$match": {"cells.text": regex}})

        pipeline.append({
            "$project": {
                "_id": 0,
                "table_index": "$index",
                "table_source": "$source",
                "table_title": "$title",
                "table_type": "$table_type",
                "row": "$cells.row",
                "col": "$cells.col",
                "header": "$cells.header",
                "header_levels": "$cells.header_levels",
                "cell_text": "$cells.text"
            }
        })

        docs = list(self.collection.aggregate(pipeline))
        if mode == SearchMode.FUZZY and value_query is not None:
            docs = self._apply_fuzzy(value_query, [{"cells": {"text": d["cell_text"]}, **d} for d in docs])

        return [
            SearchResult(
                table_index=d["table_index"],
                table_source=d.get("table_source", "unknown"),
                table_title=d.get("table_title", ""),
                table_type=d["table_type"],
                row=d["row"], col=d["col"],
                header=d.get("header",""),
                header_levels=d.get("header_levels", []),
                cell_text=d.get("cell_text", ""),
                match_score=d.get("_match_score", 1.0),
                match_type="column_search"
            ) for d in docs
        ]

    def get_row_by_column_value(
        self,
        column_name: str,
        value_query: str,
        table_title: Optional[str] = None,
        mode: SearchMode = SearchMode.CONTAINS,
        case_sensitive: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Find rows where a column contains a specific value; return entire row.
        """
        title_match = None
        if table_title:
            title_match = {"$regex": re.escape(table_title), "$options": "i"}

        base = {}
        if title_match:
            base["title"] = title_match
        base.update(self.base_match)

        # First find matching cells (any table type, or restrict to horizontal if you prefer)
        regex = self._regex_for_mode(value_query, mode, case_sensitive)
        cell_match = {"cells.text": value_query} if regex is None else {"cells.text": regex}

        pipeline = [
            {"$match": base},
            {"$addFields": {"cells_all": "$cells"}},
            {"$unwind": "$cells"},
            {
                "$match": {
                    "$or": [
                        {"cells.header": column_name},
                        {"cells.header_levels": column_name},
                        {
                            "$expr": {
                                "$gt": [
                                    {
                                        "$size": {
                                            "$filter": {
                                                "input": "$cells.header_levels",
                                                "as": "lvl",
                                                "cond": {
                                                    "$regexMatch": {
                                                        "input": {"$toString": "$$lvl"},
                                                        "regex": re.escape(column_name),
                                                        "options": "i"
                                                    }
                                                }
                                            }
                                        }
                                    },
                                    0
                                ]
                            }
                        }
                    ]
                }
            },
            {"$match": cell_match},
            {
                "$addFields": {
                    "row_cells": {
                        "$filter": {
                            "input": "$cells_all",
                            "as": "c",
                            "cond": {"$eq": ["$$c.row", "$cells.row"]}
                        }
                    }
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "table_index": "$index",
                    "table_title": "$title",
                    "table_type": "$table_type",
                    "row": "$cells.row",
                    "matched_column": "$cells.header",
                    "matched_value": "$cells.text",
                    "row_cells": "$row_cells"
                }
            }
        ]

        docs = list(self.collection.aggregate(pipeline))
        if mode == SearchMode.FUZZY:
            docs = self._apply_fuzzy(value_query, [{"cells": {"text": d["matched_value"]}, **d} for d in docs])

        # Build row_data maps client-side
        results = []
        seen = set()
        for d in docs:
            key = (d["table_index"], d["row"])
            if key in seen:
                continue
            seen.add(key)
            row_data = {rc.get("header", ""): rc.get("text", "") for rc in d["row_cells"]}
            results.append({
                "table_index": d["table_index"],
                "table_title": d.get("table_title", ""),
                "table_type": d["table_type"],
                "row": d["row"],
                "matched_column": d.get("matched_column", ""),
                "matched_value": d.get("matched_value", ""),
                "match_score": d.get("_match_score", 1.0),
                "row_data": row_data
            })
        return results

    def search_anywhere(
        self,
        query: str,
        table_title: Optional[str] = None,
        table_type: Optional[str] = None,
        mode: SearchMode = SearchMode.CONTAINS,
        case_sensitive: bool = False,
        max_results: Optional[int] = None
    ) -> List[SearchResult]:
        """
        Search in cells.text, cells.header, cells.header_levels, and/or title.
        """
        base = {}
        if table_title:
            base["title"] = {"$regex": re.escape(table_title), "$options": "i"}
        if table_type:
            base["table_type"] = table_type
        base.update(self.base_match)

        regex = self._regex_for_mode(query, mode, case_sensitive)
        cell_or_header_match = (
            {"cells.text": query} if regex is None else {"cells.text": regex}
        )

        pipeline = [
            {"$match": base},
            {"$unwind": "$cells"},
            {
                "$match": {
                    "$or": [
                        cell_or_header_match,
                        {"cells.header": query} if regex is None else {"cells.header": regex},
                        {
                            "$expr": {
                                "$gt": [
                                    {
                                        "$size": {
                                            "$filter": {
                                                "input": "$cells.header_levels",
                                                "as": "lvl",
                                                "cond": {
                                                    "$regexMatch": {
                                                        "input": {"$toString": "$$lvl"},
                                                        "regex": (query if mode == SearchMode.REGEX else re.escape(query)),
                                                        "options": "" if case_sensitive else "i"
                                                    }
                                                }
                                            }
                                        }
                                    },
                                    0
                                ]
                            }
                        },
                        # match in table title too
                        {"title": query} if regex is None else {"title": regex}
                    ]
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "table_index": "$index",
                    "table_source": "$source",
                    "table_title": "$title",
                    "table_type": "$table_type",
                    "row": "$cells.row",
                    "col": "$cells.col",
                    "header": "$cells.header",
                    "header_levels": "$cells.header_levels",
                    "cell_text": "$cells.text"
                }
            }
        ]
        if max_results:
            pipeline.append({"$limit": int(max_results)})

        docs = list(self.collection.aggregate(pipeline))
        if mode == SearchMode.FUZZY:
            docs = self._apply_fuzzy(query, [{"cells": {"text": d["cell_text"]}, **d} for d in docs])

        # Sort client-side for fuzzy score priority
        docs.sort(key=lambda d: (-d.get("_match_score", 1.0), d["table_index"], d["row"], d["col"]))

        return [
            SearchResult(
                table_index=d["table_index"],
                table_source=d.get("table_source", "unknown"),
                table_title=d.get("table_title", ""),
                table_type=d["table_type"],
                row=d["row"], col=d["col"],
                header=d.get("header",""),
                header_levels=d.get("header_levels", []),
                cell_text=d.get("cell_text", ""),
                match_score=d.get("_match_score", 1.0),
                match_type="cell"
            ) for d in docs
        ]

    def list_all_tables(self) -> List[Dict[str, Any]]:
        """
        List table metadata without scanning in-memory structures.
        """
        pipeline = [
            {"$match": self.base_match},
            {
                "$project": {
                    "_id": 0,
                    "index": "$table_index",
                    "title": "$title",
                    "type": "$table_type",
                    "source": "$source",
                    "size": {
                        "$concat": [
                            {"$toString": "$num_rows"},
                            "x",
                            {"$toString": "$num_columns"}
                        ]
                    }
                }
            }
        ]
        return list(self.collection.aggregate(pipeline))

    def get_table_by_title(
        self,
        title_query: str,
        mode: SearchMode = SearchMode.CONTAINS,
        case_sensitive: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Return first table doc whose title matches."""
        regex = self._regex_for_mode(title_query, mode, case_sensitive)
        q = self.base_match.copy()
        if regex is None:
            q["title"] = title_query
        else:
            q["title"] = regex
        return self.collection.find_one(q, {"_id": 0})
    
    
if __name__ == "__main__":
    MONGO_URI = "mongodb://localhost:62792/?directConnection=true"
    DB_NAME = "document_management"
    COLLECTION_NAME = "parsed_tables"

    FILTER_BY_PDF_NAME = True
    PDF_NAME_FILTER = "dn23114-protocol-amend04"  # same variable as your script

    client = MongoClient(MONGO_URI)
    coll = client[DB_NAME][COLLECTION_NAME]
    engine = UnifiedTableSearchEngine(
        coll,
        filter_by_pdf_name=PDF_NAME_FILTER if FILTER_BY_PDF_NAME else None
    )

    # Example: Search for 'Pathology' key in vertical tables
    results = engine.search_by_key_value(
        key_query="Pathology",
        table_title="CONTRIBUTING SCIENTISTS"
    )
    # reuse your existing print functions if you like; or iterate results here
    for r in results[:10]:
        print(r)

        # Example 1: List all tables
    print("\n1. List all tables:")
    for t in engine.list_all_tables():
        print(f" Table {t['index']}: '{t['title']}' ({t['type']}, {t['size']})")

