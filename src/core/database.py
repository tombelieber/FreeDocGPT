import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional, Protocol, TypedDict
from typing_extensions import Required

import lancedb
from lancedb.query import LanceQueryBuilder
from lancedb.table import Table
import pandas as pd
import pyarrow as pa

from ..config import get_settings

logger = logging.getLogger(__name__)


class ChunkRow(TypedDict, total=False):
    """A staged chunk. IDs and vector metadata are filled in before publication."""

    source: Required[str]
    chunk: Required[str]
    timestamp: str
    id: int
    vector: list[float]
    content_hash: str
    doc_type: str
    language: str
    chunk_index: int
    total_chunks: int
    page_number: int
    section_header: str
    file_modified: datetime
    doc_keywords: str
    cluster_id: int
    cluster_distance: float


class _TableFactory(Protocol):
    def create_table(self, name: str, *, schema: pa.Schema) -> Table: ...


class _Merge(Protocol):
    def execute(self, new_data: pa.Table) -> object: ...


class _DataFrameSource(Protocol):
    def to_pandas(self) -> pd.DataFrame: ...


def _as_dataframe(source: _DataFrameSource) -> pd.DataFrame:
    return source.to_pandas()


class _TableIO(Protocol):
    """Subset of Lance's input formats used here, shared by local and remote tables."""

    def add(self, data: pa.Table) -> object: ...
    def search(self, query: list[float] | None = None) -> LanceQueryBuilder: ...


def _commit_merge(merge: _Merge, rows: pa.Table) -> None:
    merge.execute(rows)


def _create_table(db: _TableFactory, name: str, schema: pa.Schema) -> Table:
    return db.create_table(name, schema=schema)


@dataclass(frozen=True)
class IndexRevision:
    table: str
    version: int
    timestamp: str
    count: int


@dataclass(frozen=True)
class SourceReplacement:
    previous: IndexRevision
    version: int
    removed_ids: list[int]
    added_rows: list[ChunkRow]


def _escape_sql_literal(value: str) -> str:
    """Escape single quotes for LanceDB SQL filter expressions."""
    return value.replace("'", "''")


class DatabaseManager:
    """Manages LanceDB database operations."""
    
    def __init__(self) -> None:
        self.settings = get_settings()
        # A different Streamlit session may commit while this connection is cached.
        self.db = lancedb.connect(self.settings.db_dir, read_consistency_interval=timedelta(0))
        self.table: Table | None = None

    def _table_exists(self) -> bool:
        # Older LanceDB versions only offer table_names().
        exists = getattr(self.db, "table_exists", None)
        if exists is not None:
            return bool(exists([self.settings.table_name]))
        return self.settings.table_name in self.db.table_names()

    def get_table(self) -> Table:
        """Get or create the documents table."""
        if self.table is not None:
            return self.table

        if not self._table_exists():
            schema = pa.schema([
                pa.field("id", pa.int64()),
                pa.field("source", pa.string()),
                pa.field("chunk", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), 768)),
                pa.field("timestamp", pa.string()),
                # Enhanced metadata fields
                pa.field("content_hash", pa.string()),  # SHA-256 or xxHash
                pa.field("doc_type", pa.string()),  # meeting, prd, technical, wiki, general
                pa.field("language", pa.string()),  # english, chinese_simplified, etc.
                pa.field("chunk_index", pa.int32()),  # Position in document
                pa.field("total_chunks", pa.int32()),  # Total chunks in document
                pa.field("page_number", pa.int32()),  # For PDFs
                pa.field("section_header", pa.string()),  # Section/chapter title
                pa.field("file_modified", pa.timestamp('ms')),  # File modification time
                # Smart search fields
                pa.field("doc_keywords", pa.string()),  # Extracted keywords for filtering
                pa.field("cluster_id", pa.int32()),  # Cluster assignment for grouped search
                pa.field("cluster_distance", pa.float32()),  # Distance to cluster centroid
            ])
            self.table = _create_table(self.db, self.settings.table_name, schema)
        else:
            self.table = self.db.open_table(self.settings.table_name)
        
        return self.table
    
    def revision(self) -> IndexRevision:
        """Bind a receipt to the exact commit, even after a table is recreated at version 1."""
        table = self.get_table()
        latest = table.list_versions()[-1]
        revision = IndexRevision(
            self.settings.table_name, latest["version"], str(latest["timestamp"]), table.count_rows()
        )
        if table.version != revision.version:
            raise RuntimeError("Index changed while reading its version")
        return revision

    @property
    def _table_io(self) -> _TableIO:
        return self.get_table()

    def to_dataframe(self) -> pd.DataFrame:
        return _as_dataframe(self.get_table())

    def read_rows(self, columns: list[str], where: str | None = None) -> list[dict[str, Any]]:
        """Read metadata without materializing every document vector."""
        table = self.get_table()
        available = set(table.schema.names)
        query = self._table_io.search().select([name for name in columns if name in available])
        if where:
            query = query.where(where)
        return query.limit(None).to_arrow().to_pylist()

    def get_indexed_documents(self) -> pd.DataFrame:
        """Propagate read failures. A failed read never authorizes clearing the index."""
        stats: dict[str, dict[str, str | int]] = {}
        for row in self.read_rows(["source", "timestamp"]):
            source = row["source"]
            entry = stats.setdefault(source, {
                "Document": source, "Chunks": 0, "Indexed At": row["timestamp"]
            })
            entry["Chunks"] = int(entry["Chunks"]) + 1
        return pd.DataFrame(sorted(stats.values(), key=lambda item: str(item["Indexed At"]), reverse=True))

    def add_documents(self, rows: list[ChunkRow]) -> None:
        """Append documents outside the incremental replacement path."""
        self._table_io.add(pa.Table.from_pylist(
            [dict(row) for row in rows], schema=self.get_table().schema
        ))

    def delete_by_source(self, source: str) -> None:
        """Explicitly remove one source without dropping the entire table."""
        self.get_table().delete(f"source = '{_escape_sql_literal(source)}'")

    def replace_source_documents(
        self, rows_by_source: dict[str, list[ChunkRow]]
    ) -> SourceReplacement:
        """Publish every staged source in one Lance transaction, including removed chunks."""
        if not rows_by_source or any(
            not source or not rows or any(row["source"] != source for row in rows)
            for source, rows in rows_by_source.items()
        ):
            raise ValueError("Each replacement needs non-empty rows for that source")

        table = self.get_table()
        previous = self.revision()
        existing = self.read_rows(["id", "source"])
        removed = [row["id"] for row in existing if row["source"] in rows_by_source]
        # Fresh keys ensure every incoming row is an insert, even for old schemas
        # with missing or duplicate chunk_index values. Unrelated rows never match.
        next_id = max(time.time_ns() // 1000, max((row["id"] for row in existing), default=0) + 1)
        added: list[ChunkRow] = []
        for rows in rows_by_source.values():
            for row in rows:
                added.append({**row, "id": next_id})
                next_id += 1

        sources = ", ".join(f"'{_escape_sql_literal(key)}'" for key in rows_by_source)
        incoming = pa.Table.from_pylist([dict(row) for row in added], schema=table.schema)
        merge = table.merge_insert("id").when_not_matched_insert_all().when_not_matched_by_source_delete(
            f"source IN ({sources})"
        )
        _commit_merge(merge, incoming)
        return SourceReplacement(previous, table.version, removed, added)

    def search(self, embedding: list[float], limit: int = 5) -> Optional[pd.DataFrame]:
        """Search for similar documents."""
        try:
            return _as_dataframe(self._table_io.search(embedding).limit(limit))
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return None
    
    def clear_index(self):
        """Clear all indexed documents."""
        try:
            # If table exists, drop it
            if self._table_exists():
                self.db.drop_table(self.settings.table_name)
                self.table = None
                return True
            # If table does not exist, consider it already cleared
            self.table = None
            return True
        except Exception as e:
            logger.error(f"Failed to clear index: {e}")
            return False
