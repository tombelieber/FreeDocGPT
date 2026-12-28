"""
Hybrid Search Implementation combining BM25 (Tantivy) and Vector Search (LanceDB)
Optimized for M1 Mac with ARM64 native support
"""

from contextlib import contextmanager
import json
import logging
from dataclasses import asdict
import tempfile
from pathlib import Path
from typing import Generator, List, Mapping, Sequence, Tuple, Optional, TypedDict

import pandas as pd
from tantivy import Index, Document, IndexWriter, SchemaBuilder

from .database import ChunkRow, DatabaseManager, IndexRevision, SourceReplacement
from .embeddings import EmbeddingProvider, EmbeddingService
from .search_types import SearchStats
from ..config import get_settings

logger = logging.getLogger(__name__)


class KeywordHit(TypedDict):
    doc_id: str
    source: str
    content: str
    score: float
    doc_type: str
    language: str


class TantivyIndex:
    """Tantivy-based BM25 search index."""
    
    def __init__(self, index_path: Optional[Path] = None):
        """Initialize Tantivy index."""
        self.settings = get_settings()
        
        # Use temp directory if no path provided
        if index_path is None:
            self.index_dir = Path(tempfile.mkdtemp(prefix="tantivy_"))
        else:
            self.index_dir = index_path
            self.index_dir.mkdir(parents=True, exist_ok=True)
        
        self.index = self._create_index()
    
    def _create_index(self) -> Index:
        """Open existing indexes without changing their stored schema."""
        if (self.index_dir / "meta.json").exists():
            return Index.open(str(self.index_dir))
        builder = SchemaBuilder()
        builder.add_text_field("doc_id", stored=True)
        builder.add_text_field("source", stored=True)
        builder.add_text_field("content", stored=True, tokenizer_name="default")
        builder.add_text_field("doc_type", stored=True)
        builder.add_text_field("language", stored=True)
        builder.add_unsigned_field("chunk_index", stored=True)
        return Index(builder.build(), path=str(self.index_dir))

    @staticmethod
    def _build_document(doc_data: Mapping[str, object]) -> Document:
        """Build a Tantivy document from a chunk row dictionary."""
        doc = Document()
        doc.add_text("doc_id", str(doc_data.get("id", "")))
        doc.add_text("source", str(doc_data.get("source", "")))
        doc.add_text("content", str(doc_data.get("chunk", "")))
        doc.add_text("doc_type", str(doc_data.get("doc_type", "general")))
        doc.add_text("language", str(doc_data.get("language", "english")))
        chunk_index = doc_data.get("chunk_index")
        doc.add_unsigned("chunk_index", chunk_index if isinstance(chunk_index, int) else 0)
        return doc

    @contextmanager
    def writer(self) -> Generator[IndexWriter, None, None]:
        """Hold the lock through publication, then release it even on retained exceptions."""
        writer = self.index.writer(num_threads=1)
        try:
            yield writer
        finally:
            writer.wait_merging_threads()

    def replace_documents(
        self, writer: IndexWriter, documents: Sequence[Mapping[str, object]], remove_ids: Sequence[int] | None
    ) -> None:
        """Commit a delta or a complete rebuild in a single writer transaction."""
        try:
            if remove_ids is None:
                writer.delete_all_documents()
            else:
                # Tantivy 0.21 exposes the same term operation as delete_documents.
                delete_term = getattr(writer, "delete_documents_by_term", writer.delete_documents)
                for doc_id in remove_ids:
                    delete_term("doc_id", str(doc_id))
            for row in documents:
                writer.add_document(self._build_document(row))
            writer.commit()
        except Exception:
            writer.rollback()
            raise
        self.index.reload()

    def add_documents(self, documents: list[ChunkRow]) -> None:
        with self.writer() as writer:
            self.replace_documents(writer, documents, [])

    def count_documents(self) -> int:
        self.index.reload()
        return self.index.searcher().num_docs

    def search(self, query: str, limit: int = 10) -> List[KeywordHit]:
        """Search using BM25 scoring."""
        try:
            self.index.reload()
            searcher = self.index.searcher()
            query_parser = self.index.parse_query(query, ["content", "source"])
            results = searcher.search(query_parser, limit)
            
            documents: list[KeywordHit] = []
            for score, doc_address in results.hits:
                doc = searcher.doc(doc_address)
                documents.append({
                    "doc_id": str(doc.get_first("doc_id") or ""),
                    "source": str(doc.get_first("source") or ""),
                    "content": str(doc.get_first("content") or ""),
                    "score": score,
                    "doc_type": str(doc.get_first("doc_type") or ""),
                    "language": str(doc.get_first("language") or ""),
                })
            
            return documents
            
        except Exception as e:
            logger.error(f"Tantivy search failed: {e}")
            return []
    
    def clear(self) -> None:
        with self.writer() as writer:
            self.replace_documents(writer, [], None)


class HybridSearch:
    """Hybrid search combining BM25 and vector search with RRF."""
    
    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        embedding_service: Optional[EmbeddingProvider] = None,
        tantivy_index: Optional[TantivyIndex] = None
    ):
        """Initialize hybrid search components."""
        self.db_manager = db_manager or DatabaseManager()
        self.embedding_service = embedding_service or EmbeddingService()
        self.tantivy_index = tantivy_index or TantivyIndex(
            Path(self.db_manager.settings.db_dir) / "tantivy_index"
        )
        self.sync_state_path = self.tantivy_index.index_dir / "sync_state.json"
        self.settings = get_settings()

    def _receipt(self) -> IndexRevision | None:
        try:
            payload = json.loads(self.sync_state_path.read_text(encoding="utf-8"))
            return IndexRevision(**payload)
        except (ValueError, TypeError, OSError):
            return None

    def _record_sync(self, revision: IndexRevision) -> None:
        """Publish proof only after Tantivy is committed and visible."""
        file = tempfile.NamedTemporaryFile(dir=self.sync_state_path.parent, delete=False)
        temporary = Path(file.name)
        try:
            with file:
                file.write(json.dumps(asdict(revision)).encode("utf-8"))
            temporary.replace(self.sync_state_path)
        finally:
            temporary.unlink(missing_ok=True)

    def is_sync_needed(self) -> bool:
        """Missing or unreadable proof must never authorize a stale keyword index."""
        try:
            table = self.db_manager.get_table()
            count = table.count_rows()
            if count != self.tantivy_index.count_documents():
                return True
            return count > 0 and self._receipt() != self.db_manager.revision()
        except Exception as error:
            logger.warning("Could not verify keyword index: %s", error)
            return True

    def synchronize(self, change: SourceReplacement | None = None) -> bool:
        """Apply one contiguous version or rebuild from LanceDB after any gap."""
        with self.tantivy_index.writer() as writer:
            revision = self.db_manager.revision()
            if (
                change is not None
                and revision.version == change.version == change.previous.version + 1
                and self._receipt() == change.previous
                and self.tantivy_index.count_documents() == change.previous.count
            ):
                self.tantivy_index.replace_documents(writer, change.added_rows, change.removed_ids)
                rebuilt = False
            else:
                rows = self.db_manager.read_rows(
                    ["id", "source", "chunk", "doc_type", "language", "chunk_index"]
                )
                self.tantivy_index.replace_documents(writer, rows, None)
                rebuilt = True
            if (
                self.db_manager.revision() != revision
                or self.tantivy_index.count_documents() != revision.count
            ):
                raise RuntimeError("The document index changed during text search synchronization")
            self._record_sync(revision)
            return rebuilt

    def search(
        self,
        query: str,
        k: int = 10,
        alpha: float = 0.5,
        search_mode: str = "hybrid",
        filter_ids: Optional[List[int]] = None
    ) -> Tuple[pd.DataFrame, SearchStats]:
        """
        Perform hybrid search with configurable modes.
        
        Args:
            query: Search query
            k: Number of results to return
            alpha: Weight for vector search (0-1). 1 = pure vector, 0 = pure BM25
            search_mode: "hybrid", "vector", or "keyword"
            filter_ids: Optional list of document IDs to restrict search to
        
        Returns:
            Tuple of (results DataFrame, search statistics)
        """
        stats: SearchStats = {"mode": search_mode, "query": query}
        stale = search_mode != "vector" and self.is_sync_needed()
        if stale and not self.sync_state_path.exists():
            # Pre-receipt installations must remain searchable after upgrading.
            try:
                self.synchronize()
                stale = False
            except Exception as error:
                stats["secondary_index_error"] = str(error)
        if stale:
            stats["secondary_index_stale"] = True
            stats.setdefault("secondary_index_error", "Text search needs reindexing")
            if search_mode == "keyword":
                return pd.DataFrame(), stats
        if filter_ids:
            stats["filtered_to_ids"] = len(filter_ids)
        
        try:
            if search_mode == "vector":
                # Vector-only search
                embedding = self.embedding_service.embed_query(query)
                if embedding is None:
                    return pd.DataFrame(), stats
                
                results = self.db_manager.search(embedding, limit=k)
                stats["vector_results"] = len(results) if results is not None else 0
                return results if results is not None else pd.DataFrame(), stats
            
            elif search_mode == "keyword":
                # BM25-only search
                bm25_results = self.tantivy_index.search(query, k)
                stats["bm25_results"] = len(bm25_results)
                
                if not bm25_results:
                    return pd.DataFrame(), stats
                
                # Get full documents from database
                doc_ids = [r["doc_id"] for r in bm25_results]
                return self._get_documents_by_ids(doc_ids), stats
            
            else:  # hybrid
                # Get both result sets (fetch more if filtering)
                fetch_k = k * 3 if filter_ids else k * 2
                bm25_results = [] if stale else self.tantivy_index.search(query, fetch_k)
                
                # Apply ID filter to BM25 results if provided
                if filter_ids:
                    filter_ids_str = {str(id) for id in filter_ids}
                    bm25_results = [r for r in bm25_results if r["doc_id"] in filter_ids_str]
                
                embedding = self.embedding_service.embed_query(query)
                vector_results = None
                if embedding is not None:
                    vector_results = self.db_manager.search(embedding, limit=fetch_k)
                    
                    # Apply ID filter to vector results if provided
                    if filter_ids and vector_results is not None and not vector_results.empty:
                        vector_results = vector_results[vector_results['id'].isin(filter_ids)]
                
                # Combine with RRF
                combined_results = self._reciprocal_rank_fusion(
                    bm25_results,
                    vector_results,
                    alpha,
                    k
                )
                
                stats["bm25_results"] = len(bm25_results)
                stats["vector_results"] = len(vector_results) if vector_results is not None else 0
                stats["combined_results"] = len(combined_results)
                stats["alpha"] = alpha
                
                return combined_results, stats
                
        except Exception as e:
            logger.error(f"Hybrid search failed: {e}")
            stats["error"] = str(e)
            return pd.DataFrame(), stats
    
    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[KeywordHit],
        vector_results: Optional[pd.DataFrame],
        alpha: float,
        k: int
    ) -> pd.DataFrame:
        """
        Combine BM25 and vector results using Reciprocal Rank Fusion.
        
        RRF score = Σ (1 / (k + rank_i))
        where k is a constant (typically 60) and rank_i is the rank in each list
        """
        rrf_k = 60  # Standard RRF constant
        scores: dict[str, float] = {}
        
        # Process BM25 results
        for rank, result in enumerate(bm25_results, 1):
            doc_id = result["doc_id"]
            bm25_score = 1.0 / (rrf_k + rank)
            scores[doc_id] = scores.get(doc_id, 0) + (1 - alpha) * bm25_score
        
        # Process vector results
        if vector_results is not None and not vector_results.empty:
            for rank, row_id in enumerate(vector_results["id"], 1):
                doc_id = str(row_id)
                vector_score = 1.0 / (rrf_k + rank)
                scores[doc_id] = scores.get(doc_id, 0) + alpha * vector_score
        
        # Sort by combined score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:k]
        
        # Get full documents
        return self._get_documents_by_ids(sorted_ids)
    
    def _get_documents_by_ids(self, doc_ids: List[str]) -> pd.DataFrame:
        """Retrieve full documents from database by IDs."""
        ids = [int(doc_id) for doc_id in doc_ids if doc_id.isdigit()]
        if not ids:
            return pd.DataFrame()
        columns = [name for name in self.db_manager.get_table().schema.names if name != "vector"]
        rows = self.db_manager.read_rows(columns, f"id IN ({', '.join(map(str, ids))})")
        order = {doc_id: rank for rank, doc_id in enumerate(ids)}
        rows.sort(key=lambda row: order[row["id"]])
        return pd.DataFrame(rows)

    def index_documents(self, documents: list[ChunkRow]) -> None:
        """Legacy callers provide no version information, so verify against the primary."""
        if documents:
            self.synchronize()

    def clear_index(self) -> None:
        self.sync_state_path.unlink(missing_ok=True)
        self.tantivy_index.clear()
