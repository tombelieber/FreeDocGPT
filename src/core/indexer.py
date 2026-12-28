import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import streamlit as st

from ..config import get_settings
from ..document_processing import DocumentReader, TextChunker, DocumentAnalyzer
from .database import ChunkRow, DatabaseManager, SourceReplacement
from .embeddings import EmbeddingProvider, EmbeddingService
from .cache import CachedEmbeddingService, get_shared_embedding_cache
from .deduplication import DocumentHasher, ChunkDeduplicator, IncrementalIndexer
from .hybrid_search import HybridSearch
from .token_chunker import TokenChunker, ChunkOptimizer
from .clustering import DocumentClusterer
from .query_analyzer import QueryAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class IndexingResult:
    """Structured outcome of an indexing run for truthful UI/caller handling."""

    indexed_files: List[str] = field(default_factory=list[str])
    updated_files: List[str] = field(default_factory=list[str])
    unchanged_files: List[str] = field(default_factory=list[str])
    failed_files: dict[str, str] = field(default_factory=dict[str, str])
    chunks_indexed: int = 0
    secondary_index_synced: bool = True
    secondary_index_error: Optional[str] = None
    secondary_index_recovered: bool = False

    @property
    def ok(self) -> bool:
        """True only when no file failed and the secondary index (if enabled) is synced."""
        return not self.failed_files and self.secondary_index_synced


class DocumentIndexer:
    """Handles document indexing into vector database."""
    
    def __init__(
        self, 
        db_manager: Optional[DatabaseManager] = None,
        embedding_service: Optional[EmbeddingProvider] = None,
        document_reader: Optional[DocumentReader] = None,
        text_chunker: Optional[TextChunker] = None,
        document_analyzer: Optional[DocumentAnalyzer] = None,
        use_token_chunking: bool = False
    ):
        self.settings = get_settings()
        self.db_manager = db_manager or DatabaseManager()
        base_embedding = embedding_service or EmbeddingService()
        # Enable embedding caching by default (shared cache to avoid duplicates/log spam)
        self.embedding_service = CachedEmbeddingService(base_embedding, cache=get_shared_embedding_cache())
        self.document_reader = document_reader or DocumentReader()
        self.text_chunker = text_chunker or TextChunker()
        self.document_analyzer = document_analyzer or DocumentAnalyzer()
        self.last_result: Optional[IndexingResult] = None
        
        # Initialize token-based chunker if enabled
        self.use_token_chunking = use_token_chunking or self.settings.use_token_chunking
        if self.use_token_chunking:
            self.token_chunker = TokenChunker(use_spacy=True)
            self.chunk_optimizer = ChunkOptimizer()
        else:
            self.token_chunker = None
            self.chunk_optimizer = None
        
        # Initialize deduplication and hybrid search
        self.hasher = DocumentHasher()
        self.deduplicator = ChunkDeduplicator(
            threshold=self.settings.dedup_threshold
        ) if self.settings.dedup_enabled else None
        self.incremental_indexer = IncrementalIndexer(self.db_manager)
        
        # Initialize clustering and query analyzer for smart search
        self.clusterer = DocumentClusterer()
        self.query_analyzer = QueryAnalyzer()
        
        self.secondary_error: str | None = None
        self.hybrid_search: HybridSearch | None = None
        self._open_secondary_index()

    def _open_secondary_index(self) -> None:
        self.secondary_error = None
        if self.settings.hybrid_search_enabled:
            try:
                self.hybrid_search = HybridSearch(
                    db_manager=self.db_manager,
                    embedding_service=self.embedding_service
                )
            except Exception as e:
                self.secondary_error = str(e)
                logger.warning(f"Failed to initialize hybrid search: {e}")
                self.hybrid_search = None
        else:
            self.hybrid_search = None
    
    def scan_documents_folder(self) -> List[Path]:
        """Scan documents folder for supported files."""
        folder = self.settings.get_documents_path()
        files: list[Path] = []
        
        for ext in self.settings.supported_extensions:
            # Use rglob to recursively find files in subdirectories
            files.extend(folder.rglob(f"*{ext}"))
            # Also check for uppercase extensions
            files.extend(folder.rglob(f"*{ext.upper()}"))
        
        # Remove duplicates and sort
        unique_files = list(set(files))
        return sorted(unique_files)

    def _stage_file(
        self,
        file_path: Path,
        source_key: str,
        chunk_chars: int,
        overlap: int,
        auto_detect: bool,
    ) -> tuple[list[ChunkRow], np.ndarray]:
        """Finish a whole document in memory before making any index mutation."""
        file_hash, file_modified = self.hasher.file_hash(file_path)
        if file_hash is None or file_modified is None:
            raise OSError("Failed to read file")
        text = self.document_reader.read_file(file_path)
        if text is None:
            raise OSError("Failed to read document")
        if not text.strip():
            raise ValueError("Document has no extractable text content")
        if self.hasher.file_hash(file_path)[0] != file_hash:
            raise OSError("The document changed while being read")
        if not auto_detect and not 0 <= overlap < chunk_chars:
            raise ValueError("Overlap must be smaller than the chunk size")

        if auto_detect:
            with st.spinner(f"🤖 Analyzing {source_key} with AI..."):
                doc_type = self.document_analyzer.detect_document_type(text, source_key)
                language = self.document_analyzer.detect_language(text)
                adaptive_chunk, adaptive_overlap = self.document_analyzer.get_adaptive_chunk_params(
                    doc_type, language
                )
                self._show_detection_results(
                    source_key, doc_type, language, adaptive_chunk, adaptive_overlap
                )
                if self.use_token_chunking and self.token_chunker and self.chunk_optimizer:
                    max_tokens = self.chunk_optimizer.get_optimal_chunk_size(
                        self.settings.generation_model
                    )
                    chunk_results = self.token_chunker.adaptive_chunk(
                        text, doc_type=doc_type, max_tokens=max_tokens
                    )
                    chunks = [c['text'] for c in chunk_results]
                    st.caption(f"🎯 Token-based chunking: {len(chunks)} chunks, max {max_tokens} tokens")
                else:
                    chunks = self.text_chunker.smart_chunk_text(
                        text,
                        adaptive_chunk,
                        adaptive_overlap,
                        preserve_code=(doc_type == "technical"),
                    )
        else:
            doc_type = "general"
            language = "english"
            chunks = self.text_chunker.chunk_text(text, chunk_chars, overlap)

        chunks = [c for c in chunks if c and c.strip()]
        if not chunks:
            raise ValueError("Document produced no indexable chunks")

        doc_keywords: List[str] = []
        if auto_detect:
            try:
                text_sample = text[:3000] if len(text) > 3000 else text
                doc_keywords = self.query_analyzer.extract_keywords(text_sample, max_keywords=10)
                st.caption(f"🔑 Extracted keywords: {', '.join(doc_keywords[:5])}...")
            except Exception as e:
                logger.warning(f"Keyword extraction failed for {source_key}: {e}")

        keywords_str = ",".join(doc_keywords) if doc_keywords else ""
        now_iso = datetime.now().isoformat()
        file_docs: list[ChunkRow] = []
        for idx, chunk in enumerate(chunks):
            file_docs.append(
                {
                    "source": source_key,
                    "chunk": chunk,
                    "timestamp": now_iso,
                    "content_hash": file_hash,
                    "doc_type": doc_type if auto_detect else "general",
                    "language": language if auto_detect else "english",
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "file_modified": file_modified,
                    "doc_keywords": keywords_str,
                }
            )

        if self.deduplicator:
            self.deduplicator.reset()
            file_docs = self.deduplicator.deduplicate_by_content(file_docs)
        with st.spinner(f"Generating embeddings for {source_key} ({len(file_docs)} chunks)..."):
            vectors = self.embedding_service.embed_texts([doc["chunk"] for doc in file_docs])
        embeddings = np.asarray(vectors, dtype=np.float32)
        if embeddings.shape != (len(file_docs), 768) or not np.isfinite(embeddings).all():
            raise ValueError("Invalid or incomplete embeddings")
        if self.deduplicator:
            file_docs, embeddings = self.deduplicator.deduplicate_by_similarity(file_docs, embeddings)
        if not file_docs or len(embeddings) != len(file_docs):
            raise ValueError("No valid chunks remained after deduplication")
        for index, doc in enumerate(file_docs):
            doc["chunk_index"] = index
            doc["total_chunks"] = len(file_docs)
        return file_docs, embeddings

    def index_documents(
        self,
        files: List[Path],
        chunk_chars: int = 1200,
        overlap: int = 200,
        auto_detect: bool = True,
    ) -> IndexingResult:
        """Replace validated documents together, preserving failed and untouched sources."""
        result = IndexingResult()
        self.last_result = result
        if not files:
            st.warning("No files to index")
            return result

        key = self.incremental_indexer.get_source_key
        try:
            new, changed = self.incremental_indexer.filter_changed_files(files)
        except Exception as error:
            logger.exception("Failed to read primary index")
            result.failed_files = {key(path): str(error) for path in files}
            st.error(f"Could not read the document index. No updates were attempted. {error}")
            return result

        pending = {key(path): path for path in new + changed}
        result.unchanged_files = [key(path) for path in files if key(path) not in pending]
        if pending:
            st.info(f"Processing {len(new)} new and {len(changed)} changed documents.")
        staged: dict[str, tuple[list[ChunkRow], np.ndarray]] = {}
        for source, path in pending.items():
            try:
                with st.spinner(f"Processing {source}..."):
                    staged[source] = self._stage_file(path, source, chunk_chars, overlap, auto_detect)
            except Exception as error:
                result.failed_files[source] = str(error)
                st.error(f"Could not index {source}. {error}")

        change: SourceReplacement | None = None
        if staged:
            try:
                change = self._commit_staged_files(staged)
            except Exception as error:
                logger.exception("Primary index commit could not be confirmed")
                result.failed_files.update({source: str(error) for source in staged})
                st.error(f"Could not confirm the document index update. Retry indexing. {error}")
                if self.hybrid_search and self.hybrid_search.is_sync_needed():
                    result.secondary_index_synced = False
                    result.secondary_index_error = "Text search needs verification"
                return result
            result.indexed_files = [key(path) for path in new if key(path) in staged]
            result.updated_files = [key(path) for path in changed if key(path) in staged]
            result.chunks_indexed = len(change.added_rows)

        self._synchronize(change, result)
        if result.failed_files:
            st.warning(
                f"Indexed {len(staged)} documents. {len(result.failed_files)} failed. "
                f"{len(result.unchanged_files)} unchanged."
            )
        elif result.ok:
            if not change:
                st.success(f"All {len(files)} documents are up to date.")
            else:
                st.success(f"Indexed {len(staged)} documents with {result.chunks_indexed} chunks.")
                if auto_detect:
                    stats: dict[str, int] = {}
                    for docs, _ in staged.values():
                        kind = docs[0].get("doc_type", "general")
                        stats[kind] = stats.get(kind, 0) + 1
                    st.info("Document types detected: " + ", ".join(
                        f"{kind.capitalize()} ({count})" for kind, count in stats.items()
                    ))
        return result

    def _synchronize(self, change: SourceReplacement | None, result: IndexingResult) -> None:
        if not self.settings.hybrid_search_enabled:
            return
        if self.hybrid_search is None:
            self._open_secondary_index()
        try:
            if not self.hybrid_search:
                raise RuntimeError(self.secondary_error or "Text search is unavailable")
            if change or self.hybrid_search.is_sync_needed():
                result.secondary_index_recovered = self.hybrid_search.synchronize(change)
        except Exception as error:
            logger.warning("Text search synchronization failed: %s", error)
            result.secondary_index_synced = False
            result.secondary_index_error = str(error)
            st.warning(
                f"Text search is out of sync. Run indexing again to repair it. {error}"
            )

    def _show_detection_results(self, filename: str, doc_type: str, language: str, 
                               chunk_size: int, overlap: int):
        """Display document detection results."""
        type_emoji = self.settings.doc_type_params.get(doc_type, self.settings.doc_type_params["general"])["emoji"]
        
        lang_emoji = {
            "english": "🇬🇧",
            "chinese_simplified": "🇨🇳",
            "chinese_traditional": "🇹🇼",
            "mixed": "🌐",
            "unknown": "❓"
        }.get(language, "❓")
        
        st.caption(f"{type_emoji} Detected: {doc_type.upper()} document in {lang_emoji} {language}")
        st.caption(f"📊 Using adaptive settings: chunk={chunk_size}, overlap={overlap}")

    def _commit_staged_files(
        self, staged_by_source: dict[str, tuple[list[ChunkRow], np.ndarray]]
    ) -> SourceReplacement:
        """Cluster staged chunks and publish them without deleting old versions first."""
        all_docs: list[ChunkRow] = []
        embedding_blocks: List[np.ndarray] = []
        for docs, emb_arr in staged_by_source.values():
            all_docs.extend(docs)
            embedding_blocks.append(emb_arr)

        embeddings_array = np.vstack(embedding_blocks)

        if len(all_docs) > 2:
            with st.spinner("🎯 Clustering documents for optimized search..."):
                try:
                    self.clusterer.fit(embeddings_array)
                    cluster_ids, cluster_distances = self.clusterer.predict(embeddings_array)
                    cluster_info = self.clusterer.get_cluster_info()
                    st.caption(f"📊 Created {cluster_info['n_clusters']} document clusters for smart search")
                except Exception as e:
                    logger.warning(f"Clustering failed: {e}")
                    cluster_ids = np.zeros(len(all_docs), dtype=int)
                    cluster_distances = np.zeros(len(all_docs))
        else:
            cluster_ids = np.zeros(len(all_docs), dtype=int)
            cluster_distances = np.zeros(len(all_docs))

        rows_by_source: dict[str, list[ChunkRow]] = {}
        offset = 0
        for source, (docs, vectors) in staged_by_source.items():
            for idx, doc in enumerate(docs):
                doc.update(
                    vector=vectors[idx].tolist(),
                    page_number=0,
                    section_header="",
                    cluster_id=int(cluster_ids[offset + idx]),
                    cluster_distance=float(cluster_distances[offset + idx]),
                )
            rows_by_source[source] = docs
            offset += len(docs)

        return self.db_manager.replace_source_documents(rows_by_source)
