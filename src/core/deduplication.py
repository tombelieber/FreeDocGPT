"""
Content-based change detection and deduplication using xxHash and Faiss
Optimized for M1 Mac with NEON SIMD acceleration
"""

import logging
import hashlib
from typing import List, Set, Optional, Tuple, TypedDict
from pathlib import Path
from datetime import datetime

import xxhash
import numpy as np
import faiss

from .database import ChunkRow, DatabaseManager
from ..config import get_settings

logger = logging.getLogger(__name__)


class DocumentHasher:
    """Fast content-based hashing for change detection."""
    
    @staticmethod
    def fast_hash(content: str | bytes) -> str:
        """
        Quick hash for change detection using xxHash.
        xxHash is optimized for ARM64 and provides 5GB/s throughput on M1.
        """
        if isinstance(content, str):
            content = content.encode('utf-8')
        return xxhash.xxh64(content).hexdigest()
    
    @staticmethod
    def secure_hash(content: str | bytes) -> str:
        """
        Cryptographic hash for verification when needed.
        Use for critical deduplication or integrity checks.
        """
        if isinstance(content, str):
            content = content.encode('utf-8')
        return hashlib.sha256(content).hexdigest()
    
    @staticmethod
    def file_hash(file_path: Path) -> Tuple[str, datetime] | Tuple[None, None]:
        """
        Generate hash for a file and get modification time.
        Returns (content_hash, modification_time)
        """
        try:
            with open(file_path, 'rb') as f:
                content = f.read()
            
            content_hash = xxhash.xxh64(content).hexdigest()
            mod_time = datetime.fromtimestamp(file_path.stat().st_mtime).replace(microsecond=0)
            
            return content_hash, mod_time
            
        except Exception as e:
            logger.error(f"Failed to hash file {file_path}: {e}")
            return None, None


class ChunkDeduplicator:
    """Deduplicate chunks using Faiss for similarity detection."""
    
    def __init__(self, threshold: float = 0.95, embedding_dim: int = 768):
        """
        Initialize deduplicator with similarity threshold.
        
        Args:
            threshold: Similarity threshold (0-1). Higher = more similar required for dedup
            embedding_dim: Dimension of embeddings
        """
        self.threshold = threshold
        self.embedding_dim = embedding_dim
        
        # Use IndexFlatIP for inner product similarity
        # Faiss-CPU is optimized for ARM64 NEON instructions
        self.index = faiss.IndexFlatIP(embedding_dim)
        
        # Track unique chunks
        self.unique_hashes: Set[str] = set()
        self.unique_embeddings: List[np.ndarray] = []
        
    def deduplicate_by_content(self, chunks: List[ChunkRow]) -> List[ChunkRow]:
        """
        Remove exact duplicate chunks based on content hash.
        
        Args:
            chunks: List of chunk dictionaries with 'chunk' field
        
        Returns:
            List of unique chunks
        """
        unique_chunks: list[ChunkRow] = []
        seen_hashes: set[str] = set()
        
        for chunk_data in chunks:
            content = chunk_data.get('chunk', '')
            content_hash = DocumentHasher.fast_hash(content)
            
            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                chunk_data.setdefault('content_hash', content_hash)  # Preserve the source file fingerprint.
                unique_chunks.append(chunk_data)
            else:
                logger.debug(f"Removed duplicate chunk with hash {content_hash}")
        
        logger.info(f"Content deduplication: {len(chunks)} -> {len(unique_chunks)} chunks")
        return unique_chunks
    
    def deduplicate_by_similarity(
        self,
        chunks: List[ChunkRow],
        embeddings: np.ndarray
    ) -> Tuple[List[ChunkRow], np.ndarray]:
        """
        Remove near-duplicate chunks based on embedding similarity.
        Uses Faiss for efficient similarity search.
        
        Args:
            chunks: List of chunk dictionaries
            embeddings: Numpy array of embeddings (n_chunks x embedding_dim)
        
        Returns:
            Tuple of (unique_chunks, unique_embeddings)
        """
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of chunks must match number of embeddings")
        
        unique_chunks: list[ChunkRow] = []
        unique_embeddings: list[np.ndarray] = []
        
        # Ensure embeddings are float32 and C-contiguous for FAISS
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        for chunk_data, embedding in zip(chunks, embeddings):
            embedding = np.ascontiguousarray(embedding.reshape(1, -1), dtype=np.float32)
            
            if self.index.ntotal > 0:
                # Search for similar embeddings
                D, _ = self.index.search(embedding, 1)
                similarity = D[0][0]
                
                if similarity < self.threshold:
                    # Not similar enough to existing chunks
                    unique_chunks.append(chunk_data)
                    unique_embeddings.append(embedding)
                    self.index.add(embedding)
                else:
                    logger.debug(f"Removed near-duplicate chunk (similarity: {similarity:.3f})")
            else:
                # First chunk, always unique
                unique_chunks.append(chunk_data)
                unique_embeddings.append(embedding)
                self.index.add(embedding)
        
        vectors = np.vstack(unique_embeddings) if unique_embeddings else embeddings[:0]
        logger.info(f"Similarity deduplication: {len(chunks)} -> {len(unique_chunks)} chunks")
        return unique_chunks, vectors

    def reset(self):
        """Reset the deduplicator index."""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.unique_hashes.clear()
        self.unique_embeddings.clear()


class IndexedFile(TypedDict):
    chunk_count: int
    timestamp: str
    content_hash: str | None
    file_modified: datetime | None


class IncrementalIndexer:
    """Handle incremental indexing with change detection."""
    
    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        """Initialize incremental indexer."""
        self.db_manager = db_manager or DatabaseManager()
        self.settings = get_settings()
        self.hasher = DocumentHasher()
        
    def get_indexed_files(self) -> dict[str, IndexedFile]:
        """Read only the fields used for classification. Never reset a table on I/O errors."""
        rows = self.db_manager.read_rows(["source", "timestamp", "content_hash", "file_modified"])
        indexed: dict[str, IndexedFile] = {}
        for row in rows:
            source = row["source"]
            if source not in indexed:
                indexed[source] = {
                    "chunk_count": 0,
                    "timestamp": row["timestamp"],
                    "content_hash": row.get("content_hash"),
                    "file_modified": row.get("file_modified"),
                }
            info = indexed[source]
            info["chunk_count"] += 1
            # An incomplete or mixed legacy version must not pass the unchanged check.
            if info["content_hash"] != row.get("content_hash"):
                info["content_hash"] = None
        return indexed

    def get_source_key(self, file_path: Path) -> str:
        """Preserve the relative path used by the scanner, including subdirectories."""
        folder = Path(self.settings.documents_folder)
        try:
            return file_path.relative_to(folder).as_posix()
        except ValueError:
            resolved = file_path.resolve()
            return resolved.relative_to(folder.resolve()).as_posix() if resolved.is_relative_to(
                folder.resolve()
            ) else resolved.as_posix()

    def needs_reindexing(self, file_path: Path, indexed_info: IndexedFile) -> bool:
        current_hash, modified = self.hasher.file_hash(file_path)
        previous_modified = indexed_info["file_modified"]
        return (
            current_hash is None
            or current_hash != indexed_info["content_hash"]
            or (modified is not None and previous_modified is not None and modified > previous_modified)
        )

    def filter_changed_files(self, files: List[Path]) -> Tuple[List[Path], List[Path]]:
        """Include unreadable changed paths so staging can report their failure."""
        indexed = self.get_indexed_files()
        new_files: list[Path] = []
        changed_files: list[Path] = []
        for path in files:
            source = self.get_source_key(path)
            if source not in indexed:
                new_files.append(path)
            elif self.needs_reindexing(path, indexed[source]):
                changed_files.append(path)
        return new_files, changed_files

    def remove_old_chunks(self, source: str) -> None:
        """Explicit source removal only. Reindexing uses the atomic replacement path."""
        self.db_manager.delete_by_source(source)
