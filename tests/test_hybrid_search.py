#!/usr/bin/env python3
"""
Test script for Phase 1 hybrid search implementation
Tests Tantivy, xxHash, Faiss, and hybrid search functionality
"""

import time
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Generator
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_settings
from src.core import DatabaseManager, DocumentIndexer, SearchService
from src.core.database import ChunkRow
from tests.test_incremental_indexing import LocalEmbeddings


@contextmanager
def indexed_service() -> Generator[SearchService, None, None]:
    with TemporaryDirectory() as root, patch.multiple(
        get_settings(), db_dir=str(Path(root) / "db"), documents_folder=str(Path(root) / "docs")
    ):
        db = DatabaseManager()
        provider = LocalEmbeddings()
        indexer = DocumentIndexer(db_manager=db, embedding_service=provider)
        path = get_settings().get_documents_path() / "sample.txt"
        path.write_text("Machine learning with Python")
        assert indexer.index_documents([path], auto_detect=False).ok
        yield SearchService(db_manager=db, embedding_service=provider)


def test_dependencies() -> None:
    """The native extensions must import and expose the APIs used for indexing."""
    import faiss
    import tantivy
    import xxhash

    assert tantivy.Index
    assert xxhash.xxh64
    assert faiss.IndexFlatIP


def test_native_search() -> None:
    """Exercise the native build on both ARM64 Macs and Linux CI workers."""
    import faiss
    import numpy as np

    vectors = np.eye(3, dtype=np.float32)
    index = faiss.IndexFlatIP(3)
    index.add(vectors)
    scores, matches = index.search(vectors, 1)
    assert matches.ravel().tolist() == [0, 1, 2]
    assert scores.ravel().tolist() == [1.0, 1.0, 1.0]


def check_arm64_optimization() -> None:
    """The standalone M1 benchmark additionally requires an ARM64 host."""
    import platform

    arch = platform.machine()
    print(f"Architecture: {arch}")
    assert arch == "arm64"
    test_native_search()


def test_tantivy_index() -> None:
    from src.core.hybrid_search import TantivyIndex

    with TemporaryDirectory() as root:
        index = TantivyIndex(Path(root))
        test_docs: list[ChunkRow] = [
            {"id": 1, "source": "doc1.txt", "chunk": "Python is a programming language",
             "doc_type": "technical", "language": "english", "chunk_index": 0},
            {"id": 2, "source": "doc2.txt", "chunk": "Machine learning with Python",
             "doc_type": "technical", "language": "english", "chunk_index": 0},
            {"id": 3, "source": "doc3.txt", "chunk": "Natural language processing",
             "doc_type": "technical", "language": "english", "chunk_index": 0},
        ]
        index.add_documents(test_docs)
        results = index.search("Python", limit=2)
        assert {hit["doc_id"] for hit in results} == {"1", "2"}
        assert all(hit["score"] > 0 and "Python" in hit["content"] for hit in results)


def test_hashes_match_text_file_bytes_and_change_detection() -> None:
    import hashlib
    import xxhash
    from src.core.deduplication import DocumentHasher

    content = "Sample 文檔"
    payload = content.encode()
    with TemporaryDirectory() as root:
        path = Path(root) / "data.txt"
        path.write_bytes(payload)
        fingerprint, modified = DocumentHasher.file_hash(path)
        assert modified is not None
        assert fingerprint == xxhash.xxh64(payload).hexdigest() == DocumentHasher.fast_hash(content)
        assert DocumentHasher.secure_hash(content) == hashlib.sha256(payload).hexdigest()
        path.write_bytes(payload + b"!")
        assert DocumentHasher.file_hash(path)[0] != fingerprint


def benchmark_xxhash_performance() -> None:
    """Compare hashing the same 1 MiB in each implementation."""
    from src.core.deduplication import DocumentHasher

    hasher = DocumentHasher()
    test_data = "a" * (1024 * 1024)
    start = time.process_time()
    for _ in range(100):
        hasher.fast_hash(test_data)
    xxhash_time = time.process_time() - start
    start = time.process_time()
    for _ in range(100):
        hasher.secure_hash(test_data)
    sha256_time = time.process_time() - start
    speedup = sha256_time / xxhash_time
    print(f"xxHash: {xxhash_time:.3f}s / SHA-256: {sha256_time:.3f}s / speedup: {speedup:.1f}x")
    assert speedup > 5


def test_faiss_deduplication() -> None:
    import numpy as np
    from src.core.deduplication import ChunkDeduplicator

    dedup = ChunkDeduplicator(threshold=0.95)
    rng = np.random.default_rng(42)
    embeddings = rng.standard_normal((10, 768)).astype(np.float32)
    embeddings[2] = embeddings[1] + rng.standard_normal(768) * 0.01
    embeddings[5] = embeddings[4] + rng.standard_normal(768) * 0.01
    chunks: list[ChunkRow] = [{"source": "doc.txt", "chunk": f"text_{i}"} for i in range(10)]
    unique_chunks, unique_embeddings = dedup.deduplicate_by_similarity(chunks, embeddings)
    assert len(unique_chunks) == len(unique_embeddings) == 8
    assert {row["chunk"] for row in unique_chunks} == {
        f"text_{i}" for i in range(10) if i not in (2, 5)
    }


def test_hybrid_search() -> None:
    """Use a real indexed document and both search paths, without a live model."""
    with indexed_service() as service:
        results, stats = service.search_similar(
            "Python", k=5, alpha=0.5, search_mode="hybrid", use_smart_filtering=False
        )
        assert results is not None and list(results["source"]) == ["sample.txt"]
        assert stats.get("mode") == "hybrid"
        assert stats.get("bm25_results") == stats.get("vector_results") == 1


def benchmark_search_latency() -> None:
    """Check warmed local search latency against a populated, isolated index."""
    with indexed_service() as service:
        query = "What is machine learning?"
        service.search_similar(query, k=5, use_smart_filtering=False)
        start = time.perf_counter()
        for _ in range(10):
            results, stats = service.search_similar(query, k=5, use_smart_filtering=False)
            assert results is not None and not results.empty and "error" not in stats
        latency_ms = (time.perf_counter() - start) * 100
        print(f"Average search latency: {latency_ms:.1f}ms")
        assert latency_ms < 100


def main():
    """Run all tests."""
    print("=" * 60)
    print("M1 Mac Hybrid Search Implementation Test Suite")
    print("=" * 60)
    
    tests = [
        ("Dependencies", test_dependencies),
        ("ARM64 Optimization", check_arm64_optimization),
        ("Tantivy Index", test_tantivy_index),
        ("xxHash Correctness", test_hashes_match_text_file_bytes_and_change_detection),
        ("xxHash Performance", benchmark_xxhash_performance),
        ("Faiss Deduplication", test_faiss_deduplication),
        ("Hybrid Search", test_hybrid_search),
        ("Search Latency", benchmark_search_latency),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"❌ {name} test crashed: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed! Phase 1 implementation successful.")
        return 0
    else:
        print(f"⚠️ {failed} test(s) failed. Review the output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())