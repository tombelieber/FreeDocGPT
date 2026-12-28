#!/usr/bin/env python3
"""
Test script for incremental indexing with change detection.
Verifies that unchanged files are skipped and changed files are re-indexed.
"""

import os
import time
from pathlib import Path
import tempfile
import hashlib
from unittest.mock import patch

# Set up environment
os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"
os.environ["STREAMLIT_SERVER_PORT"] = "8502"

from src.core.indexer import DocumentIndexer
from src.core.database import DatabaseManager
from src.config import get_settings

def create_test_file(path: Path, content: str):
    """Create a test file with specific content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"  ✓ Created: {path.name}")

def modify_file(path: Path, new_content: str):
    """Modify a file's content."""
    time.sleep(0.1)  # Ensure modification time is different
    with open(path, 'w', encoding='utf-8') as f:
        f.write(new_content)
    print(f"  ✓ Modified: {path.name}")

class LocalEmbeddings:
    """Exercise real indexing without requiring an Ollama server."""
    model_name = "test-shake768"

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[v / 128 - 1 for v in hashlib.shake_256(text.encode()).digest(768)] for text in texts]


def test_incremental_indexing():
    with tempfile.TemporaryDirectory() as folder, patch.multiple(
        get_settings(), db_dir=str(Path(folder) / "db"), documents_folder=str(Path(folder) / "documents")
    ):
        db_manager = DatabaseManager()
        indexer = DocumentIndexer(db_manager=db_manager, embedding_service=LocalEmbeddings())
        test_dir = Path(folder) / "documents"
        test_dir.mkdir()
        # Step 1: Create initial test files
        print("\n1️⃣ Creating initial test files...")
        test_files = [
            (test_dir / "doc1.txt", "This is document 1 - original content"),
            (test_dir / "doc2.md", "# Document 2\n\nOriginal markdown content"),
            (test_dir / "doc3.txt", "Document 3 - will remain unchanged"),
        ]
        
        for path, content in test_files:
            create_test_file(path, content)
        
        # Step 2: Initial indexing
        print("\n2️⃣ Initial indexing (should index all 3 files)...")
        print("-" * 40)
        
        # Require a fresh, isolated index
        assert not indexer.incremental_indexer.get_indexed_files()
        
        # Index the files
        files = list(test_dir.glob("*"))
        with patch("ollama.generate", side_effect=ConnectionError("Offline analyzer")):
            assert indexer.index_documents(files).ok
        
        # Get indexed documents
        indexed = indexer.incremental_indexer.get_indexed_files()
        assert set(indexed) == {"doc1.txt", "doc2.md", "doc3.txt"}
        assert indexer.incremental_indexer.filter_changed_files(files) == ([], [])
        print(f"\nIndexed files: {len(indexed)}")
        for source in indexed:
            print(f"  - {source}")
        
        # Step 3: Re-index without changes (should skip all)
        print("\n3️⃣ Re-indexing without changes (should skip all)...")
        print("-" * 40)
        with patch("ollama.generate", side_effect=ConnectionError("Offline analyzer")):
            assert indexer.index_documents(files).ok
        
        # Step 4: Modify one file and add a new one
        print("\n4️⃣ Modifying doc1.txt and adding doc4.txt...")
        modify_file(test_files[0][0], "This is document 1 - MODIFIED content!")
        create_test_file(test_dir / "doc4.txt", "This is a new document 4")
        
        # Step 5: Re-index with changes
        print("\n5️⃣ Re-indexing with changes...")
        print("Expected: 1 new, 1 changed, 2 unchanged")
        print("-" * 40)
        files = list(test_dir.glob("*"))
        with patch("ollama.generate", side_effect=ConnectionError("Offline analyzer")):
            assert indexer.index_documents(files).ok
        
        # Verify final state
        indexed = indexer.incremental_indexer.get_indexed_files()
        assert set(indexed) == {"doc1.txt", "doc2.md", "doc3.txt", "doc4.txt"}
        assert indexer.incremental_indexer.filter_changed_files(files) == ([], [])
        assert indexed["doc1.txt"]["content_hash"] == indexer.hasher.file_hash(test_files[0][0])[0]
        print(f"\nFinal indexed files: {len(indexed)}")
        for source, info in indexed.items():
            print(f"  - {source}: {info['chunk_count']} chunks")
        
        print("\n✅ Incremental indexing test completed successfully!")
        
if __name__ == "__main__":
    test_incremental_indexing()