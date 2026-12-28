#!/usr/bin/env python3
"""Test script to verify document indexing fixes."""

from contextlib import contextmanager
from tempfile import TemporaryDirectory
from typing import Generator
from unittest.mock import patch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_settings
from src.core import DocumentIndexer, DatabaseManager
from tests.test_incremental_indexing import LocalEmbeddings


@contextmanager
def sandbox() -> Generator[DocumentIndexer, None, None]:
    """Never clear an existing database or write fixtures into a user's documents."""
    with TemporaryDirectory() as root, patch.multiple(
        get_settings(), db_dir=str(Path(root) / "db"), documents_folder=str(Path(root) / "docs")
    ):
        yield DocumentIndexer(db_manager=DatabaseManager(), embedding_service=LocalEmbeddings())


def scan_fixtures(indexer: DocumentIndexer) -> list[Path]:
    """Test that all documents are found including markdown files."""
    print("=" * 60)
    print("Testing Document Scanning")
    print("=" * 60)
    
    settings = get_settings()
    
    # Create test documents if they don't exist
    docs_folder = settings.get_documents_path()
    
    # Create test files
    test_files: list[tuple[str, str | bytes]] = [
        ("test1.docx", b"Test DOCX content"),
        ("test2.pdf", b"Test PDF content"),
        ("test3.md", "# Test Markdown\nThis is a test"),
        ("test4.txt", "Test text file"),
        ("subfolder/test5.docx", b"Test DOCX in subfolder"),
        ("subfolder/test_sample.md", "# Sample Markdown\nThis is a sample"),
    ]
    
    print(f"\nDocuments folder: {docs_folder}")
    print("\nCreating test files:")
    for file_path, content in test_files:
        full_path = docs_folder / file_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        if isinstance(content, str):
            full_path.write_text(content)
        else:
            full_path.write_bytes(content)
        print(f"  ✓ Created: {file_path}")
    
    # Scan documents
    print("\nScanning for documents...")
    found_files = indexer.scan_documents_folder()
    
    print(f"\nFound {len(found_files)} files:")
    for f in found_files:
        rel_path = f.relative_to(docs_folder)
        print(f"  - {rel_path}")
    
    # Verify all test files are found
    expected_count = 6  # All 6 test files
    assert len(found_files) >= expected_count, f"Expected at least {expected_count} files, found {len(found_files)}"
    
    # Check that markdown files are found
    md_files = [f for f in found_files if f.suffix.lower() == '.md']
    assert len(md_files) >= 2, f"Expected at least 2 markdown files, found {len(md_files)}"
    
    print(f"\n✅ Document scanning test passed!")
    print(f"   - Total files found: {len(found_files)}")
    print(f"   - Markdown files found: {len(md_files)}")
    
    return found_files


def test_document_scanning() -> None:
    with sandbox() as indexer:
        scan_fixtures(indexer)


def test_document_name_preservation() -> None:
    """Index supported text fixtures and verify the stored paths and explicit reset."""
    with sandbox() as indexer:
        files = [path for path in scan_fixtures(indexer) if path.suffix in {".md", ".txt"}]
        result = indexer.index_documents(files, auto_detect=False)
        assert result.ok
        assert set(indexer.incremental_indexer.get_indexed_files()) == {
            "test3.md", "test4.txt", "subfolder/test_sample.md"
        }
        assert indexer.db_manager.clear_index()
        assert not indexer.incremental_indexer.get_indexed_files()
        assert indexer.index_documents(files, auto_detect=False).ok
        assert len(indexer.incremental_indexer.get_indexed_files()) == len(files)
    print("✅ Document name preservation test passed!")


def main():
    """Run all tests."""
    print("\n🔍 DOCUMENT INDEXING TEST SUITE")
    print("================================\n")
    
    try:
        # Test 1: Document scanning
        test_document_scanning()
        
        # Test 2: Name preservation
        test_document_name_preservation()
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS PASSED!")
        print("=" * 60)
        
        print("\nSummary:")
        print("1. Document scanning: ✅ All file types detected")
        print("2. Name preservation: ✅ Original names preserved")
        print("\nThe indexing issues have been fixed:")
        print("- Now recursively scans subdirectories")
        print("- Properly detects all supported file types")
        print("- Preserves original document names/paths")
        
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()