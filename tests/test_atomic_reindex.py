"""Exercise real LanceDB and Tantivy stores with deterministic local embeddings."""

import os
from pathlib import Path
import subprocess
import sys
from typing import Generator
from unittest.mock import patch

from lancedb.merge import LanceMergeInsertBuilder
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.config import get_settings
from src.core.database import DatabaseManager, ChunkRow
from src.core.hybrid_search import HybridSearch
from src.core.indexer import DocumentIndexer, IndexingResult
from tests.test_incremental_indexing import LocalEmbeddings, create_test_file

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def docs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path, None, None]:
    folder = tmp_path / "documents"
    folder.mkdir()
    monkeypatch.chdir(tmp_path)
    with patch.multiple(
        get_settings(),
        documents_folder=str(folder),
        db_dir=str(tmp_path / "db"),
        hybrid_search_enabled=True,
        enable_chat_history=False,
        default_locale="en",
    ), patch("src.core.cache._shared_embedding_cache", None):
        yield folder


def stack() -> tuple[DatabaseManager, DocumentIndexer, HybridSearch]:
    db = DatabaseManager()
    indexer = DocumentIndexer(db_manager=db, embedding_service=LocalEmbeddings())
    assert indexer.hybrid_search is not None
    return db, indexer, indexer.hybrid_search


def chunks(search: HybridSearch, query: str, mode: str = "keyword") -> list[str]:
    results, stats = search.search(query, k=100, search_mode=mode)
    assert "error" not in stats
    return [] if results.empty else list(results["chunk"])


def test_single_source_failures_do_not_erase_the_only_document(docs: Path) -> None:
    path = docs / "only.txt"
    old = "alpha original version"
    create_test_file(path, old)
    db, indexer, search = stack()
    assert indexer.index_documents([path], auto_detect=False).ok
    revision = db.revision()

    def failure() -> None:
        with patch.object(st, "success") as success, patch.object(st, "error") as error:
            result = indexer.index_documents([path], auto_detect=False)
            assert not result.ok and set(result.failed_files) == {path.name}
            assert error.called and not success.called
        assert db.revision() == revision
        assert chunks(search, "alpha") == [old]
        assert chunks(search, old, "vector") == [old]

    path.write_text("   \n")
    failure()
    path.unlink()
    failure()
    path.write_text("omega replacement")
    with patch.object(indexer.document_reader, "read_file", side_effect=OSError("read failed")):
        failure()
    for malformed in ([], [[1.0]], [[0.0] * 768], [[float("nan")] * 768], [[1.0] * 768] * 2):
        with patch.object(LocalEmbeddings, "embed_texts", return_value=malformed):
            failure()
    with patch.object(LanceMergeInsertBuilder, "execute", side_effect=OSError("disk full")):
        failure()

    restarted, ready, recovered = stack()
    assert chunks(recovered, "alpha") == [old]
    update = ready.index_documents([path], auto_detect=False)
    assert update.ok and update.updated_files == [path.name]
    assert restarted.revision().version == revision.version + 1
    assert chunks(recovered, "omega") == ["omega replacement"]
    assert not chunks(recovered, "alpha")
    repeat = ready.index_documents([path], auto_detect=False)
    assert repeat.ok and repeat.unchanged_files == [path.name]
    assert restarted.revision().version == revision.version + 1
    assert restarted.revision().count == recovered.tantivy_index.count_documents() == 1


def test_read_error_never_resets_or_overwrites_a_table(docs: Path) -> None:
    source = docs / "only.txt"
    create_test_file(source, "old")
    db, indexer, search = stack()
    assert indexer.index_documents([source], auto_detect=False).ok
    before = db.revision()
    source.write_text("new")
    with patch.object(db, "read_rows", side_effect=OSError("LanceError(IO) Not found: fragment")):
        with pytest.raises(OSError):
            db.get_indexed_documents()
        with patch.object(st, "success") as success:
            assert not indexer.index_documents([source], auto_detect=False).ok
            assert not success.called
    assert db.revision() == before
    assert chunks(search, "old") == ["old"]


def test_partial_batch_with_same_names_quotes_and_many_chunks(docs: Path) -> None:
    a, b, c = docs / "a's" / "report.txt", docs / "b" / "report.txt", docs / "notes.txt"
    files = [a, b, c]
    for path, content in zip(files, ["alpha", "beta", "keep"]):
        create_test_file(path, content)
    db, indexer, search = stack()
    assert indexer.index_documents(files, auto_detect=False).ok
    previous = db.revision()
    unchanged = db.read_rows(["id", "source", "chunk"], "source = 'notes.txt'")
    a.write_text("".join(f"word{i:04d} " for i in range(15)))
    b.write_text("outage")
    provider = LocalEmbeddings()

    def embed(texts: list[str]) -> list[list[float]]:
        if "outage" in texts:
            raise RuntimeError("offline")
        return provider.embed_texts(texts)

    with patch.object(indexer.embedding_service, "embed_texts", side_effect=embed), patch.object(
        st, "success"
    ) as success:
        partial = indexer.index_documents(files, chunk_chars=9, overlap=0, auto_detect=False)
        assert not partial.ok and not success.called
        assert partial.updated_files == ["a's/report.txt"]
        assert partial.unchanged_files == ["notes.txt"]
        assert set(partial.failed_files) == {"b/report.txt"}
        assert partial.chunks_indexed == 15
    assert db.revision().version == previous.version + 1
    assert db.read_rows(["id", "source", "chunk"], "source = 'notes.txt'") == unchanged
    assert db.revision().count == search.tantivy_index.count_documents() == 17
    assert chunks(search, "beta") == ["beta"]
    assert chunks(search, "keep") == ["keep"]
    assert not chunks(search, "alpha")
    assert not chunks(search, "outage")
    assert [s.strip() for s in chunks(search, "word0014")] == ["word0014"]

    a.write_text("final")
    b.write_text("recovered")
    restarted, ready, repaired = stack()
    assert ready.index_documents(files, auto_detect=False).ok
    assert restarted.revision().version == previous.version + 2
    assert restarted.revision().count == repaired.tantivy_index.count_documents() == 3
    assert not chunks(repaired, "word0014")
    assert not chunks(repaired, "beta")
    for mode in ["vector", "hybrid", "keyword"]:
        assert chunks(repaired, "recovered", mode)[0] == "recovered"
    assert set(ready.index_documents(files, auto_detect=False).unchanged_files) == {
        "a's/report.txt", "b/report.txt", "notes.txt",
    }


@pytest.mark.parametrize("failure", ["writer", "receipt", "crash", "acknowledgement"])
def test_interrupted_sync_survives_restart_and_unchanged_retry(docs: Path, failure: str) -> None:
    source, keep = docs / "main.txt", docs / "keep.txt"
    create_test_file(source, "alpha")
    create_test_file(keep, "sibling")
    db, indexer, search = stack()
    assert indexer.index_documents([source, keep], auto_detect=False).ok
    revision = db.revision()
    source.write_text("omega")
    if failure == "crash":
        # Exit without any Python cleanup or error handler, after the Lance commit.
        code = """
import os
from pathlib import Path
from unittest.mock import patch
from src.core.indexer import DocumentIndexer
from tests.test_incremental_indexing import LocalEmbeddings
indexer = DocumentIndexer(embedding_service=LocalEmbeddings())
with patch.object(indexer.hybrid_search, "synchronize", side_effect=lambda change: os._exit(71)):
    indexer.index_documents([Path(os.environ["DOCUMENTS_FOLDER"]) / "main.txt"], auto_detect=False)
"""
        env = {
            **os.environ, "DB_DIR": db.settings.db_dir, "DOCUMENTS_FOLDER": str(docs),
            "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
            "HYBRID_SEARCH_ENABLED": "true",
        }
        process = subprocess.run([sys.executable, "-c", code], env=env, timeout=90)
        assert process.returncode == 71
    elif failure == "acknowledgement":
        commit = db.replace_source_documents

        def lost_ack(rows: dict[str, list[ChunkRow]]) -> None:
            commit(rows)
            raise OSError("missing commit acknowledgement")

        with patch.object(db, "replace_source_documents", side_effect=lost_ack), patch.object(
            st, "error"
        ) as error, patch.object(st, "success") as success:
            result = indexer.index_documents([source], auto_detect=False)
            assert not result.ok and not success.called
            assert "preserved" not in str(error.call_args)
    else:
        if failure == "receipt":
            search.sync_state_path.unlink()
            search.sync_state_path.mkdir()  # A regular file cannot replace this path.
        with patch.object(st, "success") as success, patch.object(st, "warning") as warning:
            if failure == "writer":
                with patch.object(search.tantivy_index, "replace_documents", side_effect=OSError("busy")):
                    result = indexer.index_documents([source], auto_detect=False)
            else:
                result = indexer.index_documents([source], auto_detect=False)
            assert result.updated_files == [source.name]
            assert not result.ok and not result.secondary_index_synced
            assert result.secondary_index_error and warning.called and not success.called

    restarted, ready, stale = stack()
    assert restarted.revision().version == revision.version + 1
    assert stale.is_sync_needed()
    results, stats = stale.search("alpha", search_mode="keyword")
    assert results.empty and stats.get("secondary_index_stale")
    assert chunks(stale, "omega", "vector")[0] == "omega"
    if failure == "receipt":
        stale.sync_state_path.rmdir()
    retry = ready.index_documents([source, keep], auto_detect=False)
    assert retry.ok and retry.secondary_index_recovered and retry.chunks_indexed == 0
    assert not stale.is_sync_needed()
    assert restarted.revision().count == stale.tantivy_index.count_documents() == 2
    assert chunks(stale, "omega") == ["omega"]
    assert chunks(stale, "sibling") == ["sibling"]
    assert not chunks(stale, "alpha")


def test_legacy_int64_keys_round_trip_through_all_search_modes(docs: Path) -> None:
    path = docs / "large.txt"
    create_test_file(path, "replacement")
    db, indexer, search = stack()
    provider = LocalEmbeddings()
    # Adjacent keys above float64 integer precision must remain distinct, including
    # when a DataFrame is combined with keyword hits by reciprocal rank fusion.
    old_id = 1_800_000_000_000_000_123
    keep_id = old_id + 1
    db.add_documents([
        {"id": old_id, "source": path.name, "chunk": "old", "vector": provider.embed_query("old")},
        {"id": keep_id, "source": "sibling.txt", "chunk": "keep", "vector": provider.embed_query("keep")},
    ])

    def find_id(query: str, mode: str) -> int:
        results, stats = search.search(query, k=2, search_mode=mode)
        assert "error" not in stats and results["chunk"].iloc[0] == query
        return int(results["id"].iloc[0])

    for mode in ("keyword", "vector", "hybrid"):
        assert find_id("old", mode) == old_id
        assert find_id("keep", mode) == keep_id
    assert indexer.index_documents([path], auto_detect=False).ok
    for mode in ("keyword", "vector", "hybrid"):
        assert find_id("keep", mode) == keep_id
        assert find_id("replacement", mode) == keep_id + 1
    assert not chunks(search, "old")


def test_legacy_and_recreated_table_cannot_reuse_old_receipt(docs: Path) -> None:
    path = docs / "main.txt"
    create_test_file(path, "alpha")
    db, indexer, search = stack()
    assert indexer.index_documents([path], auto_detect=False).ok
    previous = db.revision()
    search.sync_state_path.unlink()  # Legacy Tantivy installations have no receipt.
    assert chunks(search, "alpha") == ["alpha"]
    assert not search.is_sync_needed()
    assert db.clear_index()
    path.write_text("beta")
    with patch.object(get_settings(), "hybrid_search_enabled", False):
        vector_only = DocumentIndexer(db_manager=db, embedding_service=LocalEmbeddings())
        assert vector_only.index_documents([path], auto_detect=False).ok
    assert db.revision().version == previous.version and db.revision().count == previous.count
    _, ready, stale = stack()
    assert stale.is_sync_needed()
    assert ready.index_documents([path], auto_detect=False).secondary_index_recovered
    assert chunks(stale, "beta") == ["beta"]
    assert not chunks(stale, "alpha")


def test_documents_button_preserves_error_and_allows_retry(docs: Path) -> None:
    path = docs / "single.txt"
    create_test_file(path, "initial")
    with patch("src.core.indexer.EmbeddingService", LocalEmbeddings):
        app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=30).run()
        assert not app.exception
        next(box for box in app.checkbox if "Auto-detect" in box.label).uncheck().run()

        def click_index() -> IndexingResult:
            next(button for button in app.button if "Index Documents" in button.label).click().run()
            assert not app.exception
            result = app.session_state["last_index_result"]
            assert isinstance(result, IndexingResult)
            return result

        assert click_index().ok
        path.write_text(" ")
        assert not click_index().ok
        assert any(path.name in error.value for error in app.error)
        assert not any("Indexed" in message.value for message in app.success)
        path.write_text("replacement")
        assert click_index().updated_files == [path.name]
        assert not app.error
