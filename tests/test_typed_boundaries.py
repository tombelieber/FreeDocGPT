"""Regression checks for service boundaries previously accepting ambiguous values."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from src.core.async_processor import AsyncDocumentProcessor
from src.core.chat import ChatService
from src.core.chat_content import response_content
from src.core.chat_history import ChatHistoryManager
from src.core.reranker import Reranker
from src.core.vision_chat import VisionChatService


@pytest.mark.parametrize("chunk", [
    "reply", b"reply", SimpleNamespace(message=SimpleNamespace(content="reply")),
    SimpleNamespace(response="reply"), {"message": {"content": "reply"}},
    {"response": "reply"}, {"content": "reply"}, {"text": "reply"},
    {"choices": [{"delta": {"content": "reply"}}]}, {"delta": {"content": "reply"}},
    {"output": "reply"}, {"answer": "reply"}, {"generated_text": "reply"},
    {"completion": "reply"}, {"text_output": "reply"}, {"reply": "reply"},
])
def test_supported_chat_formats(chunk: object) -> None:
    assert response_content(chunk) == "reply"


def test_empty_content_and_metadata_stay_distinct() -> None:
    assert response_content({"message": {"content": "", "thinking": "internal"}}) == ""
    assert response_content({"message": {"thinking": "internal"}}) is None
    assert response_content({"choices": []}) is None
    assert response_content({"content": 7}) is None
    assert response_content(b"\xff") is None


def test_text_and_vision_streams_parse_both_ollama_formats() -> None:
    messages = [{"role": "user", "content": "question"}]
    chunks = [
        {"message": {"content": "one"}},
        SimpleNamespace(message=SimpleNamespace(content="two")),
        {"message": {"thinking": "private"}},
    ]
    with patch("ollama.chat", return_value=chunks):
        assert list(ChatService().stream_chat(messages)) == ["one", "two"]
        assert list(VisionChatService().stream_chat_with_context(messages)) == ["one", "two"]


def test_reranker_offline_respects_limit_for_all_public_methods() -> None:
    with patch("src.core.reranker.CrossEncoder", side_effect=OSError("offline")):
        reranker = Reranker("fast")
    texts = ["one", "two", "three"]
    rows = [{"chunk": text} for text in texts]
    assert reranker.rerank("query", texts) == texts
    assert reranker.rerank("query", texts, top_k=0) == []
    assert reranker.rerank("query", texts, top_k=1, return_scores=True) == [("one", 0.0)]
    assert reranker.rerank_with_metadata("query", rows, top_k=1) == rows[:1]
    assert reranker.batch_rerank(["query"], [texts], top_k=2) == [texts[:2]]


def test_async_processor_passes_keyword_arguments(tmp_path: Path) -> None:
    path = tmp_path / "document.txt"
    path.write_text("content")

    def transform(text: str, *, prefix: str) -> str:
        return prefix + text

    processor = AsyncDocumentProcessor(io_workers=1, compute_workers=1)
    results = asyncio.run(processor.process_documents([path], transform, prefix="doc-"))
    assert len(results) == 1 and results[0].success
    assert results[0].data == "doc-content"


def test_conversation_metadata_survives_save_and_reload(tmp_path: Path) -> None:
    manager = ChatHistoryManager(str(tmp_path))
    messages = [{"role": "user", "content": "sample query"}]
    identifier = manager.save_conversation(messages, "sample")
    assert identifier and manager.pin_conversation(identifier)
    assert manager.rename_conversation(identifier, "updated")
    reopened = ChatHistoryManager(str(tmp_path))
    assert reopened.list_conversations()[0]["pinned"]
    assert reopened.search_conversations("updated")[0]["id"] == identifier
    saved = reopened.load_conversation(identifier)
    assert saved and saved["messages"] == messages


def test_settings_prompt_info_is_available_on_reruns(tmp_path: Path) -> None:
    prompt = tmp_path / "base.md"
    prompt.write_text("test prompt")
    from src.config import get_settings
    with patch.object(get_settings(), "system_prompt_path", str(prompt)):
        app = AppTest.from_string(
            "from src.ui.settings_panel import render_settings_panel\nrender_settings_panel()",
            default_timeout=30,
        )
        for _ in range(2):
            app.run()
            assert not app.exception
            assert any(block.value == str(prompt) for block in app.code)
