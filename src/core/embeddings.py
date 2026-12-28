import logging
from typing import List, Optional, Protocol

import ollama
import streamlit as st

from ..config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Common contract for local, cached and Ollama embedding providers."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float] | None: ...


class EmbeddingService:
    """Handles text embedding generation."""
    
    def __init__(self, model: Optional[str] = None):
        settings = get_settings()
        self.model = model or settings.embed_model
    
    def embed_texts(self, texts: List[str], show_progress: bool = True) -> List[List[float]]:
        """Generate embeddings for text chunks."""
        try:
            embeddings: list[list[float]] = []
            
            progress_bar = st.progress(0) if show_progress else None
            
            for i, text in enumerate(texts):
                embedding = ollama.embeddings(
                    model=self.model, 
                    prompt=text
                )["embedding"]
                embeddings.append(embedding)
                
                if progress_bar is not None:
                    progress_bar.progress((i + 1) / len(texts))
            
            if progress_bar is not None:
                progress_bar.empty()
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            st.error(f"Embedding failed: {e}")
            return []
    
    def embed_query(self, query: str) -> Optional[List[float]]:
        """Generate embedding for a single query."""
        try:
            result = ollama.embeddings(
                model=self.model, 
                prompt=query
            )
            return result["embedding"]
        except Exception as e:
            logger.error(f"Query embedding failed: {e}")
            return None