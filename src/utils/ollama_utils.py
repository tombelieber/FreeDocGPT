import logging
from typing import TypedDict

import requests
import streamlit as st

from ..config import get_settings
from ..ui.i18n import t

logger = logging.getLogger(__name__)


class OllamaStatus(TypedDict):
    connected: bool
    models: list[str]
    embed_model_available: bool
    gen_model_available: bool
    error: str | None


def check_ollama_status() -> OllamaStatus:
    """Check Ollama connection and available models."""
    settings = get_settings()
    status: OllamaStatus = {
        "connected": False,
        "models": [],
        "embed_model_available": False,
        "gen_model_available": False,
        "error": None
    }
    
    try:
        # Generous, configurable timeouts for slower machines
        timeout = (
            max(0.1, float(getattr(settings, "ollama_connect_timeout", 5.0))),
            max(1.0, float(getattr(settings, "ollama_read_timeout", 60.0)))
        )
        response = requests.get(f"{settings.ollama_host}/api/tags", timeout=timeout)
        
        if response.status_code == 200:
            models_data = response.json()
            
            if "models" in models_data and models_data["models"]:
                available_models = [m["name"] for m in models_data["models"]]
                status["connected"] = True
                status["models"] = available_models
                
                # Check if required models are installed
                status["embed_model_available"] = any(
                    settings.embed_model.lower() in model.lower() 
                    for model in available_models
                )
                status["gen_model_available"] = any(
                    settings.gen_model.lower() in model.lower() 
                    for model in available_models
                )
            else:
                status["error"] = "No models installed"
        else:
            status["error"] = f"HTTP {response.status_code}"
            
    except requests.Timeout:
        status["error"] = "Ollama status request timed out"
    except requests.ConnectionError:
        status["error"] = "Cannot connect to Ollama"
    except Exception as e:
        status["error"] = str(e)
    
    return status


def display_ollama_status():
    """Display Ollama status in Streamlit UI."""
    settings = get_settings()
    status = check_ollama_status()
    
    if status["connected"]:
        st.success(f"✅ Ollama is running! Available models: {', '.join(status['models'])}")
        
        if not status["embed_model_available"]:
            st.error(
                f"❌ Embedding model '{settings.embed_model}' not found. "
                f"Please run: `ollama pull {settings.embed_model}`"
            )
        else:
            st.info(f"✅ Embedding model '{settings.embed_model}' is available")
        
        if not status["gen_model_available"]:
            st.error(t("ollama.error_gen_model_not_found", model=settings.gen_model))
        else:
            st.info(t("ollama.info_gen_model_available", model=settings.gen_model))
    else:
        error_msg = status["error"] or ""
        if "Cannot connect" in error_msg:
            st.error(t("ollama.error_cannot_connect"))
        else:
            st.error(t("ollama.error_general", error=error_msg))
