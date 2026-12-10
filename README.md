<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/logo-light.svg">
    <img alt="FreeDocGPT" src="./docs/assets/logo-dark.svg" width="420">
  </picture>
</p>

<h3 align="center">Local-first RAG: chat with your documents 100% on-device.</h3>
<p align="center">Ollama + Tantivy BM25 + LanceDB vector hybrid search &mdash; zero cloud, zero API keys, zero data leaving your Mac.</p>

<p align="center">
  <a href="#watch-the-demos"><strong>Demo Videos</strong></a>
  &nbsp;&bull;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a>
  &nbsp;&bull;&nbsp;
  <a href="#why-freedocgpt"><strong>Why Local RAG?</strong></a>
  &nbsp;&bull;&nbsp;
  <a href="#architecture"><strong>Architecture</strong></a>
  &nbsp;&bull;&nbsp;
  <a href="#configuration"><strong>Config</strong></a>
</p>

<p align="center">
  <a href="https://github.com/tombelieber/FreeDocGPT/stargazers"><img alt="GitHub Stars" src="https://img.shields.io/github/stars/tombelieber/FreeDocGPT?style=flat-square&color=2563EB&logo=github&logoColor=white&label=Stars"></a>
  <a href="./requirements.txt"><img alt="Python + Streamlit" src="https://img.shields.io/badge/Python-Streamlit-3776AB?style=flat-square&logo=python&logoColor=white"></a>
  <a href="./src/core/hybrid_search.py"><img alt="Tantivy + LanceDB" src="https://img.shields.io/badge/Hybrid%20RAG-Tantivy%20%2B%20LanceDB-F43F5E?style=flat-square"></a>
  <a href="./scripts/run.sh"><img alt="Ollama Local Models" src="https://img.shields.io/badge/Ollama-Local%20LLMs-0F172A?style=flat-square"></a>
  <a href="./LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-E3B341?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://youtu.be/kQPlkTQDXk0"><img alt="Watch Chat Demo" src="https://img.shields.io/badge/Watch%20Chat%20Demo-FF0000?style=for-the-badge&logo=youtube&logoColor=white"></a>
  <a href="https://discord.gg/usRtaeY8"><img alt="Join Discord" src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&logo=discord&logoColor=white"></a>
  <a href="https://x.com/Tangwingho"><img alt="Follow @Tangwingho on X" src="https://img.shields.io/badge/X%20%40Tangwingho-000000?style=for-the-badge&logo=x&logoColor=white"></a>
  <a href="https://www.threads.com/@tomtang3.ai"><img alt="Follow @tomtang3.ai on Threads" src="https://img.shields.io/badge/Threads%20%40tomtang3.ai-101010?style=for-the-badge&logo=threads&logoColor=white"></a>
</p>

<p align="center">
  &#11088; <em>Star this repo if you want private document Q&amp;A without paying monthly cloud API bills.</em>
</p>

---

## Watch the Demos

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://youtu.be/kQPlkTQDXk0">
        <img src="https://img.youtube.com/vi/kQPlkTQDXk0/maxresdefault.jpg" alt="Chat with Documents Demo" width="100%" />
      </a>
      <br /><sub><strong>Chat with Documents</strong> &mdash; hybrid retrieval with inline source citations</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://youtu.be/3gToXmnJjb0">
        <img src="https://img.youtube.com/vi/3gToXmnJjb0/maxresdefault.jpg" alt="Upload Files Demo" width="100%" />
      </a>
      <br /><sub><strong>Upload &amp; Index Files</strong> &mdash; PDF, Word, Markdown, CSV, Excel, HTML</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="./docs/assets/architecture.svg" alt="FreeDocGPT On-Device Hybrid RAG Pipeline: Ingest and Dedup, Tantivy BM25 plus LanceDB Hybrid Retrieval, and Local Ollama Generation" width="100%" />
</p>

---

## Why FreeDocGPT?

| Capability | Cloud PDF Chat SaaS | **FreeDocGPT (On-Device)** |
| --- | --- | --- |
| **Data privacy** | Uploads contracts &amp; notes to third-party servers | **100% local on your machine** &mdash; works offline after model pull |
| **API &amp; subscription cost** | Monthly seat fees + token overages | **$0** &mdash; runs via Ollama (`gpt-oss:20b` + `embeddinggemma:300m`) |
| **Search quality** | Often vector-only (misses exact IDs &amp; acronyms) | **Hybrid BM25 (Rust Tantivy) + Vector (LanceDB)** fused via RRF + optional cross-encoder reranking |
| **PDF figures &amp; tables** | Text-only extraction | PyMuPDF + pdfplumber + optional **LLaVA (`llava:7b`)** visual Q&amp;A |
| **Incremental re-indexing** | Re-uploads whole folder | **xxHash** change detection + **Faiss** near-duplicate pruning |
| **Multilingual UI** | English-first | Built-in **English, 繁體中文, 简体中文, Español, 日本語** |

---

## Quickstart

### Option 1 &mdash; One-Command Setup (macOS)

```bash
git clone https://github.com/tombelieber/FreeDocGPT.git
cd FreeDocGPT
./scripts/run.sh
```

`scripts/run.sh` installs/starts Ollama, pulls the default models, sets up `.venv`, creates `documents/`, and launches Streamlit at `http://localhost:8501`.

### Option 2 &mdash; Manual Setup

```bash
# 1. Install Ollama and pull default models
brew install ollama
ollama serve &
ollama pull gpt-oss:20b
ollama pull embeddinggemma:300m
ollama pull llava:7b   # optional: PDF/image vision Q&A

# 2. Setup Python environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Drop PDF, DOCX, MD, CSV, HTML, XLSX, or TXT files into documents/
mkdir -p documents

# 4. Launch the app
streamlit run app/main.py
```

Open `http://localhost:8501`, click **Index New Documents** in the sidebar, and ask questions with cited sources.

<details>
<summary><strong>Multilingual Quickstart (繁體中文 · 简体中文 · Español · 日本語)</strong></summary>
<br />

- **繁體中文：** 安裝 Ollama（`brew install ollama && ollama serve &`），拉取 `gpt-oss:20b` 與 `embeddinggemma:300m`，建立 `.venv` 並 `pip install -r requirements.txt`，把檔案放進 `documents/`，執行 `streamlit run app/main.py`（或直接執行 `./scripts/run.sh`）。
- **简体中文：** 安装 Ollama 并拉取 `gpt-oss:20b` 与 `embeddinggemma:300m`，安装 `requirements.txt`，将文档放入 `documents/`，运行 `streamlit run app/main.py` 后在侧边栏建立索引。
- **Español：** Instala Ollama (`gpt-oss:20b` y `embeddinggemma:300m`), instala `requirements.txt`, coloca archivos en `documents/` y ejecuta `streamlit run app/main.py`.
- **日本語：** Ollama で `gpt-oss:20b` と `embeddinggemma:300m` を取得し、`requirements.txt` をインストールして `documents/` にファイルを配置、`streamlit run app/main.py` を起動します。

</details>

---

## Architecture

- **Supported formats:** PDF, DOCX/DOC, Markdown, HTML, CSV, XLSX/XLS, JSON, TXT, LOG, RTF, XML, YAML.
- **Core pipeline (`src/core/`):**
  - `indexer.py` + `deduplication.py` &mdash; incremental xxHash change detection &amp; Faiss near-duplicate pruning.
  - `hybrid_search.py` + `database.py` &mdash; Tantivy (Rust) BM25 + LanceDB vector store fused with Reciprocal Rank Fusion (RRF).
  - `reranker.py` + `query_expansion.py` &mdash; optional cross-encoder reranking (`sentence-transformers`) and synonym expansion.
  - `token_chunker.py` &mdash; character or token-aware chunking (Tiktoken + spaCy).
  - `chat.py` + `vision_chat.py` &mdash; streaming local Ollama answers with latency/tokens-per-sec metrics and optional LLaVA PDF vision Q&amp;A.

---

## Configuration

Optional `.env` overrides (defaults work out of the box):

```env
OLLAMA_HOST=http://localhost:11434
GEN_MODEL=gpt-oss:20b
EMBED_MODEL=embeddinggemma:300m
VISION_MODEL=llava:7b
DOCUMENTS_FOLDER=documents
DB_DIR=.lancedb
HYBRID_SEARCH_ENABLED=true
DEFAULT_SEARCH_MODE=hybrid   # hybrid | vector | keyword
HYBRID_ALPHA=0.5             # 0 = keyword-only, 1 = vector-only
USE_RERANKING=false
DEFAULT_LOCALE=en            # en | zh-Hant | zh-Hans | es | ja
```

<details>
<summary><strong>Tests &amp; Hardware Notes</strong></summary>
<br />

- **Recommended hardware:** 16 GB+ RAM (Apple Silicon M-series Macs work great) and ~10&ndash;15 GB disk for local Ollama models.
- **Verification scripts (`tests/`):**
  - `python tests/test_indexing.py`
  - `python tests/test_hybrid_search.py`
  - `python tests/test_incremental_indexing.py`
  - `python tests/test_vision.py`

</details>

---

## License

[MIT](./LICENSE) &mdash; Built by Tom Tang ([X `@Tangwingho`](https://x.com/Tangwingho) &middot; [Threads `@tomtang3.ai`](https://www.threads.com/@tomtang3.ai) &middot; [GitHub `@tombelieber`](https://github.com/tombelieber)).
