# AI Interview Simulation System (Ollama — fully local, free)

A production-ready AI interview system that runs **entirely on your machine** — no API keys, no cost.

| Component | Technology |
|---|---|
| LLM (questions, evaluation) | Ollama — `llama3.2` (or any model you prefer) |
| Embeddings (CV RAG) | Ollama — `nomic-embed-text` |
| Transcription (audio/video) | Whisper `base` model (local) |
| Vector store | FAISS (local files) |

---

## Quick Setup

### 1. Install Ollama

```bash
# Linux / WSL
curl -fsSL https://ollama.com/install.sh | sh

# macOS
brew install ollama
```

### 2. Pull the required models (one-time, ~2-3 GB total)

```bash
ollama pull llama3.2          # chat model (~2 GB)
ollama pull nomic-embed-text  # embedding model (~274 MB)
```

### 3. Start Ollama

```bash
ollama serve
# Runs at http://localhost:11434 — leave this terminal open
```

### 4. Install system dependency

```bash
# Ubuntu / WSL
sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

### 5. Set up the Python environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 6. Configure

```bash
cp .env.example .env
# .env is already pre-configured for Ollama — no edits needed unless
# you want a different model or Ollama runs on a different port.
```

### 7. Run

```bash
cd career_ai
python main.py
```

---

## Choosing a Different Model

Edit `LLM_MODEL_NAME` in `.env`, then pull that model:

```bash
# Faster / lighter
ollama pull phi3
ollama pull gemma2:2b

# More capable (needs more RAM)
ollama pull llama3.1:8b
ollama pull mistral
ollama pull qwen2.5:7b
```

Minimum RAM: **8 GB** for `llama3.2`. 16 GB recommended.

---

## Project Structure

```
career_ai/
├── main.py                   # Orchestrator — API functions + CLI
├── config.py                 # All settings (reads from .env)
├── requirements.txt
├── .env.example
│
├── chains/
│   ├── question_chain.py     # LCEL: generate interview question
│   ├── followup_chain.py     # LCEL: generate follow-up question
│   ├── evaluation_chain.py   # LCEL: score and evaluate answer
│   └── weakness_chain.py     # LCEL: detect CV weaknesses
│
├── prompts/
│   ├── question_prompt.txt
│   ├── followup_prompt.txt
│   ├── evaluation_prompt.txt
│   └── weakness_prompt.txt
│
├── rag/
│   ├── cv_loader.py          # PDF → Document chunks
│   ├── vector_store.py       # FAISS + OllamaEmbeddings
│   └── retriever.py          # Semantic retriever
│
├── audio/
│   └── speech_to_text.py     # Whisper local transcription
│
├── video/
│   └── video_processor.py    # ffmpeg audio extraction
│
├── utils/
│   └── parser.py             # JSON parser for LLM output
│
└── tests/
    ├── test_audio.py
    └── test_video.py
```

---

## API-Ready Functions

```python
from main import (
    upload_cv,             # upload_cv(file_path)
    generate_question,     # generate_question(level)
    generate_followup,     # generate_followup(question, answer)
    detect_cv_weaknesses,  # detect_cv_weaknesses()
    evaluate_answer,       # evaluate_answer(question, answer)
    interview_text,        # interview_text(question, answer)
    interview_audio,       # interview_audio(file_path, question)
    interview_video,       # interview_video(file_path, question)
)
```

---

## Troubleshooting

| Error | Fix |
|---|---|
| `Connection refused` on port 11434 | Run `ollama serve` in a separate terminal |
| `model not found` | Run `ollama pull llama3.2` and `ollama pull nomic-embed-text` |
| Slow responses | Use a smaller model: `phi3` or `gemma2:2b` |
| Out of memory | Use `gemma2:2b` (needs only ~3 GB RAM) |
