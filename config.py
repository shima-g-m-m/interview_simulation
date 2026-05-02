import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

class Config:
    # ── Ollama ────────────────────────────────────────────────────────────
    # Base URL of your local Ollama server (default when running `ollama serve`)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # Chat model — must be pulled first:  ollama pull llama3.2
    # Other good options: mistral, gemma2, phi3, qwen2.5
    LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "llama3.2")
    TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))

    # Embedding model — must be pulled first:  ollama pull nomic-embed-text
    # nomic-embed-text is small (274 MB) and produces 768-dim embeddings.
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

    # ── Whisper (local, already free) ─────────────────────────────────────
    WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "base")
    # "local" only — no cloud fallback needed since we're fully offline
    WHISPER_BACKEND: str = os.getenv("WHISPER_BACKEND", "local")

    # ── Paths ─────────────────────────────────────────────────────────────
    FAISS_INDEX_DIR: str = "faiss_indexes"
    UPLOAD_DIR: str = "uploads"
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

    # ── CV chunking ───────────────────────────────────────────────────────
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # ── Interview session ─────────────────────────────────────────────────
    DEFAULT_NUM_QUESTIONS: int = int(os.getenv("DEFAULT_NUM_QUESTIONS", "5"))
    DEFAULT_INTERVIEW_LEVEL: str = os.getenv("DEFAULT_INTERVIEW_LEVEL", "mid")
