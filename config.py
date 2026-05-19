"""Configuration and constants for EduSmart RAG System."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Database
CHROMA_DB_DIR = str(BASE_DIR / "chroma_db")
DEFAULT_COLLECTION = "default"

# Embedding Model
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# PDF Processing
PDF_FOLDER = str(BASE_DIR / "data" / "pdfs")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# LLM Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "huggingface").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2-0.5B-Instruct")

# Search Parameters
TOP_K = 3  # Number of top results to retrieve
RERANK_TOP_K = 2  # After reranking

# Web Search (optional)
SEARCH_API_KEY = os.getenv("SEARCH_API_KEY")  # For Serper or similar

# Collections Management
COLLECTIONS = {
    "networks": "IP Networks and Communication Protocols",
    "security": "Network Security and Protection",
    "performance": "Network Performance and Optimization",
}
