"""ChromaDB collection management and metadata discovery."""

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os
import json
from datetime import datetime
from config import CHROMA_DB_DIR, EMBEDDING_MODEL

class ChromaCollectionManager:
    """Manages multiple Chroma collections with metadata tracking"""
    
    def __init__(self):
        self.chroma_dir = CHROMA_DB_DIR
        self.metadata_file = os.path.join(self.chroma_dir, "collections_metadata.json")
        self._client = None
        self._embeddings = None
        os.makedirs(self.chroma_dir, exist_ok=True)
        self._load_metadata()
        self._sync_metadata_with_chroma()

    @property
    def embeddings(self):
        """Load embeddings only when a vector search actually needs them."""
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        return self._embeddings

    @property
    def client(self):
        """Return a persistent Chroma client without initializing embeddings."""
        if self._client is None:
            import chromadb

            self._client = chromadb.PersistentClient(path=self.chroma_dir)
        return self._client
    
    def _load_metadata(self):
        """Load metadata about collections"""
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, 'r', encoding="utf-8") as f:
                    self.metadata = json.load(f)
            except (OSError, json.JSONDecodeError):
                self.metadata = {}
        else:
            self.metadata = {}
    
    def _save_metadata(self):
        """Save metadata about collections"""
        os.makedirs(self.chroma_dir, exist_ok=True)
        with open(self.metadata_file, 'w', encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def _normalize_collection_name(self, collection_name):
        """Validate and normalize user-provided collection names."""
        collection_name = (collection_name or "").strip()
        if not collection_name:
            raise ValueError("Collection name is required")
        return collection_name

    def _collection_count(self, collection_name):
        """Return a collection count without requiring an embedding model."""
        try:
            return self.client.get_collection(collection_name).count()
        except Exception:
            return 0

    def _sync_metadata_with_chroma(self):
        """Discover existing Chroma collections when metadata is missing."""
        changed = False

        try:
            collections = self.client.list_collections()
        except Exception:
            collections = []

        for collection in collections:
            name = getattr(collection, "name", collection)
            if not name:
                continue

            count = self._collection_count(name)
            if name not in self.metadata:
                self.metadata[name] = {
                    "name": name,
                    "description": "Existing Chroma collection discovered automatically",
                    "created_at": datetime.now().isoformat(),
                    "doc_count": count,
                }
                changed = True
            elif self.metadata[name].get("doc_count") != count:
                self.metadata[name]["doc_count"] = count
                changed = True

        if changed:
            self._save_metadata()
    
    def create_collection(self, collection_name, description=""):
        """Create a new collection with metadata"""
        collection_name = self._normalize_collection_name(collection_name)
        self.client.get_or_create_collection(collection_name)

        existing = self.metadata.get(collection_name, {})
        self.metadata[collection_name] = {
            "name": collection_name,
            "description": description or existing.get("description", ""),
            "created_at": existing.get("created_at", datetime.now().isoformat()),
            "doc_count": self._collection_count(collection_name)
        }
        self._save_metadata()
        print(f"[OK] Collection '{collection_name}' ready")
    
    def get_or_create_collection(self, collection_name):
        """Get existing collection or create new one"""
        collection_name = self._normalize_collection_name(collection_name)
        if collection_name not in self.metadata:
            self.create_collection(collection_name)
        return self.get_vectorstore(collection_name)
    
    def get_vectorstore(self, collection_name):
        """Get Chroma vectorstore for a collection"""
        collection_name = self._normalize_collection_name(collection_name)
        return Chroma(
            collection_name=collection_name,
            persist_directory=self.chroma_dir,
            embedding_function=self.embeddings
        )
    
    def list_collections(self):
        """List all collections with metadata"""
        self._sync_metadata_with_chroma()
        return dict(sorted(
            self.metadata.items(),
            key=lambda item: (-int(item[1].get("doc_count", 0)), item[0])
        ))
    
    def get_collection_info(self, collection_name):
        """Get info about a specific collection"""
        collection_name = self._normalize_collection_name(collection_name)
        self._sync_metadata_with_chroma()
        if collection_name in self.metadata:
            collection_data = self.metadata[collection_name].copy()
            collection_data["doc_count"] = self._collection_count(collection_name)
            return collection_data
        return None
    
    def delete_collection(self, collection_name):
        """Delete a collection"""
        collection_name = self._normalize_collection_name(collection_name)
        try:
            self.client.delete_collection(collection_name)
        except Exception as exc:
            print(f"Warning: collection storage delete skipped ({exc})")

        if collection_name in self.metadata:
            del self.metadata[collection_name]
            self._save_metadata()
        print(f"[OK] Collection '{collection_name}' deleted")
    
    def update_doc_count(self, collection_name, count):
        """Update document count for a collection"""
        collection_name = self._normalize_collection_name(collection_name)
        if collection_name in self.metadata:
            self.metadata[collection_name]["doc_count"] = count
            self._save_metadata()
