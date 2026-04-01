"""
Vector Store Manager for ContractIQ
Uses ChromaDB with persistent storage and local sentence-transformers for embeddings.
No OpenAI dependency — works entirely with Groq + local embeddings.
"""

import logging
import re
from datetime import datetime
from typing import List, Optional

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

# Sentence-transformers model — fast, high-quality, zero cost
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class LegalVectorStore:
    """
    Manages ChromaDB persistent vector collections for uploaded legal contracts.
    Uses local HuggingFace sentence-transformers for embeddings (no API cost).

    Uses a single chromadb.PersistentClient for all operations to avoid the
    'instance already exists with different settings' conflict that occurs when
    LangChain's Chroma wrapper tries to create its own client in parallel.
    """

    def __init__(self, persist_directory: str = "./chroma_legal_db") -> None:
        """
        Initialise ChromaDB with persistent storage.

        Args:
            persist_directory: Directory where ChromaDB stores its data.
        """
        self.persist_directory = persist_directory

        logger.info("Loading embedding model '%s'…", EMBEDDING_MODEL)
        self._embedding_fn = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # Single client — shared by all operations to prevent the conflict
        self._client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        logger.info("ChromaDB initialised at '%s'.", persist_directory)

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of strings using sentence-transformers."""
        return self._embedding_fn.embed_documents(texts)

    def _embed_query(self, query: str) -> List[float]:
        """Embed a single query string."""
        return self._embedding_fn.embed_query(query)

    # ------------------------------------------------------------------
    # Name sanitisation
    # ------------------------------------------------------------------

    def _sanitise_name(self, name: str) -> str:
        """
        Sanitise a string so it is a valid ChromaDB collection name.
        Chroma requires: 3-63 chars, alphanumeric + hyphens, starts/ends alphanumeric.
        """
        name = re.sub(r"[^a-zA-Z0-9\-]", "-", name)
        name = re.sub(r"-+", "-", name).strip("-")
        name = name[:50]  # leave room for timestamp suffix
        if len(name) < 3:
            name = f"col-{name}"
        return name

    def build_collection_name(self, filename: str) -> str:
        """Generate a unique collection name from a filename + timestamp."""
        base = self._sanitise_name(filename.replace(".pdf", "").replace(".PDF", ""))
        timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        return f"{base}-{timestamp}"

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def create_index(
        self,
        documents: List[Document],
        collection_name: str,
    ) -> None:
        """
        Create (or replace) a ChromaDB collection for the uploaded document.
        Operates entirely through our single PersistentClient — no secondary
        client is spun up, avoiding the 'different settings' conflict.

        Args:
            documents: LangChain Document objects with metadata.
            collection_name: Unique identifier for the collection.
        """
        # Delete if already exists (re-upload scenario)
        try:
            self._client.delete_collection(collection_name)
            logger.info("Deleted existing collection '%s'.", collection_name)
        except Exception:
            pass  # Didn't exist — that's fine

        collection = self._client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Batch embed and upsert
        texts = [doc.page_content for doc in documents]
        embeddings = self._embed_texts(texts)
        ids = [f"doc_{i}" for i in range(len(documents))]
        metadatas = [
            {k: str(v) for k, v in doc.metadata.items()}
            for doc in documents
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info(
            "Created collection '%s' with %d documents.",
            collection_name,
            len(documents),
        )

    def query(
        self,
        collection_name: str,
        query: str,
        k: int = 5,
        filter_dict: Optional[dict] = None,
    ) -> List[Document]:
        """
        Query the vector store for relevant chunks.

        Args:
            collection_name: Target ChromaDB collection.
            query: Natural language query string.
            k: Number of top results to return.
            filter_dict: Optional metadata filter.

        Returns:
            List of LangChain Document objects.
        """
        try:
            collection = self._client.get_collection(collection_name)
        except Exception as exc:
            logger.error("Collection '%s' not found: %s", collection_name, exc)
            return []

        query_embedding = self._embed_query(query)

        kwargs = {"query_embeddings": [query_embedding], "n_results": k, "include": ["documents", "metadatas", "distances"]}
        if filter_dict:
            kwargs["where"] = filter_dict

        try:
            results = collection.query(**kwargs)
        except Exception as exc:
            # Filter may be invalid — retry without it
            logger.warning("Query with filter failed (%s), retrying without filter.", exc)
            kwargs.pop("where", None)
            results = collection.query(**kwargs)

        docs: List[Document] = []
        if results and results.get("documents"):
            for text, meta in zip(
                results["documents"][0],
                results["metadatas"][0],
            ):
                docs.append(Document(page_content=text, metadata=meta or {}))
        return docs

    def get_all_collections(self) -> List[str]:
        """Return names of all currently stored collections."""
        try:
            collections = self._client.list_collections()
            return [c.name for c in collections]
        except Exception as exc:
            logger.error("Could not list collections: %s", exc)
            return []

    def delete_collection(self, collection_name: str) -> None:
        """Delete a specific collection and its data."""
        try:
            self._client.delete_collection(collection_name)
            logger.info("Deleted collection '%s'.", collection_name)
        except Exception as exc:
            logger.error("Could not delete collection '%s': %s", collection_name, exc)
