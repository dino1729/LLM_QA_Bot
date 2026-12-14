"""
Simple vector store with JSON persistence and cosine similarity search.
Replaces LlamaIndex VectorStoreIndex for lightweight RAG operations.
"""
import json
import logging
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from filelock import FileLock

logger = logging.getLogger(__name__)


class Document:
    """Simple document with text and metadata."""

    def __init__(self, text: str, metadata: Dict[str, Any] = None, doc_id: str = None):
        self.text = text
        self.metadata = metadata or {}
        self.doc_id = doc_id or str(uuid.uuid4())

    def get_content(self) -> str:
        return self.text


class RetrievalResult:
    """Result from a similarity search."""

    def __init__(self, text: str, metadata: Dict[str, Any], score: float, doc_id: str):
        self.text = text
        self.metadata = metadata
        self.score = score
        self.doc_id = doc_id

    def get_content(self) -> str:
        return self.text


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))


def chunk_text(text: str, chunk_size: int = 1024, overlap: int = 200) -> List[str]:
    """
    Split text into overlapping chunks at sentence boundaries.

    Args:
        text: Text to split
        chunk_size: Target chunk size in characters (must be > 0)
        overlap: Number of overlap characters between chunks (clamped to < chunk_size)
    """
    if not text.strip():
        return []
    chunk_size = max(chunk_size, 1)
    overlap = max(0, min(overlap, chunk_size - 1))
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if not sentences:
        return []

    chunks = []
    current_chunk = []
    current_size = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        if current_size + sentence_len > chunk_size and current_chunk:
            chunks.append(' '.join(current_chunk))
            # Keep sentences for overlap
            overlap_text = ' '.join(current_chunk)
            while len(overlap_text) > overlap and current_chunk:
                current_chunk.pop(0)
                overlap_text = ' '.join(current_chunk)
            current_size = len(overlap_text)

        current_chunk.append(sentence)
        current_size += sentence_len + (1 if len(current_chunk) > 1 else 0)

    if current_chunk:
        chunks.append(' '.join(current_chunk))

    return chunks if chunks else [text]


def read_documents_from_directory(directory: str) -> List[Document]:
    """
    Read all supported files from a directory and return Documents.
    Handles .txt, .md, .pdf, and .docx files.
    """
    documents = []
    dir_path = Path(directory)

    if not dir_path.exists():
        return documents

    for file_path in sorted(dir_path.iterdir()):
        if not file_path.is_file():
            continue

        ext = file_path.suffix.lower()
        text = None

        if ext in ('.txt', '.md', '.csv'):
            try:
                text = file_path.read_text(errors='ignore')
            except Exception as e:
                logger.warning(f"Failed to read {file_path}: {e}")

        elif ext == '.pdf':
            try:
                import pypdf
                reader = pypdf.PdfReader(str(file_path))
                text = '\n'.join(page.extract_text() or '' for page in reader.pages)
            except ImportError:
                logger.warning(f"Cannot read PDF {file_path}: pypdf not installed")
            except Exception as e:
                logger.warning(f"Failed to read PDF {file_path}: {e}")

        elif ext == '.docx':
            try:
                import docx
                doc = docx.Document(str(file_path))
                text = '\n'.join(p.text for p in doc.paragraphs)
            except ImportError:
                logger.warning(f"Cannot read DOCX {file_path}: python-docx not installed")
            except Exception as e:
                logger.warning(f"Failed to read DOCX {file_path}: {e}")

        else:
            # Try reading as text for unknown extensions
            try:
                text = file_path.read_text(errors='ignore')
            except Exception as e:
                logger.warning(f"Failed to read {file_path} with unknown extension '{ext}': {e}")
                continue

        if text and text.strip():
            documents.append(Document(
                text=text,
                metadata={"filename": file_path.name, "filepath": str(file_path)}
            ))

    return documents


class SimpleVectorStore:
    """
    JSON-backed vector store with cosine similarity search.
    Drop-in replacement for LlamaIndex VectorStoreIndex.
    """

    def __init__(
        self,
        persist_dir: str,
        embed_fn: Callable = None,
        embed_batch_fn: Optional[Callable] = None,
    ):
        """
        Args:
            persist_dir: Directory for JSON persistence
            embed_fn: Function (text, input_type="passage") -> List[float]
            embed_batch_fn: Optional function (texts, input_type="passage")
                -> List[List[float]] used for multi-document inserts
        """
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embed_fn
        self.embed_batch_fn = embed_batch_fn
        self._documents: Dict[str, Dict] = {}
        self._last_loaded_mtime_ns: Optional[int] = None
        self._file_lock = FileLock(str(self.persist_dir / "vector_store.lock"))
        self._load()

    def _store_file(self) -> Path:
        return self.persist_dir / "vector_store.json"

    def _read_store_file(self) -> Dict[str, Dict]:
        """Read a complete store snapshot from disk."""
        store_file = self._store_file()
        if not store_file.exists():
            return {}
        try:
            with open(store_file, encoding="utf-8") as f:
                payload = json.load(f)
            return payload if isinstance(payload, dict) else {}
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load vector store from {store_file}: {e}")
            return {}

    def _record_mtime(self) -> None:
        store_file = self._store_file()
        try:
            self._last_loaded_mtime_ns = store_file.stat().st_mtime_ns
        except FileNotFoundError:
            self._last_loaded_mtime_ns = None

    def _load(self):
        """Load from disk under the cross-process lock."""
        with self._file_lock:
            self._documents = self._read_store_file()
            self._record_mtime()

    def refresh_if_changed(self) -> bool:
        """Reload when another store instance has replaced the backing file."""
        store_file = self._store_file()
        try:
            current_mtime = store_file.stat().st_mtime_ns
        except FileNotFoundError:
            current_mtime = None
        if current_mtime == self._last_loaded_mtime_ns:
            return False
        self._load()
        return True

    def _persist_unlocked(self) -> None:
        """Persist the current snapshot; caller must hold ``_file_lock``."""
        store_file = self._store_file()
        fd, tmp_path = tempfile.mkstemp(dir=str(self.persist_dir), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._documents, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, str(store_file))
            self._record_mtime()
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def persist(self):
        """Merge local changes into the latest snapshot and persist atomically."""
        with self._file_lock:
            latest = self._read_store_file()
            latest.update(self._documents)
            self._documents = latest
            self._persist_unlocked()

    def insert(self, doc: Document, persist: bool = True):
        """Insert a single document with its embedding.

        Note: This method persists to disk on every call. For batch
        operations, use ``insert_many()`` to avoid repeated writes.
        """
        embedding = None
        if self.embed_fn:
            embedding = self.embed_fn(doc.text, input_type="passage")

        prepared = {
            "text": doc.text,
            "metadata": doc.metadata,
            "embedding": embedding
        }
        if persist:
            with self._file_lock:
                latest = self._read_store_file()
                latest[doc.doc_id] = prepared
                self._documents = latest
                self._persist_unlocked()
        else:
            self.refresh_if_changed()
            self._documents[doc.doc_id] = prepared

    def insert_many(self, docs: List[Document]):
        """Insert documents atomically after every embedding succeeds."""
        prepared = self._prepare_documents(docs)
        if not prepared:
            return
        with self._file_lock:
            latest = self._read_store_file()
            latest.update(prepared)
            self._documents = latest
            self._persist_unlocked()

    def _prepare_documents(self, docs: List[Document]) -> Dict[str, Dict]:
        """Embed documents without mutating in-memory or persisted state."""
        if self.embed_batch_fn and docs:
            embeddings = list(
                self.embed_batch_fn([doc.text for doc in docs], input_type="passage")
            )
            if len(embeddings) != len(docs):
                raise ValueError(
                    f"Batch embedding returned {len(embeddings)} vectors for {len(docs)} documents"
                )
        elif self.embed_fn:
            embeddings = [self.embed_fn(doc.text, input_type="passage") for doc in docs]
        else:
            embeddings = [None] * len(docs)

        return {
            doc.doc_id: {
                "text": doc.text,
                "metadata": doc.metadata,
                "embedding": embedding,
            }
            for doc, embedding in zip(docs, embeddings)
        }

    def replace_many(self, docs: List[Document], remove_doc_ids: List[str]) -> None:
        """Atomically remove old documents and insert a fully embedded batch."""
        prepared = self._prepare_documents(docs)
        removals = set(remove_doc_ids)
        with self._file_lock:
            latest = self._read_store_file()
            for doc_id in removals:
                latest.pop(doc_id, None)
            latest.update(prepared)
            self._documents = latest
            self._persist_unlocked()

    def search(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """Search by cosine similarity (O(n) linear scan over all documents)."""
        self.refresh_if_changed()
        if not self._documents or not self.embed_fn:
            return []

        query_vec = np.asarray(self.embed_fn(query, input_type="query"), dtype=np.float64)
        query_norm = np.linalg.norm(query_vec)
        documents = self._documents  # snapshot; reloads swap in a new dict

        entries = [
            (doc_id, data)
            for doc_id, data in documents.items()
            if data.get("embedding")
        ]
        if not entries or top_k <= 0:
            return []

        # Score every document with one matrix-vector product instead of a
        # Python-level loop that builds new arrays per document.
        matrix = np.asarray([data["embedding"] for _, data in entries], dtype=np.float64)
        norms = np.linalg.norm(matrix, axis=1) * query_norm
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.where(norms > 0, (matrix @ query_vec) / norms, 0.0)

        # Stable sort keeps insertion order for ties, matching the old behavior.
        top = np.argsort(-scores, kind="stable")[:top_k]

        return [
            RetrievalResult(
                text=entries[i][1]["text"],
                metadata=entries[i][1]["metadata"],
                score=float(scores[i]),
                doc_id=entries[i][0],
            )
            for i in top
        ]

    def get_document(self, doc_id: str) -> Optional[Document]:
        """Get a document by ID."""
        self.refresh_if_changed()
        data = self._documents.get(doc_id)
        if data:
            return Document(text=data["text"], metadata=data["metadata"], doc_id=doc_id)
        return None

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document by ID."""
        with self._file_lock:
            latest = self._read_store_file()
            if doc_id not in latest:
                self._documents = latest
                self._record_mtime()
                return False
            del latest[doc_id]
            self._documents = latest
            self._persist_unlocked()
            return True

    def delete_many(self, doc_ids: List[str]) -> int:
        """Delete several documents in one locked atomic write."""
        targets = set(doc_ids)
        if not targets:
            return 0
        with self._file_lock:
            latest = self._read_store_file()
            deleted = sum(1 for doc_id in targets if doc_id in latest)
            for doc_id in targets:
                latest.pop(doc_id, None)
            self._documents = latest
            if deleted:
                self._persist_unlocked()
            else:
                self._record_mtime()
            return deleted

    def update_metadata(self, doc_id: str, updates: Dict[str, Any]) -> bool:
        """Update document metadata without exposing mutable store internals."""
        with self._file_lock:
            latest = self._read_store_file()
            if doc_id not in latest:
                self._documents = latest
                self._record_mtime()
                return False
            latest[doc_id].setdefault("metadata", {}).update(updates)
            self._documents = latest
            self._persist_unlocked()
            return True

    @property
    def docs(self) -> Dict[str, Any]:
        """Return all document data keyed by ID."""
        self.refresh_if_changed()
        return dict(self._documents)

    def __len__(self):
        self.refresh_if_changed()
        return len(self._documents)

    @classmethod
    def from_documents(cls, documents: List[Document], persist_dir: str,
                       embed_fn: Callable = None,
                       embed_batch_fn: Optional[Callable] = None) -> 'SimpleVectorStore':
        """Create a new store from a list of documents."""
        store = cls(persist_dir=persist_dir, embed_fn=embed_fn, embed_batch_fn=embed_batch_fn)
        if documents:
            store.insert_many(documents)
        return store


class StreamingResult:
    """Wrapper to provide .response_gen for backwards compatibility with FastAPI endpoints."""

    def __init__(self, generator):
        self.response_gen = generator
