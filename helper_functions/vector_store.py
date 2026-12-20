"""
Simple vector store with JSON persistence and cosine similarity search.
Replaces LlamaIndex VectorStoreIndex for lightweight RAG operations.
"""
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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


def _split_oversize(piece: str, chunk_size: int) -> List[str]:
    """Split a piece longer than ``chunk_size`` at word boundaries.

    Words that are themselves longer than ``chunk_size`` are hard-cut, so every
    returned piece fits in a chunk.
    """
    pieces: List[str] = []
    for word in piece.split():
        if len(word) <= chunk_size:
            pieces.append(word)
        else:
            pieces.extend(word[i:i + chunk_size] for i in range(0, len(word), chunk_size))
    return pieces


def _split_pieces(text: str, chunk_size: int) -> List[Tuple[str, str]]:
    """Split text into (separator, piece) pairs no longer than ``chunk_size``.

    Pieces break at sentence ends and newlines. The separator records what
    preceded the piece (" " or "\n") so chunks keep the original line layout.
    """
    pieces: List[Tuple[str, str]] = []
    for line_index, line in enumerate(re.split(r'\n+', text)):
        line_sep = "\n" if line_index else " "
        for sentence_index, sentence in enumerate(re.split(r'(?<=[.!?])\s+', line)):
            sentence = sentence.strip()
            if not sentence:
                continue
            sep = line_sep if sentence_index == 0 else " "
            parts = [sentence] if len(sentence) <= chunk_size else _split_oversize(sentence, chunk_size)
            for part_index, part in enumerate(parts):
                pieces.append((sep if part_index == 0 else " ", part))
    return pieces


def chunk_text(text: str, chunk_size: int = 1024, overlap: int = 200) -> List[str]:
    """
    Split text into overlapping chunks at sentence and line boundaries.

    Sentences or lines longer than ``chunk_size`` (for example unpunctuated
    captions) are split at word boundaries, so no chunk exceeds ``chunk_size``.

    Args:
        text: Text to split
        chunk_size: Maximum chunk size in characters (must be > 0)
        overlap: Number of overlap characters between chunks (clamped to < chunk_size)
    """
    if not text.strip():
        return []
    chunk_size = max(chunk_size, 1)
    overlap = max(0, min(overlap, chunk_size - 1))
    pieces = _split_pieces(text, chunk_size)
    if not pieces:
        return []

    def render(items: List[Tuple[str, str]]) -> str:
        return "".join(
            piece if index == 0 else sep + piece
            for index, (sep, piece) in enumerate(items)
        )

    def size(items: List[Tuple[str, str]]) -> int:
        return sum(len(piece) for _, piece in items) + max(len(items) - 1, 0)

    chunks: List[str] = []
    current: List[Tuple[str, str]] = []
    for sep, piece in pieces:
        if current and size(current) + 1 + len(piece) > chunk_size:
            chunks.append(render(current))
            # Keep trailing pieces as overlap, dropping more when the next
            # piece would not fit alongside them.
            while current and (
                size(current) > overlap or size(current) + 1 + len(piece) > chunk_size
            ):
                current.pop(0)
        current.append((sep, piece))

    if current:
        chunks.append(render(current))
    return chunks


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


class VectorStoreReadError(RuntimeError):
    """Raised when an existing store file cannot be read or parsed.

    Write paths raise this instead of replacing the unreadable file, so a
    transient or corrupt read never wipes persisted documents.
    """


_MISSING = object()
STORE_FILENAME = "vector_store.json"


def _merge_entry(base: Optional[Dict], ours: Dict, theirs: Optional[Dict]) -> Optional[Dict]:
    """Three-way merge of one document.

    ``base`` is the version this instance last saw, ``ours`` the local write
    and ``theirs`` the latest version on disk. Fields this instance did not
    change keep the on-disk value, so concurrent writers (for example a
    forget in another process) are not reverted. Returns None when the
    document was deleted on disk after this instance loaded it.
    """
    if base is None:
        return ours
    if theirs is None:
        return None
    merged = dict(theirs)
    if ours.get("text") != base.get("text") or ours.get("embedding") != base.get("embedding"):
        merged["text"] = ours.get("text")
        merged["embedding"] = ours.get("embedding")
    base_meta = base.get("metadata") or {}
    meta = dict(theirs.get("metadata") or {})
    for key, value in (ours.get("metadata") or {}).items():
        if base_meta.get(key, _MISSING) != value:
            meta[key] = value
    merged["metadata"] = meta
    return merged


class SimpleVectorStore:
    """
    JSON-backed vector store with cosine similarity search.
    Drop-in replacement for LlamaIndex VectorStoreIndex.

    Concurrency model:
    - A per-directory ``FileLock`` serializes writers across processes.
    - A per-instance ``RLock`` serializes in-memory mutation across threads.
    - Every write re-reads the file under the lock and merges only this
      instance's own changes, so documents it merely loaded never overwrite
      newer disk state.
    - ``insert(persist=False)`` records the document as pending; pending
      entries survive reloads and are flushed by ``persist()`` or by the
      next write.
    """

    STORE_FILENAME = STORE_FILENAME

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
        # doc_id -> (base version this instance saw, pending local version)
        self._pending: Dict[str, Tuple[Optional[Dict], Dict]] = {}
        self._last_loaded_mtime_ns: Optional[int] = None
        self._lock = threading.RLock()
        self._file_lock = FileLock(str(self.persist_dir / "vector_store.lock"))
        self._load(initial=True)

    def _store_file(self) -> Path:
        return self.persist_dir / self.STORE_FILENAME

    def _quarantine(self, store_file: Path) -> Optional[Path]:
        """Copy an unreadable store file aside once so its data survives."""
        try:
            payload = store_file.read_bytes()
        except OSError as exc:
            logger.error("Could not copy unreadable vector store %s: %s", store_file, exc)
            return None
        for existing in store_file.parent.glob(f"{store_file.name}.corrupt-*"):
            try:
                if existing.stat().st_size == len(payload) and existing.read_bytes() == payload:
                    return existing
            except OSError:
                continue
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
        target = store_file.with_name(f"{store_file.name}.corrupt-{stamp}")
        try:
            shutil.copy2(store_file, target)
        except OSError as exc:
            logger.error("Could not copy unreadable vector store %s: %s", store_file, exc)
            return None
        logger.error("Copied unreadable vector store %s to %s", store_file, target)
        return target

    def _read_store_file(self) -> Dict[str, Dict]:
        """Read a complete store snapshot from disk.

        A missing file is an empty store. An existing file that cannot be
        read or parsed is copied aside and raises ``VectorStoreReadError``.
        """
        store_file = self._store_file()
        if not store_file.exists():
            return {}
        try:
            with open(store_file, encoding="utf-8") as f:
                payload = json.load(f)
            if not isinstance(payload, dict):
                raise ValueError(f"expected a JSON object, got {type(payload).__name__}")
            return payload
        except (OSError, ValueError) as exc:
            backup = self._quarantine(store_file)
            where = f"; a copy was saved to {backup}" if backup else ""
            raise VectorStoreReadError(
                f"Vector store file {store_file} is unreadable ({exc}){where}. "
                "Repair or remove it before writing again."
            ) from exc

    def _record_mtime(self) -> None:
        store_file = self._store_file()
        try:
            self._last_loaded_mtime_ns = store_file.stat().st_mtime_ns
        except FileNotFoundError:
            self._last_loaded_mtime_ns = None

    def _overlay_pending(self, latest: Dict[str, Dict]) -> Dict[str, Dict]:
        view = dict(latest)
        for doc_id, (_, ours) in self._pending.items():
            view[doc_id] = ours
        return view

    def _load(self, initial: bool = False) -> None:
        """Load from disk under the cross-process lock, keeping pending writes."""
        with self._lock, self._file_lock:
            try:
                latest = self._read_store_file()
            except VectorStoreReadError as exc:
                logger.warning("%s", exc)
                # Keep the current view (empty on first load) and skip further
                # reloads of the same bad file; writes will raise.
                self._record_mtime()
                if initial:
                    self._documents = self._overlay_pending({})
                return
            self._documents = self._overlay_pending(latest)
            self._record_mtime()

    def refresh_if_changed(self) -> bool:
        """Reload when another store instance has replaced the backing file."""
        store_file = self._store_file()
        with self._lock:
            try:
                current_mtime = store_file.stat().st_mtime_ns
            except FileNotFoundError:
                current_mtime = None
            if current_mtime == self._last_loaded_mtime_ns:
                return False
            self._load()
            return True

    def _persist_unlocked(self, documents: Dict[str, Dict]) -> None:
        """Atomically write ``documents``; caller must hold both locks."""
        store_file = self._store_file()
        fd, tmp_path = tempfile.mkstemp(dir=str(self.persist_dir), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(documents, f)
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

    def _commit(
        self,
        mutate: Optional[Callable[[Dict[str, Dict]], bool]] = None,
        upserts: Optional[Dict[str, Tuple[Optional[Dict], Dict]]] = None,
    ) -> bool:
        """Merge pending entries, ``upserts`` and ``mutate`` into the latest file.

        Returns whatever ``mutate`` reported (True when no mutate is given).
        Raises ``VectorStoreReadError`` without writing if the file is unreadable.
        """
        with self._lock, self._file_lock:
            latest = self._read_store_file()
            changes = dict(self._pending)
            changes.update(upserts or {})
            for doc_id, (base, ours) in changes.items():
                merged = _merge_entry(base, ours, latest.get(doc_id))
                if merged is None:
                    logger.info("Skipping write to %s: deleted by another writer", doc_id)
                    continue
                latest[doc_id] = merged
            changed = mutate(latest) if mutate else True
            if changes or changed:
                self._persist_unlocked(latest)
            else:
                self._record_mtime()
            self._pending = {}
            self._documents = latest
            return changed

    def persist(self):
        """Flush pending local writes into the latest snapshot atomically."""
        with self._lock:
            if not self._pending:
                return
            self._commit()

    def _base_for(self, doc_id: str) -> Optional[Dict]:
        """Version of ``doc_id`` this instance last saw (pending first)."""
        pending = self._pending.get(doc_id)
        if pending is not None:
            return pending[0]
        return self._documents.get(doc_id)

    def insert(self, doc: Document, persist: bool = True):
        """Insert or overwrite a single document with its embedding.

        With ``persist=False`` the document is kept as a pending write that
        survives reloads until ``persist()`` or the next write flushes it.
        """
        with self._lock:
            base = self._base_for(doc.doc_id)
        embedding = None
        if self.embed_fn:
            embedding = self.embed_fn(doc.text, input_type="passage")

        prepared = {
            "text": doc.text,
            "metadata": doc.metadata,
            "embedding": embedding
        }
        if persist:
            self._commit(upserts={doc.doc_id: (base, prepared)})
            return
        with self._lock:
            self._pending[doc.doc_id] = (base, prepared)
            self._documents = {**self._documents, doc.doc_id: prepared}
            self.refresh_if_changed()

    def insert_many(self, docs: List[Document]):
        """Insert documents atomically after every embedding succeeds."""
        with self._lock:
            bases = {doc.doc_id: self._base_for(doc.doc_id) for doc in docs}
        prepared = self._prepare_documents(docs)
        if not prepared:
            return
        self._commit(upserts={
            doc_id: (bases.get(doc_id), data) for doc_id, data in prepared.items()
        })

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

    def replace_many(
        self,
        docs: List[Document],
        remove_doc_ids: Optional[List[str]] = None,
        remove_where: Optional[Callable[[str, Dict], bool]] = None,
    ) -> None:
        """Atomically remove old documents and insert a fully embedded batch.

        ``remove_where(doc_id, data)`` is evaluated against the latest file
        under the lock, so documents another writer added concurrently are
        matched too.
        """
        prepared = self._prepare_documents(docs)
        removals = set(remove_doc_ids or []) - set(prepared)

        def mutate(latest: Dict[str, Dict]) -> bool:
            targets = set(removals)
            if remove_where is not None:
                targets.update(
                    doc_id for doc_id, data in latest.items()
                    if doc_id not in prepared and remove_where(doc_id, data)
                )
            for doc_id in targets:
                latest.pop(doc_id, None)
            latest.update(prepared)
            return True

        with self._lock:
            for doc_id in removals:
                self._pending.pop(doc_id, None)
            self._commit(mutate=mutate)

    def search(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """Search by cosine similarity (O(n) linear scan over all documents)."""
        self.refresh_if_changed()
        with self._lock:
            documents = self._documents  # snapshot; writers swap in a new dict
        if not documents or not self.embed_fn:
            return []

        query_vec = np.asarray(self.embed_fn(query, input_type="query"), dtype=np.float64)
        query_norm = np.linalg.norm(query_vec)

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
        data = self.get_raw(doc_id)
        if data:
            return Document(text=data["text"], metadata=data["metadata"], doc_id=doc_id)
        return None

    def get_raw(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Return the stored dict (text, metadata, embedding) for ``doc_id``."""
        self.refresh_if_changed()
        with self._lock:
            return self._documents.get(doc_id)

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document by ID."""
        def mutate(latest: Dict[str, Dict]) -> bool:
            if doc_id not in latest:
                return False
            del latest[doc_id]
            return True

        with self._lock:
            was_pending = self._pending.pop(doc_id, None) is not None
            return self._commit(mutate=mutate) or was_pending

    def update_metadata(self, doc_id: str, updates: Dict[str, Any]) -> bool:
        """Update document metadata without exposing mutable store internals."""
        def mutate(latest: Dict[str, Dict]) -> bool:
            if doc_id not in latest:
                return False
            entry = dict(latest[doc_id])
            entry["metadata"] = {**(entry.get("metadata") or {}), **updates}
            latest[doc_id] = entry
            return True

        return self._commit(mutate=mutate)

    @property
    def docs(self) -> Dict[str, Any]:
        """Return all document data keyed by ID."""
        self.refresh_if_changed()
        with self._lock:
            return dict(self._documents)

    def __len__(self):
        self.refresh_if_changed()
        with self._lock:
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
