"""Document registry persisted as JSON under data/processed/metadata."""

from __future__ import annotations

import builtins
import hashlib
import json
import threading
from pathlib import Path

from farsi_rag.indexing.schemas import DocumentRecord
from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)


def make_document_id(file_name: str, content: bytes) -> str:
    """Deterministic short id from file name and content."""
    h = hashlib.sha1(file_name.encode("utf-8") + content, usedforsecurity=False).hexdigest()
    return h[:12]


class DocumentRegistry:
    """Small JSON-backed registry of documents (thread-safe)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.path: Path = self.settings.processed_dir / "metadata" / "documents.json"
        self._lock = threading.Lock()

    def _load(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            backup = self.path.with_suffix(".corrupt.json")
            logger.error("document registry is corrupt; keeping a copy at %s", backup.name)
            self.path.replace(backup)
            return {}

    def _save(self, data: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def upsert(self, record: DocumentRecord) -> None:
        """Insert or replace a document record."""
        with self._lock:
            data = self._load()
            data[record.document_id] = record.model_dump()
            self._save(data)

    def get(self, document_id: str) -> DocumentRecord | None:
        """Fetch one record."""
        raw = self._load().get(document_id)
        return DocumentRecord(**raw) if raw else None

    def list(self) -> builtins.list[DocumentRecord]:
        """All records, newest first."""
        recs = [DocumentRecord(**v) for v in self._load().values()]
        return sorted(recs, key=lambda r: r.uploaded_at, reverse=True)

    def find_by_name(self, file_name: str) -> builtins.list[DocumentRecord]:
        """Records sharing a file name."""
        return [r for r in self.list() if r.file_name == file_name]

    def delete(self, document_id: str) -> None:
        """Remove a record."""
        with self._lock:
            data = self._load()
            data.pop(document_id, None)
            self._save(data)

    def clear(self) -> None:
        """Remove all records."""
        with self._lock:
            self._save({})
