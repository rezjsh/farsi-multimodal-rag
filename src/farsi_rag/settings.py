"""Application configuration loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZwnjMode = Literal["preserve", "normalize", "remove"]
    
_SERVED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tiff", ".webp", ".gif"})


class Settings(BaseSettings):
    """Typed settings. Every tunable lives here; nothing is hardcoded elsewhere."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # LLM
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-20b"
    groq_max_retries: int = Field(default=4, ge=1, le=10)
    groq_timeout_s: float = Field(default=60.0, gt=0)
    groq_temperature: float = Field(default=0.1, ge=0, le=2)
    # gpt-oss counts its reasoning tokens against this limit, so keep it generous.
    groq_max_tokens: int = Field(default=2048, ge=64)
    groq_reasoning_effort: Literal["low", "medium", "high"] = "low"

    # Models
    embedding_model: str = "MCINext/Hakim"
    fallback_embedding_model: str = "BAAI/bge-m3"
    image_embedding_model: str = "openai/clip-vit-base-patch32"
    embedding_backend: Literal["sentence_transformers", "hash"] = "sentence_transformers"
    embedding_trust_remote_code: bool = False  # only enable for model repos you have audited
    enable_image_embeddings: bool = True

    # Vector DB
    vector_db: Literal["chroma", "qdrant"] = "chroma"
    chroma_persist_dir: str = "data/vector_db/chroma"
    qdrant_url: str = "http://localhost:6333"
    collection_prefix: str = "farsi_rag"

    # OCR / ingestion
    ocr_language: str = "fas"
    ocr_psm: int = Field(default=3, ge=0, le=13)  # 3 = automatic page segmentation
    ocr_timeout_s: int = Field(default=120, ge=5)
    ocr_min_text_chars: int = 40  # below this a PDF page is treated as scanned
    ocr_dpi: int = 200
    min_image_size_px: int = 120
    max_image_side_px: int = 4000  # larger images are downscaled before OCR/storage
    repeated_image_max_pages: int = 3  # images repeated on more pages are logos/decoration
    max_upload_mb: int = Field(default=50, ge=1)
    chunk_size: int = Field(default=700, ge=50)
    chunk_overlap: int = Field(default=120, ge=0)

    # Normalization
    remove_diacritics: bool = True
    zwnj_mode: ZwnjMode = "preserve"
    index_zwnj_mode: ZwnjMode = "normalize"  # applied only to the indexing copy of text

    # Retrieval
    top_k: int = Field(default=5, ge=1)
    rerank_top_k: int = Field(default=3, ge=1)
    hybrid_alpha: float = Field(default=0.7, ge=0, le=1)  # weight of dense score in fusion
    min_relevance: float = 0.15  # below this the question is considered unanswerable
    image_top_k: int = 3
    enable_query_rewrite: bool = True

    # Paths
    data_dir: str = "data"
    eval_dataset_path: str = "data/eval/golden_dataset_fa.jsonl"

    # Servers
    app_host: str = "0.0.0.0"  # noqa: S104 - required inside containers; see README
    app_port: int = 8501
    api_host: str = "0.0.0.0"  # noqa: S104
    api_port: int = 8000
    api_url: str = "http://localhost:8000"
    api_cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"  # comma separated
    api_auth_key: SecretStr = SecretStr("")  # optional shared secret sent as X-API-Key

    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.chunk_overlap > self.chunk_size * 0.5:
            raise ValueError("CHUNK_OVERLAP must be at most 50% of CHUNK_SIZE")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(f"CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than "
            f"CHUNK_SIZE ({self.chunk_size})"
            )
        return self

    # -- paths ----------------------------------------------------------
    def resolve(self, path: str) -> Path:
        """Resolve a configured path relative to the project root."""
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def data_path(self) -> Path:
        return self.resolve(self.data_dir)

    @property
    def raw_dir(self) -> Path:
        return self.data_path / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_path / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_path / "processed"

    def to_data_relative(self, path: str | Path) -> str:
        """Store paths relative to ``data/`` so the project folder can be moved."""
        p = Path(path)
        try:
            return p.resolve().relative_to(self.data_path.resolve()).as_posix()
        except ValueError:
            return str(path)

    def from_data_relative(self, path: str | Path) -> Path:
        """Inverse of :meth:`to_data_relative` (also accepts legacy absolute paths)."""
        p = Path(path)
        return p if p.is_absolute() else self.data_path / p


    def is_served_image(self, path: Path) -> bool:
        """True for existing PNG/JPEG files under generated image/OCR folders."""
        try:
            resolved = path.resolve()
        except OSError:
            return False

        if resolved.suffix.lower() not in _SERVED_IMAGE_SUFFIXES:
            return False

        allowed_roots = (
            (self.interim_dir / "images").resolve(),
            (self.interim_dir / "ocr").resolve(),
        )

        try:
            if not resolved.is_file():
                return False
        except OSError:
            return False

        return any(resolved.is_relative_to(root) for root in allowed_roots)

    # -- derived --------------------------------------------------------
    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.api_cors_origins.split(",") if o.strip()]

    @property
    def groq_configured(self) -> bool:
        key = self.groq_api_key.get_secret_value().strip()
        return bool(key) and key != "your_groq_api_key"


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()
