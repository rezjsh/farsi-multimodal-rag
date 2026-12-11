"""Start the FastAPI backend (host/port from .env)."""

from __future__ import annotations

import _bootstrap  # noqa: F401
import uvicorn

from farsi_rag.settings import get_settings


def main() -> None:
    s = get_settings()
    uvicorn.run("api.main:app", host=s.api_host, port=s.api_port, reload=False)


if __name__ == "__main__":
    main()
