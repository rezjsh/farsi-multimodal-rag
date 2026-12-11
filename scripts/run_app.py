"""Start the Streamlit app (host/port from .env)."""

from __future__ import annotations

import subprocess
import sys

import _bootstrap

from farsi_rag.settings import get_settings


def main() -> int:
    settings = get_settings()
    app_dir = _bootstrap.ROOT / "app"
    home = app_dir / "Home.py"
    if not home.is_file():
        print(f"Streamlit entrypoint not found: {home}", file=sys.stderr)
        return 1
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(home),
        "--server.address",
        settings.app_host,
        "--server.port",
        str(settings.app_port),
    ] # fmt: skip
    try:
        # cwd=app/ so Streamlit picks up app/.streamlit/config.toml
        return subprocess.run(cmd, cwd=app_dir, check=False).returncode
    except FileNotFoundError:
        print("Streamlit is not installed in this Python environment.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
