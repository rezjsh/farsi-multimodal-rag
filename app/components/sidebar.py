"""Page bootstrap (config, RTL styling, backend client) and the shared sidebar."""

from __future__ import annotations

import base64
import sys
from functools import lru_cache
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
for p in (ROOT / "src", ROOT):  # allow `streamlit run app/Home.py` without installing
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from components.format import ltr  # noqa: E402
from farsi_rag.client import BackendError, RagClient, create_client  # noqa: E402
from farsi_rag.settings import get_settings  # noqa: E402

MODE_LABELS = {"auto": "خودکار", "api": "سرور API", "local": "محلی (بدون سرور)"}


@lru_cache
def _css() -> str:
    """Stylesheet with the Vazirmatn font embedded as base64."""
    font = APP_DIR / "assets" / "Vazirmatn-Regular.ttf"
    face = ""
    if font.exists():
        b64 = base64.b64encode(font.read_bytes()).decode()
        face = (
            "@font-face{font-family:'Vazirmatn';font-weight:100 900;"
            f"src:url(data:font/ttf;base64,{b64}) format('truetype');}}\n"
        )
    return face + (APP_DIR / ".streamlit" / "styles.css").read_text(encoding="utf-8")


def inject_style() -> None:
    """Apply RTL layout and the Persian font."""
    st.markdown(f"<style>{_css()}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="در حال بارگذاری مدل‌ها و اتصال به سرویس…")
def _cached_client(prefer: str) -> RagClient:
    return create_client(get_settings(), prefer=prefer)


def get_client() -> RagClient:
    """Backend client for the chosen mode (cached across reruns)."""
    prefer = st.session_state.get("backend_mode", "auto")
    try:
        return _cached_client(prefer)
    except BackendError as exc:
        st.error(str(exc))
        st.stop()


def setup_page(title: str, icon: str) -> RagClient:
    """Call first on every page: page config, style, client and sidebar."""
    st.set_page_config(page_title=f"{title} | RAG فارسی", page_icon=icon, layout="wide")
    inject_style()
    render_mode_selector()  # before the client: it must stay usable if the API is unreachable
    client = get_client()
    render_sidebar(client)
    st.title(f"{icon} {title}")
    return client


def render_mode_selector() -> None:
    """Backend mode switch (auto / API / local)."""
    with st.sidebar:
        st.header("تنظیمات")
        st.radio(
            "حالت اجرا",
            list(MODE_LABELS),
            format_func=MODE_LABELS.get,
            key="backend_mode",
            help="در حالت محلی، رابط کاربری مستقیماً پایپ‌لاین پایتون را اجرا می‌کند.",
        )


def render_sidebar(client: RagClient) -> None:
    """Service health and the document filter."""
    with st.sidebar:
        st.caption("اتصال فعلی: " + ("سرور API" if client.mode == "api" else "محلی"))
        try:
            h = client.health()
        except Exception as exc:  # noqa: BLE001
            st.error(f"خطا در بررسی وضعیت: {exc}")
            return
        st.markdown("**وضعیت سرویس‌ها**")
        st.write(
            ("🟢" if h["vector_db"].get("reachable") else "🔴")
            + f" پایگاه برداری: {ltr(str(h['vector_db'].get('type')))}"
        )
        st.write("🟢 مدل جاسازی: " + ltr(str(h["embedding_model"])))
        if h["groq"].get("configured"):
            st.write("🟢 Groq: " + ltr(str(h["groq"].get("model"))))
        else:
            st.warning("کلید GROQ_API_KEY تنظیم نشده است؛ پاسخ‌دهی غیرفعال است (بازیابی کار می‌کند).")
        ocr = h.get("ocr", {})
        if not ocr.get("language_ok"):
            st.warning("بستهٔ زبان فارسی Tesseract (fas) نصب نیست؛ OCR اسکن‌ها کار نمی‌کند.")

        docs = [d for d in _safe_docs(client) if d.get("status") == "indexed"]
        if docs:
            st.divider()
            by_id = {d["document_id"]: d["file_name"] for d in docs}
            st.multiselect(
                "محدود کردن جستجو به اسناد",
                list(by_id),
                format_func=by_id.get,
                key="selected_docs",
                help="اگر خالی بماند در همهٔ اسناد جستجو می‌شود.",
            )


def _safe_docs(client: RagClient) -> list[dict]:
    try:
        return client.list_documents()
    except Exception:  # noqa: BLE001
        return []
