"""Upload widget, processing progress and the indexed-documents table."""

from __future__ import annotations

import streamlit as st

from components.format import fa_date, fa_num, human_size_fa, ltr
from farsi_rag.client import RagClient

STAGE_FA = {
    "parsing": "تجزیهٔ سند",
    "ocr": "تشخیص متن (OCR)",
    "chunking": "قطعه‌بندی",
    "embedding": "تولید بردار",
    "indexing": "ایندکس‌سازی",
    "rebuild": "بازسازی ایندکس",
}
# (offset, span) of each stage inside the 0..1 overall progress bar
STAGE_RANGE = {"parsing": (0.0, 0.1), "ocr": (0.1, 0.3), "chunking": (0.4, 0.1),
               "embedding": (0.5, 0.35), "indexing": (0.85, 0.15)}  # fmt: skip
STATUS_FA = {
    "queued": "در صف",
    "processing": "در حال پردازش",
    "indexed": "ایندکس شد",
    "failed": "ناموفق",
}


def render_upload(client: RagClient) -> None:
    """File uploader + processing with per-stage progress."""
    files = st.file_uploader(
        "فایل‌های PDF، PNG یا JPG را اینجا رها کنید",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    if not files:
        st.info("هنوز فایلی انتخاب نشده است.")
        return

    status = st.session_state.setdefault("upload_status", {})
    rows = [
        {
            "نام فایل": f.name,
            "حجم": human_size_fa(f.size),
            "نوع": f.name.rsplit(".", 1)[-1].upper(),
            "وضعیت": status.get((f.name, f.size), "در انتظار پردازش"),
        }
        for f in files
    ]
    table = st.empty()
    table.dataframe(rows, use_container_width=True, hide_index=True)

    if not st.button("شروع پردازش و ایندکس", type="primary"):
        return
    for f in files:
        if status.get((f.name, f.size)) == STATUS_FA["indexed"]:
            continue  # already processed in this session; re-uploading would only redo the work
        label = st.empty()
        bar = st.progress(0.0)
        label.write(f"**{f.name}** — در حال آماده‌سازی…")

        def cb(stage: str, value: float, _label=label, _bar=bar, _name=f.name) -> None:
            off, span = STAGE_RANGE.get(stage, (0.0, 1.0))
            _bar.progress(min(1.0, off + span * max(0.0, min(1.0, value))))
            _label.write(f"**{_name}** — {STAGE_FA.get(stage, stage)}…")

        try:
            doc = client.upload(f.name, f.getvalue(), cb)
            bar.progress(1.0)
            label.success(
                f"{ltr(f.name)}: {fa_num(doc.get('page_count', '؟'))} صفحه، "
                f"{fa_num(doc.get('chunk_count', '؟'))} قطعه ایندکس شد."
            )
            status[(f.name, f.size)] = STATUS_FA["indexed"]
        except Exception as exc:  # noqa: BLE001
            bar.empty()
            label.error(f"{f.name}: پردازش ناموفق بود — {exc}")
            status[(f.name, f.size)] = STATUS_FA["failed"]
    st.session_state["docs_version"] = st.session_state.get("docs_version", 0) + 1


def render_documents(client: RagClient) -> None:
    """Indexed documents with counts and a delete button per row."""
    st.subheader("اسناد ایندکس‌شده")
    docs = client.list_documents()
    if not docs:
        st.info("هنوز سندی ایندکس نشده است.")
        return
    header = st.columns([3, 1, 1, 1, 1, 2, 1, 1])
    for col, text in zip(
        header,
        ["نام فایل", "صفحه", "تصویر", "قطعه", "وضعیت", "تاریخ بارگذاری", "حجم", "حذف"],
        strict=True,
    ):
        col.markdown(f"**{text}**")
    for d in docs:
        cols = st.columns([3, 1, 1, 1, 1, 2, 1, 1])
        cols[0].write(ltr(d["file_name"]))
        cols[1].write(fa_num(d["page_count"]))
        cols[2].write(fa_num(d["image_count"]))
        cols[3].write(fa_num(d["chunk_count"]))
        cols[4].write(STATUS_FA.get(d["status"], d["status"]))
        cols[5].write(fa_date(d["uploaded_at"]))
        cols[6].write(human_size_fa(d.get("size_bytes", 0)))
        if cols[7].button("🗑", key=f"del_{d['document_id']}", help="حذف سند و بردارهای آن"):
            try:
                client.delete_document(d["document_id"])
                st.toast("سند حذف شد.")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"حذف ناموفق بود: {exc}")
        if d.get("error"):
            st.caption(f"خطا: {d['error']}")
        for w in d.get("warnings") or []:
            st.caption(f"⚠️ {w}")
