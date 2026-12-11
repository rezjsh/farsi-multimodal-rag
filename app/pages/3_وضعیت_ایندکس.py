"""Index status and maintenance."""

from __future__ import annotations

import streamlit as st
from components.format import fa_num
from components.sidebar import setup_page

client = setup_page("وضعیت ایندکس", "🗂️")

s = client.stats()
c = st.columns(4)
c[0].metric("اسناد", fa_num(s["documents"]))
c[1].metric("قطعه‌ها", fa_num(s["chunks"]))
c[2].metric("تصاویر", fa_num(s["images"]))
c[3].metric("بردارها", fa_num(s["vectors"]))
st.markdown(f"**مدل جاسازی متن:** `{s['embedding_model']}`")
if s.get("image_embedding_model"):
    st.markdown(f"**مدل جاسازی تصویر:** `{s['image_embedding_model']}`")
st.markdown(f"**پایگاه برداری:** `{s['vector_db']}`")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("بازسازی ایندکس")
    st.caption("همهٔ قطعه‌ها را دوباره بردارسازی می‌کند (مثلاً پس از تغییر مدل جاسازی).")
    if st.button("بازسازی ایندکس", type="primary"):
        with st.spinner("در حال بازسازی…"):
            try:
                n = client.rebuild_index()
                st.success(f"{n} قطعه دوباره ایندکس شد.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"بازسازی ناموفق بود: {exc}")
with right:
    st.subheader("پاک کردن پایگاه داده")
    st.caption("تمام اسناد، بردارها و فایل‌های تولیدشده حذف می‌شوند.")
    confirm = st.checkbox("مطمئنم؛ همهٔ داده‌ها حذف شود")
    if st.button("پاک کردن همه", disabled=not confirm):
        try:
            client.clear_database()
            st.success("پایگاه داده پاک شد.")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"پاک‌سازی ناموفق بود: {exc}")
