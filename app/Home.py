"""Farsi Multimodal RAG entrypoint. Run with: ``make app`` (or ``streamlit run Home.py`` in app/).

Uses ``st.navigation`` so the sidebar menu is fully Persian (the default menu would label this
page "Home").
"""

from __future__ import annotations

from textwrap import dedent

import streamlit as st
from components.format import fa_num
from components.sidebar import setup_page


def home() -> None:
    """Landing page."""
    client = setup_page("RAG چندوجهی فارسی", "📚")
    st.markdown(
        dedent(
            """
    یک سامانهٔ پرسش و پاسخ برای **اسناد فارسی**: PDF، اسکن و تصویر را بارگذاری کنید، به فارسی بپرسید و
    پاسخ مستند همراه با **منبع (نام فایل و شمارهٔ صفحه)** و تصاویر مرتبط دریافت کنید.

    **مراحل کار**
    1. در صفحهٔ «بارگذاری اسناد» فایل‌هایتان را اضافه و ایندکس کنید.
    2. در صفحهٔ «گفتگو با اسناد» پرسش بپرسید.
    3. اگر اطلاعات کافی در اسناد نباشد، سامانه پاسخی نمی‌سازد و صریحاً اعلام می‌کند.
    4. در صفحهٔ «ارزیابی» کیفیت بازیابی و پاسخ را روی مجموعهٔ طلایی فارسی بسنجید.
    """
        )
    )

    try:
        s = client.stats()
        c = st.columns(4)
        c[0].metric("اسناد", fa_num(s["documents"]))
        c[1].metric("قطعه‌ها", fa_num(s["chunks"]))
        c[2].metric("تصاویر", fa_num(s["images"]))
        c[3].metric("بردارها", fa_num(s["vectors"]))
    except Exception as exc:  # noqa: BLE001
        st.error(f"دریافت وضعیت ناموفق بود: {exc}")


pages = [
    st.Page(home, title="خانه", icon="🏠", url_path="home", default=True),
    st.Page("pages/1_بارگذاری_اسناد.py", title="بارگذاری اسناد", icon="📤", url_path="upload"),
    st.Page("pages/2_گفتگو_با_اسناد.py", title="گفتگو با اسناد", icon="💬", url_path="chat"),
    st.Page("pages/3_وضعیت_ایندکس.py", title="وضعیت ایندکس", icon="🗂️", url_path="index-status"),
    st.Page("pages/4_ارزیابی.py", title="ارزیابی", icon="📊", url_path="evaluation"),
]
st.navigation(pages).run()
