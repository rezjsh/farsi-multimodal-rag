"""Thumbnails of retrieved images/figures."""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.format import fa_digits, ltr
from farsi_rag.client import RagClient


def render_image_gallery(
    client: RagClient, images: list[dict[str, Any]], max_images: int = 3
) -> None:
    """Show up to ``max_images`` retrieved images with file/page captions."""
    shown = [im for im in images[:max_images]]
    if not shown:
        return
    st.markdown("**تصاویر مرتبط:**")
    cols = st.columns(len(shown))
    for col, im in zip(cols, shown, strict=True):
        data = client.image_bytes(im["path"])
        with col:
            if data:
                st.image(
                    data,
                    caption=f"{ltr(im['file_name'])}، صفحه {fa_digits(im['page'])}",
                    use_container_width=True,
                )
                if im.get("caption"):
                    with st.expander("توضیح تصویر"):
                        st.write(im["caption"])
            else:
                st.caption("تصویر در دسترس نیست.")
