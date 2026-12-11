"""Citations and the expandable «منابع» (retrieved snippets) section."""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.format import esc, fa_digits, fa_num, ltr

KIND_FA = {"text": "متن", "table": "جدول", "ocr": "متن OCR", "image": "تصویر/شکل"}


def _safe_markdown(text: str) -> str:
    """Neutralise Markdown image/link syntax coming from document text (no remote fetches)."""
    return text.replace("![", "\\![").replace("](", "\\](")


def render_citations(citations: list[dict[str, Any]]) -> None:
    """Show citation chips: file name, page number and evidence type."""
    if not citations:
        return
    chips = "".join(
        f'<span class="cite-chip">📄 {esc(ltr(c["file_name"]))}، صفحه {fa_digits(c["page"])}'
        f" · {esc(KIND_FA.get(c.get('kind', 'text'), 'متن'))}</span>"
        for c in citations
    )
    st.markdown("**ارجاعات:** " + chips, unsafe_allow_html=True)


def render_sources(chunks: list[dict[str, Any]]) -> None:
    """Expandable list of retrieved chunks with scores."""
    if not chunks:
        return
    with st.expander(f"منابع ({fa_num(len(chunks))})"):
        for i, hit in enumerate(chunks, start=1):
            c = hit["chunk"]
            score = fa_digits(f"{hit['score']:.2f}")
            kind = esc(KIND_FA.get(c["kind"], c["kind"]))
            st.markdown(
                f'<div class="src-meta">{fa_num(i)}. {esc(ltr(c["file_name"]))}، '
                f"صفحه {fa_digits(c['page'])} · {kind} · امتیاز {score}</div>",
                unsafe_allow_html=True,
            )
            body = _safe_markdown(c["text"])
            if c["kind"] == "table":
                st.markdown(body)
            else:
                st.markdown("> " + body.replace("\n", "\n> "))
            if i < len(chunks):
                st.divider()
