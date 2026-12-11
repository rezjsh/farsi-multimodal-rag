"""Persian chat UI: history, streaming answers, citations, images and feedback."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import streamlit as st

from components.citations import render_citations, render_sources
from components.format import esc, fa_digits
from components.image_gallery import render_image_gallery
from farsi_rag.client import RagClient

SAMPLE_QUESTIONS = [
    "این گزارش دربارهٔ چیست؟",
    "دقت مدل حکیم طبق جدول چقدر است؟",
    "مجموعه‌داده شامل چند سند است؟",
    "شکل ۳ چه چیزی را نشان می‌دهد؟",
    "روش بازیابی استفاده‌شده چیست؟",
]
GENERIC_ERROR = "خطایی هنگام پاسخ‌دهی رخ داد. لطفاً دوباره تلاش کنید."


def _history_for_backend(messages: list[dict[str, Any]], limit: int = 6) -> list[dict[str, str]]:
    return [{"role": m["role"], "content": m["content"]} for m in messages[-limit:]]


def _render_assistant(client: RagClient, msg: dict[str, Any], idx: int) -> None:
    data = msg.get("data")
    if msg.get("refused"):
        st.markdown(f'<div class="refusal">{esc(msg["content"])}</div>', unsafe_allow_html=True)
    else:
        st.markdown(msg["content"])
    if not data:
        return
    render_citations(data.get("citations", []))
    render_image_gallery(client, data.get("retrieved_images", []))
    render_sources(data.get("retrieved_chunks", []))
    seconds = fa_digits(f"{data.get('latency_ms', 0) / 1000:.1f}")
    tokens = f" · توکن: {fa_digits(data['total_tokens'])}" if data.get("total_tokens") else ""
    st.caption(f"مدل: {data.get('model', '-')} · زمان پاسخ: {seconds} ثانیه{tokens}")
    voted = msg.get("feedback")
    c1, c2, _ = st.columns([1, 1, 10])
    for col, rating, icon in ((c1, "up", "👍"), (c2, "down", "👎")):
        if col.button(icon, key=f"fb_{rating}_{idx}", disabled=voted is not None,
                      type="primary" if voted == rating else "secondary"):  # fmt: skip
            question = st.session_state["messages"][idx - 1]["content"] if idx > 0 else ""
            try:
                client.feedback(question, msg["content"], rating)
                msg["feedback"] = rating
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"ثبت بازخورد ناموفق بود: {exc}")


def _answer(
    client: RagClient, question: str, doc_ids: list[str] | None, history
) -> dict[str, Any] | None:
    """Stream (local mode) or fetch (API mode) the answer; returns the final payload."""
    final: dict[str, Any] = {}

    def deltas() -> Iterator[str]:
        for kind, payload in client.query_stream(question, doc_ids, history):
            if kind == "delta":
                yield str(payload)
            else:
                final.update(payload)

    try:
        if client.mode == "local":
            st.write_stream(deltas())  # progressive display; replaced by the validated answer
        else:
            with st.spinner("در حال جستجو و تولید پاسخ…"):
                for _ in deltas():
                    pass
    except Exception as exc:  # noqa: BLE001
        msg = getattr(exc, "message_fa", None) or (
            str(exc) if exc.__class__.__name__ == "BackendError" else GENERIC_ERROR
        )
        st.error(msg)
        return None
    return final or None


def render_chat(client: RagClient) -> None:
    """Main chat view."""
    messages: list[dict[str, Any]] = st.session_state.setdefault("messages", [])
    doc_ids = st.session_state.get("selected_docs") or None

    top = st.columns([5, 2])
    if messages and top[1].button("پاک کردن گفتگو", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    if not messages:
        st.markdown("**نمونه پرسش‌ها:**")
        per_row = 2  # wide buttons: long Persian questions must not be truncated with «…»
        for start in range(0, len(SAMPLE_QUESTIONS), per_row):
            row = SAMPLE_QUESTIONS[start : start + per_row]
            for col, q in zip(st.columns(per_row), row, strict=False):
                if col.button(q, key=f"sample_{q}", use_container_width=True):
                    st.session_state["pending_question"] = q
                    st.rerun()

    for i, m in enumerate(messages):
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                _render_assistant(client, m, i)
            else:
                st.markdown(m["content"])

    question = st.chat_input("پرسش خود را دربارهٔ اسناد بنویسید…") or st.session_state.pop(
        "pending_question", None
    )
    if not question:
        return

    history = _history_for_backend(messages)
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        data = _answer(client, question, doc_ids, history)
    if data is None:
        messages.pop()  # failed turn is not kept in history
        return
    messages.append(
        {"role": "assistant", "content": data["answer"], "refused": data["refused"], "data": data}
    )
    st.rerun()
