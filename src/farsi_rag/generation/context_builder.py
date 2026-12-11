"""Build the numbered context block sent to the LLM."""

from __future__ import annotations

from farsi_rag.indexing.schemas import RetrievedChunk

KIND_LABEL_FA = {
    "text": "متن",
    "ocr": "متن استخراج‌شده با OCR از تصویر/اسکن",
    "table": "جدول",
    "image": "توضیح تصویر/شکل",
}


def citation_tag(file_name: str, page: int) -> str:
    """The literal citation tag the model must copy."""
    return f"[{file_name}, page {page}]"


def build_context(hits: list[RetrievedChunk], max_chars: int = 6000) -> str:
    """Render retrieved chunks as numbered, tagged source blocks."""
    blocks: list[str] = []
    used = 0
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        block = (
            f"### منبع {i}\n"
            f"برچسب ارجاع: {citation_tag(c.file_name, c.page)}\n"
            f"نوع: {KIND_LABEL_FA.get(c.kind, c.kind)}\n"
            f"محتوا:\n{c.text}"
        )
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def build_user_message(question: str, context: str) -> str:
    """Compose the user turn: sources followed by the question."""
    return f"منابع:\n{context}\n\nپرسش: {question}\n\nپاسخ فارسی (با برچسب ارجاع پس از هر ادعا):"
