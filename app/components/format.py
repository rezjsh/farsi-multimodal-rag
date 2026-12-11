"""Display helpers: Persian digits, units and bidi-safe fragments for the RTL UI."""

from __future__ import annotations

from datetime import datetime
from html import escape

__all__ = ["esc", "fa_date", "fa_digits", "fa_num", "human_size_fa", "ltr"]

_FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
LRI, PDI = "⁦", "⁩"  # left-to-right isolate: keeps "2026-10-19 07:27" in reading order


def fa_digits(value: object) -> str:
    """Western digits -> Persian digits."""
    return str(value).translate(_FA)


def fa_num(value: object) -> str:
    """Number for display (Persian digits)."""
    return fa_digits(value)


def ltr(text: str) -> str:
    """Wrap Latin/number text so it keeps its order inside an RTL sentence."""
    return f"{LRI}{text}{PDI}"


def esc(text: object) -> str:
    """HTML-escape text before putting it inside ``unsafe_allow_html`` markup."""
    return escape(str(text), quote=True)


def human_size_fa(n: int) -> str:
    """Bytes as «۱٫۲ مگابایت» / «۱۴۷ کیلوبایت»."""
    if n >= 1024 * 1024:
        return f"{fa_digits(f'{n / 1024 / 1024:.1f}').replace('.', '٫')} مگابایت"
    return f"{fa_digits(max(1, n // 1024))} کیلوبایت"


def fa_date(iso: str) -> str:
    """ISO timestamp -> «۲۰۲۶-۱۰-۱۹ ۰۷:۲۷» (local time, direction-isolated)."""
    try:
        dt = datetime.fromisoformat(iso).astimezone()
        return ltr(fa_digits(dt.strftime("%Y-%m-%d %H:%M")))
    except (ValueError, TypeError):
        return fa_digits(iso[:16].replace("T", " "))
