"""Chat with the indexed documents."""

from __future__ import annotations

from components.chat import render_chat
from components.sidebar import setup_page

client = setup_page("گفتگو با اسناد", "💬")
render_chat(client)
