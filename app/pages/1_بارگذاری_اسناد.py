"""Upload & manage documents."""

from __future__ import annotations

import streamlit as st  # noqa: F401
from components.sidebar import setup_page
from components.upload import render_documents, render_upload

client = setup_page("بارگذاری اسناد", "📤")
render_upload(client)
st.divider()
render_documents(client)
