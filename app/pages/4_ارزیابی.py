"""Evaluation dashboard."""

from __future__ import annotations

from components.evaluation_dashboard import render_evaluation
from components.sidebar import setup_page

client = setup_page("ارزیابی", "📊")
render_evaluation(client)
