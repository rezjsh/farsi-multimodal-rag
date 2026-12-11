"""Evaluation controls and results (metrics tables, failures, CSV export)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from farsi_rag.client import RagClient

METRIC_FA = {
    "recall@1": "Recall@1", "recall@3": "Recall@3", "recall@5": "Recall@5",
    "precision@5": "Precision@5", "mrr@5": "MRR@5", "ndcg@5": "nDCG@5",
    "faithfulness": "وفاداری به منبع (Faithfulness)",
    "answer_relevancy": "مرتبط بودن پاسخ (Answer relevancy)",
    "citation_accuracy": "دقت ارجاع",
    "refusal_accuracy": "دقت امتناع (پرسش‌های بی‌پاسخ)",
    "false_refusal_rate": "نرخ امتناع نادرست",
    "avg_latency_ms": "میانگین تأخیر (میلی‌ثانیه)",
    "avg_groq_tokens": "میانگین توکن Groq در هر پرسش",
    "n_examples": "تعداد نمونه‌ها",
}  # fmt: skip
TYPE_FA = {"text": "متنی", "table": "جدول", "image": "تصویر", "multi_hop": "چندمرحله‌ای",
           "spelling_variant": "املای متفاوت", "zwnj": "نیم‌فاصله", "unanswerable": "بی‌پاسخ"}  # fmt: skip


def render_evaluation(client: RagClient) -> None:
    """Run evaluation on the golden dataset and show the report."""
    c1, c2, c3 = st.columns([2, 2, 1])
    skip_gen = c1.checkbox("فقط ارزیابی بازیابی (بدون Groq)", value=False,
                           help="بدون کلید Groq به‌صورت خودکار فقط بازیابی ارزیابی می‌شود.")  # fmt: skip
    limit = c2.number_input("حداکثر تعداد نمونه (۰ = همه)", min_value=0, value=0, step=5)
    run = c3.button("اجرای ارزیابی", type="primary")

    if run:
        with st.spinner("در حال اجرای ارزیابی… ممکن است چند دقیقه طول بکشد."):
            try:
                st.session_state["eval_report"] = client.run_evaluation(
                    skip_gen, int(limit) or None
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"ارزیابی ناموفق بود: {exc}")
    report = st.session_state.get("eval_report") or client.latest_evaluation()
    if not report:
        st.info("هنوز نتیجه‌ای وجود ندارد. ابتدا اسناد نمونه را ایندکس کنید و ارزیابی را اجرا کنید.")
        return
    _show_report(report)


def _show_report(report: dict[str, Any]) -> None:
    if not report.get("generation_ran"):
        st.warning("فقط معیارهای بازیابی محاسبه شده‌اند (تولید پاسخ اجرا نشد).")
    summary = report["summary"]
    st.subheader("معیارهای کلی")
    rows = [{"معیار": METRIC_FA[k], "مقدار": round(v, 3)} for k, v in summary.items()
            if k in METRIC_FA and v is not None]  # fmt: skip
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("به تفکیک نوع پرسش")
    by_type = [{"نوع": TYPE_FA.get(t, t), **{k: round(v, 3) for k, v in vals.items()}}
               for t, vals in report["by_type"].items()]  # fmt: skip
    st.dataframe(pd.DataFrame(by_type), use_container_width=True, hide_index=True)

    df = pd.DataFrame(report["rows"])
    st.download_button(
        "دانلود نتایج (CSV)",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="evaluation_results.csv",
        mime="text/csv",
    )

    failed = [r for r in report["rows"] if r.get("failed")]
    st.subheader(f"نمونه‌های ناموفق ({len(failed)})")
    for r in failed:
        with st.expander(f"{r['id']} — {r['question']}"):
            st.markdown(f"**دلیل:** {r.get('failure_reason', '-')}")
            st.markdown(f"**پاسخ تولیدشده:** {r.get('generated_answer') or '—'}")
            st.markdown(f"**پاسخ مرجع:** {r.get('ground_truth') or '—'}")
            st.markdown("**زمینهٔ بازیابی‌شده:**")
            st.text(r.get("retrieved_context", "")[:2500])
