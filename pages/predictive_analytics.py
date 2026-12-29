"""8. Predictive Analytics (Scikit-learn)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.predictive_models import infer_task_type, train_and_evaluate_model
from core.data_profiler import profile_dataframe
from database.repository import log_analysis
from visualization.charts import plot_confusion_matrix, plot_horizontal_bar
from visualization.dashboard import render_page_header


def render() -> None:
    render_page_header(
        "Predictive Analytics",
        "Train leakage-safe classification and regression pipelines with cross-validation and feature importance.",
    )

    df: pd.DataFrame | None = st.session_state.get("working_df")
    if df is None or df.empty:
        st.info("Load a dataset in **Upload Dataset** to build predictive models.")
        return

    profile = profile_dataframe(df)
    candidate_cols = [
        c for c in df.columns
        if c not in profile.get("identifier_columns", []) and c not in profile["text_columns"] and c not in profile["datetime_columns"]
    ]
    if len(candidate_cols) < 2:
        st.warning("This dataset does not have enough structured columns for predictive modeling.")
        return

    c1, c2 = st.columns(2)
    target_col = c1.selectbox("Target variable (what to predict)", candidate_cols, index=0)
    task = infer_task_type(df[target_col])
    if task == "invalid":
        st.warning(f"Column '{target_col}' is not suitable as a predictive target (e.g., too many unique text values). Choose another column.")
        return

    model_opts = ["Random Forest", "Logistic Regression"] if task == "classification" else ["Random Forest", "Linear Regression", "Ridge Regression"]
    model_choice = c2.selectbox(f"Model ({task.title()} detected)", model_opts)

    default_feats = [c for c in candidate_cols if c != target_col][:6]
    feature_cols = st.multiselect("Feature columns (predictors)", [c for c in candidate_cols if c != target_col], default=default_feats)

    o1, o2 = st.columns(2)
    test_size = o1.slider("Test split fraction", 0.15, 0.35, 0.20, 0.05)
    run_cv = o2.checkbox("Run 3-fold cross-validation on training split", value=True)

    if st.button("Train & Evaluate Model", type="primary"):
        if not feature_cols:
            st.error("Select at least one feature column.")
            return
        with st.spinner(f"Training {model_choice} ({task})..."):
            try:
                result = train_and_evaluate_model(
                    df=df,
                    target_col=target_col,
                    feature_cols=feature_cols,
                    model_choice=model_choice,
                    test_size=test_size,
                    run_cv=run_cv,
                )
                st.session_state["last_ml_result"] = result
                ds_id = st.session_state.get("active_dataset_id")
                if ds_id is not None:
                    log_analysis(
                        dataset_id=ds_id,
                        analysis_type=f"ML {result.task.title()} ({result.model_name})",
                        parameters={"target": target_col, "features": feature_cols, "test_size": test_size},
                        results_summary=result.metrics,
                    )
            except Exception as exc:
                st.error(f"Model training failed: {exc}")
                return

    res = st.session_state.get("last_ml_result")
    if res is None:
        return

    st.divider()
    st.subheader(f"Evaluation: {res.model_name} ({res.task.title()} → `{res.target_column}`)")
    st.caption(f"Train split: {res.train_size:,} rows | Test split: {res.test_size:,} rows")

    m_cols = st.columns(len(res.metrics))
    for idx, (k, v) in enumerate(res.metrics.items()):
        m_cols[idx].metric(k, f"{v:.4f}" if isinstance(v, float) else str(v))

    if res.cv_summary:
        st.info(
            f"3-Fold Cross-Validation ({res.cv_summary['metric']}): "
            f"**{res.cv_summary['mean']:.4f} ± {res.cv_summary['std']:.4f}**"
        )

    p1, p2 = st.columns(2)
    if res.confusion_matrix is not None and res.class_labels is not None:
        p1.plotly_chart(plot_confusion_matrix(res.confusion_matrix, res.class_labels), use_container_width=True)
    if res.feature_importance is not None and not res.feature_importance.empty:
        target_col_ui = p2 if res.confusion_matrix is not None else st
        target_col_ui.plotly_chart(
            plot_horizontal_bar(res.feature_importance.head(12), "Feature", "Importance", "Top Feature Importance"),
            use_container_width=True,
        )

    with st.expander("Leakage Prevention & Limitations"):
        for w in res.warnings_and_limitations:
            st.markdown(f"- {w}")
