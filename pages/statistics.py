"""5. Advanced Statistical Analysis & Hypothesis Testing."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.statistical_tests import (
    StatTestResult,
    compute_mean_confidence_interval,
    run_chi_square_test,
    run_independent_ttest,
    run_ols_regression,
    run_one_way_anova,
    run_pearson_correlation,
    run_spearman_correlation,
)
from core.data_profiler import profile_dataframe
from database.repository import log_analysis
from utils.helpers import format_pvalue
from visualization.dashboard import render_page_header


def _render_result_card(res: StatTestResult) -> None:
    st.markdown(f"### {res.test_name}")
    st.markdown(f"**Question answered:** {res.question}")
    st.markdown(f"- **H₀:** {res.null_hypothesis}\n- **H₁:** {res.alternative_hypothesis}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(res.statistic_name, f"{res.statistic_value:.4f}")
    c2.metric("p-value", format_pvalue(res.p_value))
    c3.metric("Decision (α=" + str(res.alpha) + ")", "Reject H₀" if res.significant else "Fail to reject H₀")
    c4.metric("Effect Size", res.effect_size or "—")

    if res.confidence_interval:
        st.caption(f"Confidence Interval: {res.confidence_interval}")

    if res.significant:
        st.success(res.interpretation)
    else:
        st.info(res.interpretation)

    with st.expander("Assumptions & Limitations"):
        for a in res.assumptions_and_limitations:
            st.markdown(f"- {a}")

    # Persist concise summary note for PDF reports
    notes = st.session_state.setdefault("stat_notes", [])
    note = f"{res.test_name}: {res.statistic_name}={res.statistic_value:.4f}, p={format_pvalue(res.p_value)} — {res.interpretation}"
    if note not in notes:
        notes.append(note)

    ds_id = st.session_state.get("active_dataset_id")
    if ds_id is not None:
        log_analysis(
            dataset_id=ds_id,
            analysis_type=res.test_name,
            parameters={"question": res.question, "alpha": res.alpha},
            results_summary={"stat": res.statistic_value, "p_value": res.p_value, "significant": res.significant},
        )


def render() -> None:
    render_page_header(
        "Advanced Statistical Analysis",
        "Type-safe hypothesis tests, correlations, confidence intervals, ANOVA, and OLS regression with full interpretation.",
    )

    df: pd.DataFrame | None = st.session_state.get("working_df")
    if df is None or df.empty:
        st.info("Load a dataset in **Upload Dataset** to run statistical tests.")
        return

    profile = profile_dataframe(df)
    num_cols = profile["numeric_columns"]
    cat_cols = profile["categorical_columns"] + profile["boolean_columns"]
    alpha = st.slider("Significance level (α)", 0.01, 0.10, 0.05, 0.01)

    test_choice = st.selectbox(
        "Choose statistical method",
        [
            "Pearson Correlation",
            "Spearman Rank Correlation",
            "Chi-Square Test of Independence",
            "Independent t-Test (Welch)",
            "One-Way ANOVA",
            "Confidence Interval for Mean",
            "OLS Linear Regression",
        ],
    )

    try:
        if test_choice in ("Pearson Correlation", "Spearman Rank Correlation"):
            if len(num_cols) < 2:
                st.warning("This test requires at least 2 numeric columns.")
                return
            c1, c2 = st.columns(2)
            x = c1.selectbox("Variable X (numeric)", num_cols, index=0)
            y = c2.selectbox("Variable Y (numeric)", [c for c in num_cols if c != x], index=0)
            if st.button("Run Test", type="primary"):
                res = (
                    run_pearson_correlation(df, x, y, alpha=alpha)
                    if test_choice == "Pearson Correlation"
                    else run_spearman_correlation(df, x, y, alpha=alpha)
                )
                _render_result_card(res)

        elif test_choice == "Chi-Square Test of Independence":
            if len(cat_cols) < 2:
                st.warning("This test requires at least 2 categorical columns.")
                return
            c1, c2 = st.columns(2)
            a = c1.selectbox("Categorical Variable A", cat_cols, index=0)
            b = c2.selectbox("Categorical Variable B", [c for c in cat_cols if c != a], index=0)
            if st.button("Run Test", type="primary"):
                _render_result_card(run_chi_square_test(df, a, b, alpha=alpha))

        elif test_choice == "Independent t-Test (Welch)":
            if not num_cols or not cat_cols:
                st.warning("Requires 1 numeric column and 1 categorical grouping column.")
                return
            c1, c2 = st.columns(2)
            num_c = c1.selectbox("Numeric outcome", num_cols)
            grp_c = c2.selectbox("Grouping variable", cat_cols)
            groups = sorted(df[grp_c].dropna().unique().tolist())
            if len(groups) < 2:
                st.warning("Grouping column must have at least 2 distinct values.")
                return
            g1, g2 = st.columns(2)
            ga = g1.selectbox("Group A", groups, index=0)
            gb = g2.selectbox("Group B", [g for g in groups if g != ga], index=0)
            if st.button("Run Test", type="primary"):
                _render_result_card(run_independent_ttest(df, num_c, grp_c, ga, gb, alpha=alpha))

        elif test_choice == "One-Way ANOVA":
            if not num_cols or not cat_cols:
                st.warning("Requires 1 numeric column and 1 categorical grouping column.")
                return
            c1, c2 = st.columns(2)
            num_c = c1.selectbox("Numeric outcome", num_cols)
            grp_c = c2.selectbox("Grouping variable", cat_cols)
            if st.button("Run Test", type="primary"):
                res = run_one_way_anova(df, num_c, grp_c, alpha=alpha)
                _render_result_card(res)
                if res.details.get("group_stats"):
                    st.markdown("#### Group Means Summary")
                    st.dataframe(pd.DataFrame(res.details["group_stats"]), use_container_width=True, hide_index=True)

        elif test_choice == "Confidence Interval for Mean":
            if not num_cols:
                st.warning("Requires at least 1 numeric column.")
                return
            num_c = st.selectbox("Numeric column", num_cols)
            conf = st.slider("Confidence level", 0.80, 0.99, 0.95, 0.01)
            if st.button("Calculate Confidence Interval", type="primary"):
                ci = compute_mean_confidence_interval(df, num_c, confidence=conf)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Sample Mean", f"{ci['mean']:.4f}")
                m2.metric("Lower Bound", f"{ci['ci_lower']:.4f}")
                m3.metric("Upper Bound", f"{ci['ci_upper']:.4f}")
                m4.metric("Margin of Error", f"±{ci['margin_of_error']:.4f}")
                st.info(
                    f"We are {int(conf*100)}% confident that the true population mean of '{num_c}' "
                    f"lies between {ci['ci_lower']:.4f} and {ci['ci_upper']:.4f} (n = {ci['n']:,})."
                )

        elif test_choice == "OLS Linear Regression":
            if len(num_cols) < 2:
                st.warning("Requires at least 2 numeric columns (1 target + ≥1 predictor).")
                return
            target = st.selectbox("Dependent variable (Y)", num_cols, index=0)
            feats = st.multiselect("Independent variables (X)", [c for c in num_cols if c != target], default=[c for c in num_cols if c != target][:3])
            if st.button("Fit OLS Regression", type="primary"):
                reg = run_ols_regression(df, target, feats, alpha=alpha)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("R²", f"{reg['r_squared']:.4f}")
                m2.metric("Adjusted R²", f"{reg['adj_r_squared']:.4f}")
                m3.metric("F-stat", f"{reg['f_statistic']:.3f}" if reg["f_statistic"] is not None else "N/A")
                m4.metric("Observations", f"{reg['n_obs']:,}")
                st.success(reg["interpretation"])
                st.dataframe(reg["coefficients"], use_container_width=True, hide_index=True)
                with st.expander("Assumptions & Limitations"):
                    for a in reg["assumptions"]:
                        st.markdown(f"- {a}")

    except Exception as exc:
        st.error(f"Could not run {test_choice}: {exc}")
