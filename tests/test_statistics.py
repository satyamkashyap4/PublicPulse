"""Unit tests for descriptive statistics and hypothesis tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics.descriptive import compute_correlation_matrix, compute_numeric_summary
from analytics.statistical_tests import (
    compute_mean_confidence_interval,
    run_chi_square_test,
    run_independent_ttest,
    run_ols_regression,
    run_one_way_anova,
    run_pearson_correlation,
    run_spearman_correlation,
)


def _sample_stats_df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 200
    x = rng.normal(50, 10, n)
    y = 2.0 * x + rng.normal(0, 5, n)
    grp = rng.choice(["A", "B", "C"], size=n)
    score = np.where(grp == "A", 4.5, np.where(grp == "B", 3.2, 2.1)) + rng.normal(0, 0.4, n)
    cat2 = np.where(grp == "A", "High", np.where(grp == "B", "Mid", "Low"))
    return pd.DataFrame({"x": x, "y": y, "group": grp, "score": score, "tier": cat2})


def test_numeric_summary_and_correlation():
    df = _sample_stats_df()
    summary = compute_numeric_summary(df)
    assert not summary.empty
    assert "Mean" in summary.columns and "Std Dev" in summary.columns

    corr = compute_correlation_matrix(df)
    assert corr.loc["x", "y"] > 0.85


def test_pearson_and_spearman_and_type_guard():
    df = _sample_stats_df()
    p_res = run_pearson_correlation(df, "x", "y")
    assert p_res.significant is True
    assert p_res.statistic_value > 0.85

    s_res = run_spearman_correlation(df, "x", "y")
    assert s_res.significant is True

    with pytest.raises(TypeError):
        run_pearson_correlation(df, "group", "y")


def test_chi_square_ttest_anova_ci_ols():
    df = _sample_stats_df()
    chi = run_chi_square_test(df, "group", "tier")
    assert chi.significant is True

    tt = run_independent_ttest(df, "score", "group", "A", "C")
    assert tt.significant is True
    assert tt.statistic_value > 0

    av = run_one_way_anova(df, "score", "group")
    assert av.significant is True

    ci = compute_mean_confidence_interval(df, "x", confidence=0.95)
    assert ci["ci_lower"] < ci["mean"] < ci["ci_upper"]

    ols = run_ols_regression(df, "y", ["x"])
    assert ols["r_squared"] > 0.85
    assert not ols["coefficients"].empty
