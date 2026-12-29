"""Statistically rigorous hypothesis testing, correlations, ANOVA, CIs, and OLS regression."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class StatTestResult:
    """Structured result for any statistical test with full plain-English explanation."""

    test_name: str
    question: str
    null_hypothesis: str
    alternative_hypothesis: str
    statistic_name: str
    statistic_value: float
    p_value: Optional[float]
    alpha: float
    significant: bool
    confidence_interval: Optional[str]
    effect_size: Optional[str]
    interpretation: str
    assumptions_and_limitations: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


def _check_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in dataset.")
    if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
        raise TypeError(f"Column '{col}' is not numeric (dtype: {df[col].dtype}).")
    return pd.to_numeric(df[col], errors="coerce")


def run_pearson_correlation(df: pd.DataFrame, col_x: str, col_y: str, alpha: float = 0.05) -> StatTestResult:
    sx = _check_numeric(df, col_x)
    sy = _check_numeric(df, col_y)
    paired = pd.concat([sx, sy], axis=1).dropna()
    if len(paired) < 3:
        raise ValueError("Pearson correlation requires at least 3 paired non-null numeric observations.")
    if paired.iloc[:, 0].nunique() < 2 or paired.iloc[:, 1].nunique() < 2:
        raise ValueError("Both variables must have non-zero variance for Pearson correlation.")

    r, p = stats.pearsonr(paired.iloc[:, 0], paired.iloc[:, 1])
    n = len(paired)

    # Fisher z 95% confidence interval
    ci_str = None
    if n > 3 and abs(r) < 0.999999:
        z = np.arctanh(r)
        se = 1.0 / np.sqrt(n - 3)
        z_crit = stats.norm.ppf(1 - alpha / 2)
        lo, hi = np.tanh(z - z_crit * se), np.tanh(z + z_crit * se)
        ci_str = f"[{lo:.4f}, {hi:.4f}] ({int((1-alpha)*100)}% CI)"

    sig = bool(p < alpha)
    direction = "positive" if r > 0 else "negative"
    strength = "negligible" if abs(r) < 0.1 else "weak" if abs(r) < 0.3 else "moderate" if abs(r) < 0.5 else "strong"
    interp = (
        f"There is a statistically significant {strength} {direction} linear correlation between "
        f"{col_x} and {col_y} (r = {r:.4f}, p = {p:.4g}, n = {n:,})."
        if sig
        else f"No statistically significant linear correlation was detected between {col_x} and {col_y} "
        f"(r = {r:.4f}, p = {p:.4g}, alpha = {alpha}, n = {n:,})."
    )
    return StatTestResult(
        test_name="Pearson Correlation",
        question=f"Is there a linear relationship between '{col_x}' and '{col_y}'?",
        null_hypothesis=f"H0: The population linear correlation ρ({col_x}, {col_y}) = 0.",
        alternative_hypothesis=f"H1: The population linear correlation ρ({col_x}, {col_y}) ≠ 0.",
        statistic_name="Pearson r",
        statistic_value=float(r),
        p_value=float(p),
        alpha=alpha,
        significant=sig,
        confidence_interval=ci_str,
        effect_size=f"r² = {r**2:.4f} ({r**2*100:.1f}% shared linear variance)",
        interpretation=interp,
        assumptions_and_limitations=[
            "Assumes a linear relationship between continuous variables.",
            "Sensitive to outliers and non-normal distributions.",
            "Correlation does not imply causation.",
        ],
        details={"n": n},
    )


def run_spearman_correlation(df: pd.DataFrame, col_x: str, col_y: str, alpha: float = 0.05) -> StatTestResult:
    sx = _check_numeric(df, col_x)
    sy = _check_numeric(df, col_y)
    paired = pd.concat([sx, sy], axis=1).dropna()
    if len(paired) < 3:
        raise ValueError("Spearman correlation requires at least 3 paired non-null numeric observations.")
    if paired.iloc[:, 0].nunique() < 2 or paired.iloc[:, 1].nunique() < 2:
        raise ValueError("Both variables must have non-zero variance for Spearman correlation.")

    rho, p = stats.spearmanr(paired.iloc[:, 0], paired.iloc[:, 1])
    n = len(paired)
    sig = bool(p < alpha)
    direction = "positive" if rho > 0 else "negative"
    strength = "negligible" if abs(rho) < 0.1 else "weak" if abs(rho) < 0.3 else "moderate" if abs(rho) < 0.5 else "strong"
    interp = (
        f"There is a statistically significant {strength} {direction} monotonic association between "
        f"{col_x} and {col_y} (ρ = {rho:.4f}, p = {p:.4g}, n = {n:,})."
        if sig
        else f"No statistically significant monotonic association was found between {col_x} and {col_y} "
        f"(ρ = {rho:.4f}, p = {p:.4g}, alpha = {alpha}, n = {n:,})."
    )
    return StatTestResult(
        test_name="Spearman Rank Correlation",
        question=f"Is there a monotonic relationship between '{col_x}' and '{col_y}'?",
        null_hypothesis=f"H0: The population rank correlation ρs({col_x}, {col_y}) = 0.",
        alternative_hypothesis=f"H1: The population rank correlation ρs({col_x}, {col_y}) ≠ 0.",
        statistic_name="Spearman ρ",
        statistic_value=float(rho),
        p_value=float(p),
        alpha=alpha,
        significant=sig,
        confidence_interval=None,
        effect_size=f"|ρ| = {abs(rho):.4f} ({strength})",
        interpretation=interp,
        assumptions_and_limitations=[
            "Non-parametric; well-suited for ordinal (e.g., Likert) or skewed numeric data.",
            "Detects monotonic relationships but may miss non-monotonic patterns.",
            "Does not establish causation.",
        ],
        details={"n": n},
    )


def run_chi_square_test(df: pd.DataFrame, col_a: str, col_b: str, alpha: float = 0.05) -> StatTestResult:
    if col_a not in df.columns or col_b not in df.columns:
        raise ValueError("Selected columns must exist in the dataset.")
    sub = df[[col_a, col_b]].dropna()
    if sub.empty:
        raise ValueError("No non-null paired observations available for Chi-square test.")
    if sub[col_a].nunique() < 2 or sub[col_b].nunique() < 2:
        raise ValueError("Both categorical columns must have at least 2 unique categories.")
    if sub[col_a].nunique() > 30 or sub[col_b].nunique() > 30:
        raise ValueError("Selected column has too many unique categories (>30) for a meaningful Chi-square test.")

    contingency = pd.crosstab(sub[col_a], sub[col_b])
    chi2, p, dof, expected = stats.chi2_contingency(contingency)
    n = int(contingency.to_numpy().sum())
    min_dim = min(contingency.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if (n > 0 and min_dim > 0) else 0.0
    low_expected_pct = float((expected < 5).mean() * 100.0)

    sig = bool(p < alpha)
    interp = (
        f"'{col_a}' and '{col_b}' are statistically associated (χ² = {chi2:.4f}, df = {dof}, "
        f"p = {p:.4g}, Cramér's V = {cramers_v:.4f}). The observed distribution differs significantly "
        "from what would be expected under independence."
        if sig
        else f"No statistically significant association was found between '{col_a}' and '{col_b}' "
        f"(χ² = {chi2:.4f}, df = {dof}, p = {p:.4g}, alpha = {alpha})."
    )
    assumptions = [
        "Observations must be independent.",
        "Best accuracy when expected cell counts are ≥ 5.",
        "Cramér's V measures association strength (0 = none, 1 = complete).",
    ]
    if low_expected_pct > 20.0:
        assumptions.append(f"Warning: {low_expected_pct:.1f}% of expected cells are below 5; interpret p-value cautiously.")

    return StatTestResult(
        test_name="Chi-Square Test of Independence",
        question=f"Are categorical variables '{col_a}' and '{col_b}' independent of each other?",
        null_hypothesis=f"H0: '{col_a}' and '{col_b}' are statistically independent.",
        alternative_hypothesis=f"H1: '{col_a}' and '{col_b}' are associated (not independent).",
        statistic_name="χ² statistic",
        statistic_value=float(chi2),
        p_value=float(p),
        alpha=alpha,
        significant=sig,
        confidence_interval=None,
        effect_size=f"Cramér's V = {cramers_v:.4f}",
        interpretation=interp,
        assumptions_and_limitations=assumptions,
        details={"dof": int(dof), "n": n, "low_expected_pct": round(low_expected_pct, 2)},
    )


def run_independent_ttest(
    df: pd.DataFrame,
    numeric_col: str,
    group_col: str,
    group_a: Any,
    group_b: Any,
    alpha: float = 0.05,
) -> StatTestResult:
    num_s = _check_numeric(df, numeric_col)
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found.")

    a = num_s[df[group_col] == group_a].dropna()
    b = num_s[df[group_col] == group_b].dropna()
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Each selected group must contain at least 2 non-null numeric observations.")

    # Welch's t-test (safer when variances/sample sizes differ)
    t_stat, p = stats.ttest_ind(a, b, equal_var=False)
    diff = float(a.mean() - b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    na, nb = len(a), len(b)
    se = np.sqrt(va / na + vb / nb)
    # Welch-Satterthwaite df
    denom = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    dof = float(((va / na + vb / nb) ** 2) / denom) if denom > 0 else float(na + nb - 2)
    t_crit = float(stats.t.ppf(1 - alpha / 2, df=dof))
    ci_str = f"[{diff - t_crit * se:.4f}, {diff + t_crit * se:.4f}] ({int((1-alpha)*100)}% CI for mean diff)"

    pooled_sd = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    cohens_d = float(diff / pooled_sd) if pooled_sd > 0 else 0.0

    sig = bool(p < alpha)
    interp = (
        f"Mean '{numeric_col}' differs significantly between '{group_a}' (mean = {a.mean():.3f}, n = {na:,}) "
        f"and '{group_b}' (mean = {b.mean():.3f}, n = {nb:,}); Δ = {diff:.3f}, p = {p:.4g}."
        if sig
        else f"No statistically significant difference in mean '{numeric_col}' between '{group_a}' "
        f"(mean = {a.mean():.3f}) and '{group_b}' (mean = {b.mean():.3f}); p = {p:.4g}."
    )
    return StatTestResult(
        test_name="Independent Two-Sample t-Test (Welch)",
        question=f"Does the average '{numeric_col}' differ between '{group_a}' and '{group_b}'?",
        null_hypothesis=f"H0: μ({group_a}) = μ({group_b}).",
        alternative_hypothesis=f"H1: μ({group_a}) ≠ μ({group_b}).",
        statistic_name="Welch's t",
        statistic_value=float(t_stat),
        p_value=float(p),
        alpha=alpha,
        significant=sig,
        confidence_interval=ci_str,
        effect_size=f"Cohen's d = {cohens_d:.4f}",
        interpretation=interp,
        assumptions_and_limitations=[
            "Uses Welch's adjustment so equal variances are not required.",
            "Assumes independent observations and approximate normality of sample means (robust for large n via CLT).",
        ],
        details={"mean_a": float(a.mean()), "mean_b": float(b.mean()), "n_a": na, "n_b": nb, "df": round(dof, 2)},
    )


def run_one_way_anova(df: pd.DataFrame, numeric_col: str, group_col: str, alpha: float = 0.05) -> StatTestResult:
    num_s = _check_numeric(df, numeric_col)
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found.")

    temp = pd.DataFrame({"val": num_s, "grp": df[group_col]}).dropna()
    grouped = [grp["val"].to_numpy() for _, grp in temp.groupby("grp") if len(grp) >= 2]
    group_names = [str(name) for name, grp in temp.groupby("grp") if len(grp) >= 2]
    if len(grouped) < 2:
        raise ValueError("One-way ANOVA requires at least 2 groups with ≥ 2 non-null observations each.")
    if len(grouped) > 25:
        raise ValueError("Grouping column has too many groups (>25) for readable ANOVA.")

    f_stat, p = stats.f_oneway(*grouped)
    overall_mean = temp["val"].mean()
    ss_between = sum(len(g) * (g.mean() - overall_mean) ** 2 for g in grouped)
    ss_total = float(((temp["val"] - overall_mean) ** 2).sum())
    eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0

    group_summary = (
        temp.groupby("grp")["val"]
        .agg(["count", "mean", "std"])
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )

    sig = bool(p < alpha)
    interp = (
        f"At least one '{group_col}' group has a statistically different mean '{numeric_col}' "
        f"(F = {f_stat:.4f}, p = {p:.4g}, η² = {eta_sq:.4f})."
        if sig
        else f"No statistically significant difference in mean '{numeric_col}' was detected across "
        f"'{group_col}' groups (F = {f_stat:.4f}, p = {p:.4g})."
    )
    return StatTestResult(
        test_name="One-Way ANOVA",
        question=f"Does average '{numeric_col}' differ across categories of '{group_col}'?",
        null_hypothesis=f"H0: All group means of '{numeric_col}' across '{group_col}' are equal.",
        alternative_hypothesis="H1: At least one group mean differs from the others.",
        statistic_name="F statistic",
        statistic_value=float(f_stat),
        p_value=float(p),
        alpha=alpha,
        significant=sig,
        confidence_interval=None,
        effect_size=f"η² (Eta-squared) = {eta_sq:.4f} ({eta_sq*100:.1f}% variance explained)",
        interpretation=interp,
        assumptions_and_limitations=[
            "Assumes independent groups, approximate normality of residuals, and similar group variances.",
            "ANOVA indicates that at least one group differs, not which specific pairs differ.",
        ],
        details={"groups": group_names, "group_stats": group_summary},
    )


def compute_mean_confidence_interval(
    df: pd.DataFrame,
    numeric_col: str,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Compute parametric t-based confidence interval for a column mean."""
    s = _check_numeric(df, numeric_col).dropna()
    if len(s) < 2:
        raise ValueError(f"Column '{numeric_col}' needs at least 2 non-null values.")
    n = len(s)
    mean = float(s.mean())
    se = float(stats.sem(s))
    lo, hi = stats.t.interval(confidence, df=n - 1, loc=mean, scale=se)
    return {
        "column": numeric_col,
        "n": n,
        "mean": round(mean, 4),
        "std_error": round(se, 4),
        "confidence_level": confidence,
        "ci_lower": round(float(lo), 4),
        "ci_upper": round(float(hi), 4),
        "margin_of_error": round(float((hi - lo) / 2), 4),
    }


def run_ols_regression(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Fit an Ordinary Least Squares (OLS) regression using Statsmodels."""
    import statsmodels.api as sm

    y = _check_numeric(df, target_col)
    if not feature_cols:
        raise ValueError("Select at least one numeric feature column for regression.")

    valid_feats = []
    for col in feature_cols:
        if col == target_col:
            continue
        _check_numeric(df, col)
        valid_feats.append(col)
    if not valid_feats:
        raise ValueError("Select at least one valid numeric predictor distinct from the target.")

    sub = df[[target_col] + valid_feats].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < len(valid_feats) + 5:
        raise ValueError("Not enough complete observations to fit OLS regression reliably.")

    X = sm.add_constant(sub[valid_feats])
    model = sm.OLS(sub[target_col], X).fit()
    conf = model.conf_int(alpha=alpha)

    coef_rows = []
    for name in model.params.index:
        coef_rows.append(
            {
                "Term": name,
                "Coefficient": round(float(model.params[name]), 5),
                "Std Error": round(float(model.bse[name]), 5),
                "t-stat": round(float(model.tvalues[name]), 4),
                "p-value": float(model.pvalues[name]),
                f"CI Lower ({int((1-alpha)*100)}%)": round(float(conf.loc[name, 0]), 5),
                f"CI Upper ({int((1-alpha)*100)}%)": round(float(conf.loc[name, 1]), 5),
                "Significant": bool(model.pvalues[name] < alpha),
            }
        )

    return {
        "n_obs": int(model.nobs),
        "r_squared": round(float(model.rsquared), 4),
        "adj_r_squared": round(float(model.rsquared_adj), 4),
        "f_statistic": round(float(model.fvalue), 4) if model.fvalue is not None else None,
        "f_pvalue": float(model.f_pvalue) if model.f_pvalue is not None else None,
        "aic": round(float(model.aic), 2),
        "bic": round(float(model.bic), 2),
        "coefficients": pd.DataFrame(coef_rows),
        "interpretation": (
            f"The OLS model explains {model.rsquared*100:.1f}% of variance in '{target_col}' "
            f"(R² = {model.rsquared:.4f}, Adjusted R² = {model.rsquared_adj:.4f}, n = {int(model.nobs):,})."
        ),
        "assumptions": [
            "Assumes linearity, independence of errors, homoscedasticity, and no severe multicollinearity.",
            "Observational survey regressions show association, not causal effect.",
        ],
    }
