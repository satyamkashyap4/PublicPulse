"""Predictive analytics using Scikit-learn with strict leakage prevention and CV."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class ModelEvaluationResult:
    """Unified evaluation output for classification and regression models."""

    task: str  # "classification" or "regression"
    model_name: str
    target_column: str
    feature_columns: List[str]
    train_size: int
    test_size: int
    metrics: Dict[str, Any]
    cv_summary: Optional[Dict[str, float]]
    confusion_matrix: Optional[List[List[int]]] = None
    class_labels: Optional[List[str]] = None
    feature_importance: Optional[pd.DataFrame] = None
    warnings_and_limitations: List[str] = field(default_factory=list)


def infer_task_type(series: pd.Series) -> str:
    """Determine whether a target column is suited for classification or regression."""
    non_null = series.dropna()
    if non_null.empty:
        return "invalid"
    if pd.api.types.is_numeric_dtype(non_null) and not pd.api.types.is_bool_dtype(non_null):
        if non_null.nunique() <= 5 and set(non_null.unique()).issubset({0, 1, 2, 3, 4, 5}):
            return "classification"
        return "regression"
    if non_null.nunique() <= 15:
        return "classification"
    return "invalid"


def train_and_evaluate_model(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    model_choice: str = "Random Forest",
    test_size: float = 0.2,
    random_state: int = 42,
    run_cv: bool = True,
) -> ModelEvaluationResult:
    """Train a leakage-safe sklearn Pipeline with preprocessing, evaluation, and optional CV."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        precision_score,
        r2_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    clean_features = [c for c in feature_cols if c in df.columns and c != target_col]
    if not clean_features:
        raise ValueError("Please select at least one feature column distinct from the target.")

    sub = df[clean_features + [target_col]].dropna(subset=[target_col]).copy()
    if len(sub) < 40:
        raise ValueError(f"Too few labeled rows ({len(sub)}) for reliable predictive modeling (minimum 40).")

    task = infer_task_type(sub[target_col])
    if task == "invalid":
        raise ValueError(
            f"Target column '{target_col}' has too many unique categories or is unsuitable for ML."
        )

    X = sub[clean_features]
    y = sub[target_col]

    warnings_list: List[str] = [
        "Predictive models identify statistical associations within the sample and do not imply causality.",
        "All imputation, scaling, and encoding are fit strictly inside the training split to prevent data leakage.",
    ]

    if task == "classification":
        y = y.astype(str)
        # Drop extremely rare classes (< 2 samples) so stratified split is valid
        vc = y.value_counts()
        valid_classes = vc[vc >= 2].index
        if len(valid_classes) < 2:
            raise ValueError("Classification requires at least 2 classes with ≥ 2 observations each.")
        if len(valid_classes) < len(vc):
            sub = sub[y.isin(valid_classes)]
            X = sub[clean_features]
            y = sub[target_col].astype(str)
            warnings_list.append("Dropped rare target class(es) with fewer than 2 samples before splitting.")

    num_feats = [c for c in clean_features if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    cat_feats = [c for c in clean_features if c not in num_feats]

    transformers = []
    if num_feats:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_feats,
            )
        )
    if cat_feats:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_feats,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if task == "classification":
        if model_choice == "Logistic Regression":
            estimator = LogisticRegression(max_iter=1000, random_state=random_state)
        else:
            model_choice = "Random Forest"
            estimator = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=random_state, n_jobs=-1)
    else:
        if model_choice == "Linear Regression":
            estimator = LinearRegression()
        elif model_choice == "Ridge Regression":
            estimator = Ridge(alpha=1.0)
        else:
            model_choice = "Random Forest"
            estimator = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=random_state, n_jobs=-1)

    pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])

    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    metrics: Dict[str, Any] = {}
    cm_list: Optional[List[List[int]]] = None
    labels_list: Optional[List[str]] = None
    cv_summary: Optional[Dict[str, float]] = None

    if task == "classification":
        avg = "binary" if y.nunique() == 2 else "weighted"
        pos_label = sorted(y.unique())[1] if y.nunique() == 2 else None
        metrics["Accuracy"] = round(float(accuracy_score(y_test, preds)), 4)
        if avg == "binary":
            metrics["Precision"] = round(float(precision_score(y_test, preds, pos_label=pos_label, zero_division=0)), 4)
            metrics["Recall"] = round(float(recall_score(y_test, preds, pos_label=pos_label, zero_division=0)), 4)
            metrics["F1 Score"] = round(float(f1_score(y_test, preds, pos_label=pos_label, zero_division=0)), 4)
        else:
            metrics["Precision (weighted)"] = round(float(precision_score(y_test, preds, average="weighted", zero_division=0)), 4)
            metrics["Recall (weighted)"] = round(float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4)
            metrics["F1 Score (weighted)"] = round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4)

        if hasattr(pipe.named_steps["model"], "predict_proba"):
            proba = pipe.predict_proba(X_test)
            try:
                if y.nunique() == 2:
                    metrics["ROC-AUC"] = round(float(roc_auc_score((y_test == pos_label).astype(int), proba[:, 1])), 4)
                else:
                    metrics["ROC-AUC (OVR)"] = round(float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")), 4)
            except ValueError:
                pass

        labels_list = sorted(y.unique().tolist())
        cm_list = confusion_matrix(y_test, preds, labels=labels_list).tolist()

        if run_cv and len(X_train) >= 50:
            scores = cross_val_score(pipe, X_train, y_train, cv=3, scoring="accuracy")
            cv_summary = {"metric": "Accuracy", "mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}
    else:
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        metrics["R² Score"] = round(float(r2_score(y_test, preds)), 4)
        metrics["RMSE"] = round(rmse, 4)
        metrics["MAE"] = round(float(mean_absolute_error(y_test, preds)), 4)
        if run_cv and len(X_train) >= 50:
            scores = cross_val_score(pipe, X_train, y_train, cv=3, scoring="r2")
            cv_summary = {"metric": "R²", "mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}

    # Feature importance where supported
    fi_df: Optional[pd.DataFrame] = None
    try:
        feat_names = pipe.named_steps["preprocess"].get_feature_names_out()
        model_step = pipe.named_steps["model"]
        if hasattr(model_step, "feature_importances_"):
            importances = model_step.feature_importances_
        elif hasattr(model_step, "coef_"):
            coef = np.asarray(model_step.coef_)
            importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            importances = None

        if importances is not None and len(importances) == len(feat_names):
            cleaned_names = [n.replace("num__", "").replace("cat__", "") for n in feat_names]
            fi_df = (
                pd.DataFrame({"Feature": cleaned_names, "Importance": np.round(importances, 5)})
                .sort_values("Importance", ascending=False)
                .head(20)
                .reset_index(drop=True)
            )
    except Exception:
        fi_df = None

    return ModelEvaluationResult(
        task=task,
        model_name=model_choice,
        target_column=target_col,
        feature_columns=clean_features,
        train_size=len(X_train),
        test_size=len(X_test),
        metrics=metrics,
        cv_summary=cv_summary,
        confusion_matrix=cm_list,
        class_labels=labels_list,
        feature_importance=fi_df,
        warnings_and_limitations=warnings_list,
    )
