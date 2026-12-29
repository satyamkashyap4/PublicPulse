"""Integration tests for database persistence, AI digest privacy, and predictive modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.insights import build_safe_analytical_digest, generate_deterministic_insights
from analytics.predictive_models import train_and_evaluate_model
from database.connection import init_database
from database.repository import (
    authenticate_user,
    create_user,
    delete_dataset,
    list_datasets,
    log_analysis,
    log_cleaning_operation,
    record_generated_report,
    register_dataset,
)


def test_database_crud_sqlite_temp(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'test_pp.db').as_posix()}"
    backend, reason = init_database(custom_url=db_url)
    assert backend == "sqlite"
    assert reason is None

    user = create_user("analyst1", "s3cr3t!", email="analyst1@example.com")
    assert user.id is not None
    assert authenticate_user("analyst1", "s3cr3t!") is not None
    assert authenticate_user("analyst1", "wrong") is None

    ds = register_dataset(
        name="Unit Test DS",
        original_filename="test.csv",
        stored_path="/tmp/test.csv",
        file_extension=".csv",
        file_size_bytes=1234,
        content_hash="abc123",
        row_count=100,
        column_count=5,
        completeness_pct=98.5,
        owner_id=user.id,
    )
    assert ds.id is not None
    assert any(d.id == ds.id for d in list_datasets())

    op = log_cleaning_operation(ds.id, {"drop_dups": True}, {"ops": 1}, 102, 100, 95.0, 98.5)
    assert op.id is not None

    an = log_analysis(ds.id, "Pearson", {"x": "a", "y": "b"}, {"r": 0.72})
    assert an.id is not None

    rp = record_generated_report(ds.id, "Quarterly Report", "/tmp/r.pdf", 4096, ["Executive Summary"])
    assert rp.id is not None

    assert delete_dataset(ds.id) is True


def test_predictive_model_classification_and_regression():
    rng = np.random.default_rng(123)
    n = 160
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    cat = rng.choice(["North", "South"], size=n)
    y_reg = 3 * x1 - 2 * x2 + np.where(cat == "South", 1.5, 0.0) + rng.normal(0, 0.3, n)
    y_clf = (y_reg > np.median(y_reg)).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "region": cat, "y_reg": y_reg, "y_clf": y_clf})

    clf_res = train_and_evaluate_model(df, "y_clf", ["x1", "x2", "region"], model_choice="Logistic Regression", run_cv=True)
    assert clf_res.task == "classification"
    assert clf_res.metrics["Accuracy"] > 0.85
    assert clf_res.confusion_matrix is not None

    reg_res = train_and_evaluate_model(df, "y_reg", ["x1", "x2", "region"], model_choice="Ridge Regression", run_cv=True)
    assert reg_res.task == "regression"
    assert reg_res.metrics["R² Score"] > 0.85


def test_ai_digest_excludes_raw_pii():
    df = pd.DataFrame(
        {
            "email": ["alice@private.test", "bob@private.test"],
            "region": ["North", "South"],
            "satisfaction_score": [4.0, 2.5],
        }
    )
    digest = build_safe_analytical_digest(df)
    digest_str = str(digest)
    assert "alice@private.test" not in digest_str
    assert "bob@private.test" not in digest_str

    narrative = generate_deterministic_insights(digest)
    assert "Executive Statistical Summary" in narrative
