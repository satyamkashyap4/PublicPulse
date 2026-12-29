# PublicPulse — Public Opinion & Survey Intelligence Platform

PublicPulse is a modular, end-to-end Python & Streamlit survey analytics platform designed for large-scale public opinion research, voter sentiment analysis, citizen feedback, and consumer behavior studies.

Every KPI, statistical test, chart, model metric, and PDF section is computed directly from the active dataset—never fabricated or hardcoded.

## Key Features

- **Data Upload & Management (`pages/upload.py`)**: CSV & Excel uploads with chunked CSV loading for large files, encoding auto-detection, Pydantic validation, PII column detection, profiling, upload history, and dataset switching.
- **Automated Data Cleaning (`pages/cleaning.py`)**: Immutable working copy (original upload is never mutated), missing-value strategies, duplicate removal, whitespace/case normalization, IQR & Z-score outlier detection/capping/removal, age-bounds validation, before-vs-after quality deltas, and CSV export.
- **Exploratory Data Analysis (`pages/eda.py`)**: Descriptive stats, histograms, boxplots, categorical distributions, Pearson/Spearman correlation heatmaps, missingness visualization, and cross-tabulations.
- **Advanced Statistical Analysis (`pages/statistics.py`)**: Pearson & Spearman correlations, Chi-square test of independence (with Cramér's V), Welch's independent t-test (with Cohen's d & CI), One-Way ANOVA (with η²), mean confidence intervals, and Statsmodels OLS linear regression—each with hypotheses, test statistic, p-value, plain-English interpretation, and assumptions.
- **Survey-Specific Analytics (`pages/survey_analysis.py`)**: Flexible column mapping, demographic segmentation, age-group comparisons, Likert-scale ordering, delimited multi-select analysis, and response trends over time.
- **Sentiment Analysis (`pages/sentiment.py`)**: Batch sentiment classification using Hugging Face Transformers when installed (`transformers` + `torch`), with an honest, clearly labeled lexicon heuristic fallback when model weights are unavailable. Includes keyword extraction, theme-level sentiment, and demographic sentiment breakdowns.
- **Predictive Analytics (`pages/predictive_analytics.py`)**: Leakage-safe Scikit-learn pipelines (imputation, scaling, and one-hot encoding inside train split), classification & regression, 3-fold CV, confusion matrices, ROC-AUC, and feature importance.
- **AI-Assisted Insights (`pages/ai_insights.py`)**: Optional OpenAI-compatible LLM interpretation using aggregate statistical digests only (zero raw rows or PII sent externally), with a built-in deterministic statistical summary fallback when no API key is configured.
- **Automated PDF Reports (`pages/reports.py`)**: Executive-ready ReportLab PDF generation with quality profiles, cleaning summaries, descriptive tables, embedded Matplotlib charts, statistical logs, sentiment summaries, and limitations.
- **Database Persistence (`database/`)**: SQLAlchemy ORM models (`User`, `UserPreference`, `Dataset`, `DatasetMetadata`, `CleaningOperation`, `AnalysisHistory`, `GeneratedReport`) supporting PostgreSQL with automatic local SQLite fallback.
- **Synthetic Sample Dataset (`data/sample_survey.csv`)**: 10,500+ synthetic respondent rows (clearly labeled `SYNTHETIC_SAMPLE`) with realistic demographic correlations and controlled quality issues.

## Project Structure

```text
PublicPulse/
├── app.py                     # Main Streamlit entry point & navigation
├── config.py                  # Pydantic Settings (.env)
├── requirements.txt
├── .env.example
├── .streamlit/config.toml
├── core/                      # data_loader, data_validator, data_cleaner, data_profiler, preprocessing
├── analytics/                 # descriptive, statistical_tests, survey_analysis, sentiment_analysis, predictive_models, insights
├── database/                  # models, connection (Postgres + SQLite fallback), repository
├── visualization/             # Plotly charts & dashboard KPI helpers
├── reporting/                 # ReportLab PDF generator
├── pages/                     # 11 modular Streamlit views
├── utils/                     # helpers, validators, sample_data_generator
├── tests/                     # Pytest unit & integration tests
└── data/
    └── sample_survey.csv      # 10,545-row synthetic public opinion survey
```

## Setup & Installation (Windows PowerShell)

```powershell
cd "c:\Users\Bhuvan\Desktop\New folder\Orbital\PublicPulse"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

> **Note:** `transformers` and `torch` are optional heavy dependencies used for pretrained Hugging Face sentiment inference. PublicPulse runs out of the box with its lexicon heuristic fallback if they are not installed.

## Database Setup

- **Local Development (Default):** Uses SQLite automatically (`data/publicpulse.db`).
- **PostgreSQL (Production):** Set `DATABASE_URL` in `.env`:
  ```env
  DATABASE_URL=postgresql+psycopg2://postgres:your_password@localhost:5432/publicpulse
  ```
  If PostgreSQL is unreachable, PublicPulse safely falls back to local SQLite and reports the fallback in the **Settings** view.

## Generate Sample Dataset

A pre-generated synthetic dataset lives at `data/sample_survey.csv`. To regenerate it:

```powershell
python utils\sample_data_generator.py
```

## Run the Application

```powershell
streamlit run app.py
```

## Run Automated Tests

```powershell
pytest -v
```

## Limitations & Responsible Use

- The bundled `data/sample_survey.csv` dataset is **100% synthetic** and must never be cited as real public opinion.
- Automated sentiment labels are model predictions, not verified human opinions.
- Statistical correlations and predictive models describe associations, not causal effects.
- External LLM requests (when enabled) transmit only aggregated statistics—never raw respondent rows or PII.

## Future Enhancements

- Alembic migration scripts for multi-tenant PostgreSQL deployments.
- Post-hoc Tukey HSD pairwise testing after significant ANOVA.
- Interactive multi-wave survey comparison and cohort tracking.
