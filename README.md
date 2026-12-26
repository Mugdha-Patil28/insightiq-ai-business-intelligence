# InsightIQ
Transform business data into intelligent decisions.

## Run
```
pip install -r requirements.txt
streamlit run app.py
python -m pytest
```
Demo data is synthetic. Status: core stage (cleaning, KPIs, forecast, anomalies, safe queries).

## Data sources
- **Live (default):** [RSXFS](https://fred.stlouisfed.org/series/RSXFS), U.S. Census Bureau via FRED. Monthly, not real-time; recent values get revised. No API key. Cached 6 hours; Refresh forces a fetch.
- If a fetch fails, the last saved live copy is shown with a warning. With no copy, the app switches to demo data and says so.
- **Demo:** 3,000 synthetic, reproducible transactions (fixed seed).
- **Upload:** CSV/XLSX up to 20 MB. Forecasting needs `order_date` and `sales`.

## API
`uvicorn insightiq.api:app --reload`, then open http://127.0.0.1:8000/docs. Variables in `.env.example` must be exported in your shell. Data notes: `docs/DATA.md`.

## Models
- Sales/profit: baseline vs random forest vs XGBoost, tuned with time-series cross-validation on the earliest 80%, tested on the latest 20% (last 20,000 rows at most).
- Churn: stratified split, tuned on ROC AUC. Needs a 0/1 `churn` column, one row per customer.
- Segments: K-means on recency, frequency and spend; k chosen by silhouette score.
- Saved to `models/`. Load joblib files only if you created them.

## Problem and objectives
Small teams often lack tools to turn sales files into decisions. InsightIQ aims to analyse, forecast, explain and report from one app.

## Stack
Python, Streamlit, Plotly, FastAPI, SQLAlchemy, pandas, scikit-learn, XGBoost, SHAP, ReportLab.

## Architecture
```mermaid
flowchart LR
  S[FRED / Demo / Upload] --> D[Validation and cleaning]
  UI[Streamlit] --> D
  API[FastAPI] --> D
  D --> A[Analytics, ML, SHAP]
  A --> R[Reports and assistant]
  API --> DB[(SQLite / PostgreSQL)]
  UI -. optional .-> L[LLM API]
```

## Run with Docker
`docker compose up --build`, then open port 8501 (app) or 8000/docs (API). Containers do not persist data.

## Publish to GitHub
Create an empty repository `insightiq-ai-business-intelligence`, then:
`git init && git add . && git commit -m "feat: InsightIQ" && git branch -M main && git remote add origin <url> && git push -u origin main`

Commit message ideas for further work: `feat(data): ...`, `feat(ml): ...`, `test: ...`, `docs: add screenshots`.

## Deploy
Streamlit Community Cloud: new app, pick the repository and `app.py`, add the LLM variables as secrets if wanted.
AWS (optional): push the image to ECR and run it on App Runner or ECS, port 8501.

## Troubleshooting
- XGBoost fails on macOS: `brew install libomp`.
- Live data unavailable: check internet, then press Refresh.

## More
Metrics: MAE and R2 (value), ROC AUC and recall (churn), silhouette (segments). See `docs/`, `screenshots/`.
Limitations: no authentication, no forecast intervals, rule-based assistant covers few questions.
Future work: forecast intervals, authentication, API-backed UI.

## Author
Mugdha. Thanks to FRED, the U.S. Census Bureau and the UCI repository.
