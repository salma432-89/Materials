# Na-Ion Phosphate Cathode Volume Change Predictor

FastAPI backend (`app.py`, `ml.py`) + static HTML/JS frontend (`static/index.html`, Plotly).

## Run locally
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app:app --reload        # open http://127.0.0.1:8000

Workflow: Upload (or enter records) -> Training -> Prediction -> Results -> Export.
Data persists in `data/dataset.csv`; the trained model + preprocessing pipeline in `models/model.joblib`.

## Data rules
- Exact 27-column schema; `/api/template` gives a blank CSV.
- `/api/sample` is SYNTHETIC (Validity_Tier = `SYNTHETIC_EXAMPLE_NOT_EXPERIMENTAL`), excluded from training unless you tick the smoke-test box.
- Nothing is dropped silently: rejected rows (invalid numbers, duplicates) are listed and downloadable; Delta_Sodium corrections are reported.
- Training uses grouped K-fold by `Series_ID` (max 5 folds, fewer than 3 series = refused). Metrics are computed, never hard-coded.

## Deploy (Render)
1. Push this folder to GitHub. 2. Render -> New Web Service -> select repo.
3. Build: `pip install -r requirements.txt`. Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`.
4. Attach a persistent disk mounted at `/opt/render/project/src/data` (and `models`) or the dataset resets on redeploy.
Railway works the same way. Model training must run on this backend (scikit-learn); a pure static HTML host cannot train or predict.

## Not included in this version
PDF report (use browser Print to PDF), multi-user accounts, automated tests, validation on your real 27-column sheet (not supplied to the builder).
