# SingleCellAgeProject — Model training and web deployment

This project contains two main parts attached originally:
- `Data_Cleaning_and_Visualization.ipynb` — notebook for cleaning and visualizing the dataset and exporting `synthetic_single_cell_clean_data.csv`.
- `single_cell_age_predictor.py` — scripts to run experiments (Ridge and RandomForest) and do MLflow logging.

I added the following deployable pieces:

- `train_and_save.py` — CLI to train GridSearchCV RandomForest pipeline (StandardScaler + RandomForest) and save the best pipeline to `models/rf_pipeline.joblib`.
- `app.py` — FastAPI server that loads `models/rf_pipeline.joblib` and exposes:
  - GET `/` — Minimal HTML UI for single-sample or CSV batch predictions
  - POST `/predict` — JSON API for a single sample (feature:value mapping)
  - POST `/predict_csv` — CSV upload for batch predictions
- `templates/index.html` — UI template used by the FastAPI app
- `sample_input.csv` — tiny example CSV to test the API/UI
- `requirements.txt` — Python dependencies
- `Dockerfile` — containerize the app

Design notes and decisions
-------------------------

Selected model: RandomForestRegressor (served as part of a pipeline with StandardScaler). Reason: Random forests handle non-linear relationships and feature interactions without much feature engineering and are robust to noise and outliers — a good practical choice for tabular gene-expression → age regression. The training script does GridSearchCV to tune widely used hyperparameters.

Quick start — local (recommended first):

1. Create and activate a virtual environment (Windows PowerShell example):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Train and save the model (point to your cleaned CSV):

```powershell
python train_and_save.py --data-path "C:\path\to\synthetic_single_cell_clean_data.csv" --out models/rf_pipeline.joblib
```

3. Run the web app locally:

```powershell
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 — use the JSON form or upload a CSV (the sample file `sample_input.csv` can be used).

Quick start — Docker

```powershell
docker build -t singlecell-age-app .
docker run -p 8000:8000 --rm -v "${PWD}/models:/app/models" singlecell-age-app
```

Notes
-----
- The app expects `models/rf_pipeline.joblib` to exist. If the model file is not present the server will start but prediction endpoints will return an error until you train and save the model.
- `single_cell_age_predictor.py` is left unmodified; it is a complementary experimental script that logs to MLflow — you can still run it locally for deeper experimentation.

If you want, I can:
- add a small CI job to build the image and run a smoke test
- add a one-click deploy manifest for Render/Heroku/GCP Cloud Run
- enhance the UI (plots, confidence intervals, sample normalization help)
