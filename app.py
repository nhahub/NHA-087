"""
FastAPI app to serve the trained model and provide a minimal web UI

Endpoints:
  GET  /          -> Simple HTML UI for predicting a single sample or uploading a CSV
  POST /predict   -> JSON API to predict a single sample (dictionary of feature->value)
  POST /predict_csv -> Upload CSV with rows to predict, returns predictions

The app expects a saved pipeline at models/rf_pipeline.joblib by default.
"""

from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
from pathlib import Path
import pandas as pd
import io

app = FastAPI(title="Single-Cell Age Predictor API")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "rf_pipeline.joblib"

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

from fastapi.responses import FileResponse
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


def load_model(path: Path = MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {path}. Train a model first using train_and_save.py")
    return joblib.load(path)


@app.on_event("startup")
def startup_event():
    try:
        app.state.model = load_model()
    except Exception as e:
        # Keep server alive but mark model missing
        app.state.model = None
        app.state.model_error = str(e)
    else:
        # Enforce the model is a pipeline whose final estimator is RandomForestRegressor
        try:
            if isinstance(app.state.model, Pipeline):
                final = app.state.model.steps[-1][1]
                if not isinstance(final, RandomForestRegressor):
                    app.state.model_error = (
                        f"Loaded model is a Pipeline but the final estimator is {type(final).__name__}. "
                        "Deployment accepts only RandomForestRegressor pipelines."
                    )
                    app.state.model = None
            else:
                # if a standalone estimator, allow only RandomForestRegressor
                if not isinstance(app.state.model, RandomForestRegressor):
                    app.state.model_error = (
                        f"Loaded model is {type(app.state.model).__name__}. "
                        "Deployment accepts only RandomForestRegressor or a Pipeline with RandomForestRegressor as final estimator."
                    )
                    app.state.model = None
        except Exception as inner:
            app.state.model = None
            app.state.model_error = f"Model verification failed: {inner}"


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve minimal UI"""
    model_status = 'ok' if app.state.model is not None else f"missing: {getattr(app.state, 'model_error', 'unknown')}"
    return templates.TemplateResponse("index.html", {"request": request, "model_status": model_status})


@app.get('/sample_input.csv')
async def sample_csv():
    path = BASE_DIR / 'sample_input.csv'
    if not path.exists():
        raise HTTPException(status_code=404, detail='sample_input.csv not found')
    return FileResponse(path, media_type='text/csv', filename='sample_input.csv')


@app.post("/predict")
async def predict(payload: dict):
    """Accept JSON payload with feature -> value mapping for one sample."""
    if app.state.model is None:
        raise HTTPException(status_code=500, detail=f"Model not available: {getattr(app.state, 'model_error', 'unknown')}")

    # payload should be a mapping of feature names to numbers
    try:
        df = pd.DataFrame([payload])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid payload: {e}")

    preds = app.state.model.predict(df)
    return JSONResponse({"predictions": preds.tolist()})


@app.get('/model_info')
async def model_info():
    """Return info about the current deployed model. This endpoint enforces a RandomForest-based deployment."""
    if app.state.model is None:
        return JSONResponse({"available": False, "error": getattr(app.state, 'model_error', 'No model loaded')})

    # Determine shape and hyperparams
    info = {"available": True}
    try:
        if isinstance(app.state.model, Pipeline):
            final = app.state.model.steps[-1][1]
            info["model_type"] = type(final).__name__
            info["params"] = final.get_params()
        else:
            info["model_type"] = type(app.state.model).__name__
            info["params"] = app.state.model.get_params()
    except Exception as e:
        info["error"] = f"Failed to read model params: {e}"

    return JSONResponse(info)


@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...)):
    if app.state.model is None:
        raise HTTPException(status_code=500, detail=f"Model not available: {getattr(app.state, 'model_error', 'unknown')}")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    # If CSV contains target column remove it
    if 'Cell_Age' in df.columns:
        df_input = df.drop(columns=['Cell_Age'])
    else:
        df_input = df

    preds = app.state.model.predict(df_input)
    # return mapping of index -> pred
    return JSONResponse({"predictions": preds.tolist()})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
