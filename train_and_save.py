"""
Train and save the best RandomForest model as a pipeline (StandardScaler + RandomForest).

Usage:
  python train_and_save.py --data-path <path to cleaned csv> --out models/rf_pipeline.joblib

This script will perform a GridSearchCV on RandomForest and save the best pipeline.
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_absolute_error


BASE_DIR = Path(__file__).resolve().parent


def train_and_save(data_path, out_path, n_jobs=-1, random_state=42):
    df = pd.read_csv(data_path)

    if 'Cell_Age' not in df.columns:
        raise ValueError("Expected a 'Cell_Age' target column in the dataset")

    X = df.drop(columns=['Cell_Age'])
    y = df['Cell_Age']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestRegressor(random_state=random_state, n_jobs=n_jobs)),
    ])

    param_grid = {
        'rf__n_estimators': [100, 200],
        'rf__max_depth': [None, 10, 20],
        'rf__max_features': ['sqrt', 'log2'],
        'rf__min_samples_split': [2, 5],
    }

    grid = GridSearchCV(pipe, param_grid=param_grid, cv=3, scoring='neg_mean_absolute_error', n_jobs=n_jobs)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_

    preds = best.predict(X_test)
    mae = mean_absolute_error(y_test, preds)

    # Resolve out_path relative to the script's folder so the model is saved into the project
    out_path = Path(out_path)
    if not out_path.is_absolute():
        out_path = BASE_DIR / out_path

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        saved_paths = joblib.dump(best, out_path)
        # joblib.dump returns the path(s) saved — report them and ensure file exists
        print(f"Saved best pipeline to: {saved_paths}")
        if not out_path.exists():
            raise IOError(f"Write completed but {out_path} not found on disk")
    except Exception as e:
        print(f"Failed to save model to {out_path}: {e}")
        raise
    print("Best params:", grid.best_params_)
    print(f"Test MAE: {mae:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, required=True, help='Path to cleaned CSV with Cell_Age column')
    parser.add_argument('--out', type=str, default='models/rf_pipeline.joblib', help='Output path for saved pipeline')
    args = parser.parse_args()

    train_and_save(args.data_path, args.out)


if __name__ == '__main__':
    main()
