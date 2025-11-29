# ============================================
# Single-Cell Age Predictor:
# Training, Evaluation, Hyperparameters, MLflow, UMAP
# ============================================

# 1) IMPORTS AND CONFIG
from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import umap
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Paths and experiment name
DATA_PATH = Path(r"C:\Users\mdbad\Downloads\SingleCellAgeProject\synthetic_single_cell_clean_data.csv")
MLFLOW_EXPERIMENT_NAME = "SingleCell_Age_Prediction"

# 2) HELPER: METRICS FUNCTION
def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"mae": mae, "rmse": rmse, "r2": r2}


# 3) LOAD CLEANED DATA (CONNECTION WITH NOTEBOOK)
# - In "Graduation depi.ipynb" you save df_clean as synthetic_single_cell_clean.csv
# - Here we read that cleaned file and split into features/target
df = pd.read_csv(DATA_PATH)

target_col = "Cell_Age"  # change if your target column name is different
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 4) SET UP MLFLOW EXPERIMENT
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
mlflow.sklearn.autolog(log_input_examples=False, log_model_signatures=True)


# 5) RIDGE REGRESSION (BASELINE MODEL)
def run_ridge_experiment():
    print("=== Running Ridge Regression baseline ===")

    with mlflow.start_run(run_name="Ridge_Regression"):

        # Pipeline: StandardScaler + Ridge
        ridge_pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ridge", Ridge(random_state=42)),
            ]
        )

        # Hyperparameter grid for Ridge
        param_grid = {
            "ridge__alpha": [0.01, 0.1, 1.0, 10.0],
        }

        grid = GridSearchCV(
            ridge_pipeline,
            param_grid=param_grid,
            cv=3,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        # Evaluate on test set
        y_pred = best_model.predict(X_test)
        m = regression_metrics(y_test, y_pred)

        # Log metrics and best params
        mlflow.log_metric("test_mae", m["mae"])
        mlflow.log_metric("test_rmse", m["rmse"])
        mlflow.log_metric("test_r2", m["r2"])

        for k, v in grid.best_params_.items():
            mlflow.log_param(k, v)

        print("Ridge best params:", grid.best_params_)
        print("Ridge test metrics:", m)


# 6) RANDOM FOREST REGRESSION (MAIN MODEL + HYPERPARAMETERS)
def run_random_forest_experiment():
    print("=== Running Random Forest model ===")

    with mlflow.start_run(run_name="RandomForest_Regressor"):

        rf = RandomForestRegressor(
            random_state=42,
            n_jobs=-1
        )

        # Hyperparameter grid for Random Forest
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "max_features": ["sqrt", "log2"],
            "min_samples_split": [2, 5],
        }

        grid = GridSearchCV(
            rf,
            param_grid=param_grid,
            cv=3,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)

        best_rf = grid.best_estimator_

        # Evaluate on test set
        y_pred = best_rf.predict(X_test)
        m = regression_metrics(y_test, y_pred)

        # Log metrics and best params
        mlflow.log_metric("test_mae", m["mae"])
        mlflow.log_metric("test_rmse", m["rmse"])
        mlflow.log_metric("test_r2", m["r2"])

        for k, v in grid.best_params_.items():
            mlflow.log_param(k, v)

        print("Random Forest best params:", grid.best_params_)
        print("Random Forest test metrics:", m)

        # 6.1) FEATURE IMPORTANCE VISUALIZATION
        importances = best_rf.feature_importances_
        indices = np.argsort(importances)[::-1]
        top_k = 20  # number of top features to show

        top_features = X.columns[indices][:top_k]
        top_importances = importances[indices][:top_k]

        plt.figure(figsize=(10, 6))
        sns.barplot(
            x=top_importances,
            y=top_features,
            orient="h",
            palette="viridis"
        )
        plt.title("Random Forest Feature Importance (Top 20)")
        plt.xlabel("Importance")
        plt.tight_layout()

        fi_path = "artifacts_feature_importance_rf.png"
        plt.savefig(fi_path, dpi=150)
        plt.close()

        mlflow.log_artifact(fi_path)

        # 6.2) UMAP VISUALIZATION
        reducer = umap.UMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=2,
            random_state=42,
        )
        embedding = reducer.fit_transform(X)

        umap_df = pd.DataFrame(
            embedding, columns=["UMAP1", "UMAP2"]
        )
        umap_df["Cell_Age"] = y.values

        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(
            umap_df["UMAP1"],
            umap_df["UMAP2"],
            c=umap_df["Cell_Age"],
            cmap="viridis",
            s=10,
            alpha=0.7,
        )
        plt.colorbar(scatter, label="Cell Age")
        plt.title("UMAP of Single-Cell Profiles colored by Age")
        plt.tight_layout()

        umap_path = "artifacts_umap_cell_age.png"
        plt.savefig(umap_path, dpi=150)
        plt.close()

        mlflow.log_artifact(umap_path)


# 7) MAIN ENTRY POINT (RUN ALL STEPS)
if __name__ == "__main__":
    print("Starting experiments...")
    run_ridge_experiment()
    run_random_forest_experiment()
    print("All experiments finished. Open MLflow UI to inspect results.")
