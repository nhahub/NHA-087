Deployment notes — RandomForest-only model enforcement
----------------------------------------------------

This project deployment intentionally only accepts RandomForest-based models.

What the server accepts
- A joblib-saved scikit-learn Pipeline whose final estimator is a sklearn.ensemble.RandomForestRegressor
- OR a joblib-saved RandomForestRegressor estimator

Behavior if other models are loaded
- If the loaded artifact is not one of the two acceptable cases above, the server will start but prediction endpoints (`/predict` and `/predict_csv`) will return an informative error. The `/model_info` endpoint will provide the details about what was loaded and why it was rejected for safety.

Why enforce this?
- Your project’s experiments show RandomForest is the best-performing and most robust option for age regression on single-cell data. Enforcing a single model class reduces surprises in production and ensures we always report consistent feature importance behavior.

How to create a compliant model
- Use the provided `train_and_save.py` which will produce a compliant pipeline at `models/rf_pipeline.joblib`.
