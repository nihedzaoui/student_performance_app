import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FEATURES = [
    "hours_studied",
    "attendance_pct",
    "previous_score",
    "sleep_hours",
    "extracurricular",
    "parental_support",
    "internet_access",
    "study_group",
]

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")


def main():
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "student_data.csv",
    )
    df = pd.read_csv(data_path)

    X = df[FEATURES]
    y_reg = df["final_score"]
    y_clf = df["passed"]

    X_train, X_test, yreg_train, yreg_test, yclf_train, yclf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42
    )

    # --- Regression model ---
    reg_model = RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42
    )
    reg_model.fit(X_train, yreg_train)
    reg_pred = reg_model.predict(X_test)
    mae = mean_absolute_error(yreg_test, reg_pred)
    r2 = r2_score(yreg_test, reg_pred)

    # Simple linear model too, for comparison / interpretability
    lin_model = LinearRegression()
    lin_model.fit(X_train, yreg_train)
    lin_pred = lin_model.predict(X_test)
    lin_mae = mean_absolute_error(yreg_test, lin_pred)
    lin_r2 = r2_score(yreg_test, lin_pred)

    # --- Classification model ---
    clf_model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42
    )
    clf_model.fit(X_train, yclf_train)
    clf_pred = clf_model.predict(X_test)
    acc = accuracy_score(yclf_test, clf_pred)
    f1 = f1_score(yclf_test, clf_pred)

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    joblib.dump(reg_model, os.path.join(ARTIFACT_DIR, "reg_model.joblib"))
    joblib.dump(clf_model, os.path.join(ARTIFACT_DIR, "clf_model.joblib"))
    joblib.dump(FEATURES, os.path.join(ARTIFACT_DIR, "features.joblib"))

    metrics = {
        "regression": {"model": "RandomForest", "mae": mae, "r2": r2},
        "regression_linear": {"model": "LinearRegression", "mae": lin_mae, "r2": lin_r2},
        "classification": {"model": "RandomForest", "accuracy": acc, "f1": f1},
    }
    joblib.dump(metrics, os.path.join(ARTIFACT_DIR, "metrics.joblib"))

    print("Training complete.")
    print(f"Regression (RF)      MAE={mae:.2f}  R2={r2:.3f}")
    print(f"Regression (Linear)  MAE={lin_mae:.2f}  R2={lin_r2:.3f}")
    print(f"Classification (RF)  Accuracy={acc:.3f}  F1={f1:.3f}")
    print(f"Artifacts saved to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
