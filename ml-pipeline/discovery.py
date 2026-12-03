"""Assignment 2 - compare a low-code (PyCaret) and a manual (scikit-learn) workflow
for predicting telecom customer churn.

Run with:  uv run discovery.py
"""

import shutil
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/telco_churn.csv")
IMAGES = Path("images")
TARGET = "Churn"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    # TotalCharges is blank for brand-new customers (tenure 0), so pandas reads
    # it as text. Convert it to a number; the blanks become NaN and get imputed.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Encode the target as 1 = churned, 0 = stayed, so recall/precision/F1 are
    # reported for the churn class rather than averaged across both classes.
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


# ---------------------------------------------------------------------------
# 1. PyCaret workflow
# ---------------------------------------------------------------------------
def pycaret_workflow(df: pd.DataFrame):
    from pycaret.classification import compare_models, plot_model, pull, setup

    start = time.perf_counter()

    setup(df, target=TARGET, session_id=42, verbose=False)
    top3 = compare_models(n_select=3, verbose=False)
    comparison = pull()
    best = top3[0]

    plot_model(best, plot="confusion_matrix", save=True)
    shutil.move("Confusion Matrix.png", IMAGES / "pycaret_confusion_matrix.png")

    elapsed = time.perf_counter() - start

    comparison.to_csv(IMAGES / "pycaret_comparison.csv")
    print("\n=== PyCaret: compare_models() ===")
    print(comparison.drop(columns=["TT (Sec)"]).round(4).to_string())
    print(f"\nTop 3: {[type(m).__name__ for m in top3]}")
    print(f"Best model: {type(best).__name__}")
    print(f"PyCaret section took {elapsed:.1f} seconds")
    return best, comparison, elapsed


# ---------------------------------------------------------------------------
# 2. scikit-learn workflow: rebuild PyCaret's best model by hand
# ---------------------------------------------------------------------------
def sklearn_workflow(df: pd.DataFrame):
    start = time.perf_counter()

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()

    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])

    # PyCaret's best model was Logistic Regression (max_iter=1000 matches PyCaret)
    model = Pipeline([
        ("preprocess", preprocess),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    print("\n=== scikit-learn: classification report (30% held-out test set) ===")
    print(classification_report(y_test, model.predict(X_test), target_names=["Stayed (0)", "Churned (1)"], digits=3))
    print(f"scikit-learn section took {elapsed:.2f} seconds")

    joblib.dump(model, "model.joblib")
    print("Saved fitted pipeline to model.joblib")
    return model, elapsed


if __name__ == "__main__":
    IMAGES.mkdir(exist_ok=True)
    data = load_data()
    print(f"Loaded {len(data):,} rows and {data.shape[1] - 1} features")
    pycaret_workflow(data)
    sklearn_workflow(data)
