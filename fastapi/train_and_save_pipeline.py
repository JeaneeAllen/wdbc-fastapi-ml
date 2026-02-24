import os
import joblib
import requests
import certifi
import pandas as pd
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

MODEL_DIR = "/var/data"
MODEL_PATH = os.path.join(MODEL_DIR, "wdbc_uci_pipeline.joblib")

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"

COLUMNS = [
    "id", "diagnosis",
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
    "compactness_mean", "concavity_mean", "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
    "compactness_se", "concavity_se", "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst", "smoothness_worst",
    "compactness_worst", "concavity_worst", "concave_points_worst", "symmetry_worst", "fractal_dimension_worst"
]

def load_data() -> pd.DataFrame:
    """Download the UCI WDBC dataset and return a DataFrame."""
    r = requests.get(UCI_URL, verify=certifi.where(), timeout=30)
    r.raise_for_status()
    return pd.read_csv(StringIO(r.text), header=None, names=COLUMNS)

def main() -> None:
    # 1) Ingest
    df = load_data()
    print("Loaded:", df.shape)

    # 2) Preprocess
    X = df.drop(columns=["id", "diagnosis"])
    y = df["diagnosis"].map({"M": 1, "B": 0})  # 1=malignant, 0=benign

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) Pipeline + Train
    pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ])
    pipeline.fit(X_train, y_train)

    # 4) Evaluate
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print("\nAccuracy:", acc)
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification Report:\n", classification_report(y_test, preds))

    # 5) Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()

# To run this script, in terminal use: `python train_and_save_pipeline.py`
# ls -lh /var/data