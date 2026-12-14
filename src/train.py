"""Train a Random Forest fraud model, track it with MLflow and save it for the API.

Usage:
    python -m src.train                      # synthetic data
    python -m src.train --data data/card_transdata.csv
    python -m src.train --n-estimators 200 --max-depth 12
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data import FEATURES, TARGET, load_dataset

MODEL_DIR = Path("models")
REGISTERED_NAME = "fraud-detection-rf"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None)
    p.add_argument("--n-estimators", type=int, default=150)
    p.add_argument("--max-depth", type=int, default=12)
    p.add_argument("--min-samples-leaf", type=int, default=2)
    p.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    p.add_argument("--experiment", default="fraud-detection")
    return p.parse_args()


def main():
    args = parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    df = load_dataset(args.data)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    }

    with mlflow.start_run() as run:
        model = RandomForestClassifier(**params).fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        mlflow.log_params(params)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_metrics(metrics)

        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        mlflow.log_dict(
            {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "confusion_matrix.json",
        )
        importances = dict(zip(FEATURES, model.feature_importances_.round(4).tolist()))
        mlflow.log_dict(importances, "feature_importance.json")

        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_test, pred),
            registered_model_name=REGISTERED_NAME,
            # We trained this model ourselves, so its tree structure is trusted
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # Local copy that gets baked into the Docker image
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_DIR / "model.joblib")
        meta = {
            "model_name": REGISTERED_NAME,
            "mlflow_run_id": run.info.run_id,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "features": FEATURES,
            "metrics": {k: round(v, 4) for k, v in metrics.items()},
        }
        (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))

    print(json.dumps(meta["metrics"], indent=2))
    print(f"Model saved to {MODEL_DIR/'model.joblib'} (run {run.info.run_id})")


if __name__ == "__main__":
    main()
