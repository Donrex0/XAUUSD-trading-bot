from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
)
from sklearn.utils.class_weight import compute_sample_weight


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_ml_data(config_path: str = "config/config.yaml"):
    config = load_config(config_path)

    ml_dir = Path(config["paths"]["processed_data"]) / "ml"

    train = pd.read_parquet(ml_dir / "train.parquet")
    valid = pd.read_parquet(ml_dir / "valid.parquet")
    test = pd.read_parquet(ml_dir / "test.parquet")

    with open(ml_dir / "feature_columns.txt", "r", encoding="utf-8") as f:
        feature_cols = [line.strip() for line in f.readlines()]

    print(f"Train rows: {len(train):,}")
    print(f"Valid rows: {len(valid):,}")
    print(f"Test rows : {len(test):,}")
    print(f"Features  : {len(feature_cols)}")

    return train, valid, test, feature_cols


def build_xy(df: pd.DataFrame, feature_cols: list[str]):
    X = df[feature_cols].astype(np.float32)
    y = df["target"].astype(np.int32)

    return X, y


def train_xgboost_model(
    X_train,
    y_train,
    X_valid,
    y_valid,
):
    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,

        # GPU
        tree_method="hist",
        device="cuda",

        # Core learning
        n_estimators=400,
        learning_rate=0.03,
        max_depth=8,
        min_child_weight=5,

        # Generalisation
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=1.0,

        # Regularisation
        reg_alpha=0.5,
        reg_lambda=2.0,

        # Performance
        random_state=42,
        eval_metric="mlogloss",

        # Memory
        max_bin=256,
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        eval_set=[(X_valid, y_valid)],
        verbose=50,
    )

    return model


def evaluate_model(model, X, y, name: str):
    probs = model.predict_proba(X)
    preds = probs.argmax(axis=1)

    accuracy = accuracy_score(y, preds)

    buy_precision = precision_score(
        y,
        preds,
        labels=[2],
        average="macro",
        zero_division=0,
    )

    sell_precision = precision_score(
        y,
        preds,
        labels=[0],
        average="macro",
        zero_division=0,
    )

    print(f"\n{name} RESULTS")
    print("=" * 60)

    print(f"Accuracy      : {accuracy:.4f}")
    print(f"BUY Precision : {buy_precision:.4f}")
    print(f"SELL Precision: {sell_precision:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y,
            preds,
            target_names=["SELL", "HOLD", "BUY"],
            zero_division=0,
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, preds))

    return {
        "accuracy": float(accuracy),
        "buy_precision": float(buy_precision),
        "sell_precision": float(sell_precision),
    }


def feature_importance_report(model, feature_cols, top_n=40):
    importance = model.feature_importances_

    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": importance,
        }
    )

    imp_df = imp_df.sort_values(
        "importance",
        ascending=False,
    )

    print("\nTop Feature Importance:")
    print(imp_df.head(top_n))

    return imp_df


def save_outputs(
    model,
    metrics,
    importance_df,
    config_path: str = "config/config.yaml",
):
    config = load_config(config_path)

    models_dir = Path(config["paths"]["models"])
    models_dir.mkdir(parents=True, exist_ok=True)

    logs_dir = Path(config["paths"]["logs"])
    logs_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "xgboost_model.pkl"
    metrics_path = logs_dir / "xgboost_metrics.json"
    importance_path = logs_dir / "xgboost_feature_importance.csv"

    joblib.dump(model, model_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    importance_df.to_csv(importance_path, index=False)

    print(f"\nSaved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved importance: {importance_path}")


def main():
    train_df, valid_df, test_df, feature_cols = load_ml_data()

    print("\nBuilding matrices...")

    X_train, y_train = build_xy(train_df, feature_cols)
    X_valid, y_valid = build_xy(valid_df, feature_cols)
    X_test, y_test = build_xy(test_df, feature_cols)

    print("\nTraining XGBoost...")
    model = train_xgboost_model(
        X_train,
        y_train,
        X_valid,
        y_valid,
    )

    print("\nEvaluating VALID...")
    valid_metrics = evaluate_model(
        model,
        X_valid,
        y_valid,
        "VALID",
    )

    print("\nEvaluating TEST...")
    test_metrics = evaluate_model(
        model,
        X_test,
        y_test,
        "TEST",
    )

    importance_df = feature_importance_report(
        model,
        feature_cols,
        top_n=40,
    )

    all_metrics = {
        "valid": valid_metrics,
        "test": test_metrics,
    }

    save_outputs(
        model,
        all_metrics,
        importance_df,
    )


if __name__ == "__main__":
    main()