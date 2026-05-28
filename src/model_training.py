import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FEATURE_PATH = DATA_DIR / "student_placement_features.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_PATH = DATA_DIR / "student_risk_segments.csv"
REPORT_PATH = DATA_DIR / "model_summary.json"


def load_feature_data(path=FEATURE_PATH):
    return pd.read_csv(path)


def build_preprocessor(numeric_features, categorical_features):
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor):
    numeric_names = preprocessor.transformers_[0][2]
    cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(
        preprocessor.transformers_[1][2]
    )
    return np.concatenate([numeric_names, cat_names])


def train_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    except ImportError:
        pass

    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
    return fitted


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)
    score = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    if hasattr(model, "feature_importances_"):
        score["feature_importances"] = model.feature_importances_.tolist()
    if hasattr(model, "coef_"):
        score["coefficients"] = model.coef_.tolist()
    return score, y_prob


def segment_risk(probabilities):
    return pd.cut(
        probabilities,
        bins=[-0.001, 0.33, 0.66, 1.0],
        labels=["high-risk", "medium-risk", "low-risk"],
    ).astype(str)


def save_risk_segments(data, path=OUTPUT_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return path


def save_report(report, path=REPORT_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return path


def main():
    df = load_feature_data()
    features = [
        "cgpa",
        "ssc_percentage",
        "puc_percentage",
        "attendance_rate",
        "internship_months",
        "projects_count",
        "extra_curricular",
        "soft_skills_score",
        "technical_skills_score",
        "aptitude_score",
        "english_score",
        "hours_studied_per_week",
        "mentoring_sessions_attended",
        "academic_index",
        "experience_index",
        "skill_balance",
        "attendance_flag",
        "high_tier",
        "stem_branch",
        "extra_activities",
        "work_ratio",
        "study_intensity",
    ]
    categorical = ["gender", "college_tier", "degree", "branch", "age_bucket", "degree_level"]
    X = df[features + categorical]
    y = df["placed_within_6_months"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )
    preprocessor = build_preprocessor(features, categorical)
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor)
    fitted_models = train_models(X_train_transformed, y_train)
    evaluation = {}
    probabilities = {}
    for name, model in fitted_models.items():
        stats, probs = evaluate_model(name, model, X_test_transformed, y_test)
        evaluation[name] = stats
        probabilities[name] = probs
    best_model_name = max(evaluation, key=lambda n: evaluation[n]["roc_auc"])
    best_model = fitted_models[best_model_name]
    segment_df = X_test.reset_index(drop=True).copy()
    segment_df["placed_within_6_months"] = y_test.reset_index(drop=True)
    segment_df["placement_probability"] = probabilities[best_model_name]
    segment_df["risk_segment"] = segment_risk(probabilities[best_model_name])
    save_risk_segments(segment_df)
    report = {
        "best_model": best_model_name,
        "metrics": evaluation,
        "feature_names": feature_names.tolist(),
        "model_count": len(fitted_models),
    }
    save_report(report)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dump(best_model, MODEL_DIR / f"best_model_{best_model_name.replace(' ', '_')}.joblib")
    print(f"Completed training. Best model: {best_model_name}")
    print(f"Model summary saved to {REPORT_PATH}")
    print(f"Risk segments saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
