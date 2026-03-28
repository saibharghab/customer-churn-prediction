"""
Predictive Customer Churn Model
================================
Supervised ML pipeline to predict customer churn using
Logistic Regression, Random Forest, and XGBoost with
SHAP-based interpretability and a Flask scoring API.

Requirements:
    pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn flask

Dataset:
    Expects a CSV with a 'Churn' target column (0/1 or True/False).
    A synthetic telecom dataset is generated automatically if no file is provided.
"""

import os
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
from flask import Flask, request, jsonify

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, RocCurveDisplay
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "output"
MODEL_PATH = os.path.join(OUTPUT_DIR, "churn_model.pkl")
SCALER_PATH = os.path.join(OUTPUT_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(OUTPUT_DIR, "feature_names.pkl")
RANDOM_STATE = 42


# ── Synthetic Data Generation ─────────────────────────────────────────────────

def generate_synthetic_data(n=15000, random_state=RANDOM_STATE) -> pd.DataFrame:
    """Generate a realistic synthetic telecom churn dataset."""
    rng = np.random.RandomState(random_state)
    df = pd.DataFrame({
        "tenure":              rng.randint(1, 73, n),
        "monthly_charges":     rng.uniform(20, 120, n).round(2),
        "total_charges":       rng.uniform(100, 8000, n).round(2),
        "num_products":        rng.randint(1, 5, n),
        "contract_type":       rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20]),
        "payment_method":      rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
        "internet_service":    rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.44, 0.21]),
        "tech_support":        rng.choice(["Yes", "No", "No internet service"], n),
        "online_security":     rng.choice(["Yes", "No", "No internet service"], n),
        "senior_citizen":      rng.choice([0, 1], n, p=[0.84, 0.16]),
        "partner":             rng.choice(["Yes", "No"], n),
        "dependents":          rng.choice(["Yes", "No"], n),
        "paperless_billing":   rng.choice(["Yes", "No"], n, p=[0.60, 0.40]),
        "num_support_calls":   rng.randint(0, 10, n),
    })
    # Churn probability influenced by key features
    churn_prob = (
        0.05
        + 0.30 * (df["contract_type"] == "Month-to-month").astype(float)
        - 0.15 * (df["contract_type"] == "Two year").astype(float)
        + 0.20 * (df["internet_service"] == "Fiber optic").astype(float)
        + 0.01 * df["num_support_calls"]
        - 0.002 * df["tenure"]
        + 0.001 * df["monthly_charges"]
        + rng.uniform(-0.05, 0.05, n)
    ).clip(0.02, 0.92)
    df["Churn"] = (rng.uniform(0, 1, n) < churn_prob).astype(int)
    logger.info(f"Generated {n} records | Churn rate: {df['Churn'].mean():.2%}")
    return df


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Encode categoricals, scale numerics, return X, y, feature_names."""
    df = df.copy()

    # Normalize target
    if df["Churn"].dtype == object:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0, "True": 1, "False": 0})
    df["Churn"] = df["Churn"].astype(int)
    y = df.pop("Churn")

    # Drop high-cardinality / ID columns if present
    drop_cols = [c for c in df.columns if "id" in c.lower() or "customerid" in c.lower()]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    # Encode categoricals
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    # Convert TotalCharges if loaded as string
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df.fillna(df.median(numeric_only=True), inplace=True)

    feature_names = list(df.columns)
    logger.info(f"Features selected: {len(feature_names)} | Class balance: {y.mean():.2%} churn")
    return df, y, feature_names


# ── EDA ───────────────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame, y: pd.Series, output_dir: str) -> None:
    """Generate EDA charts: correlation heatmap and churn rate by contract type."""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Exploratory Data Analysis", fontsize=15, fontweight="bold")

    # Correlation heatmap (top features)
    corr = df.copy()
    corr["Churn"] = y
    top_corr = corr.corr()["Churn"].abs().sort_values(ascending=False).head(12).index
    sns.heatmap(
        corr[top_corr].corr(), annot=True, fmt=".2f", cmap="coolwarm",
        ax=axes[0], linewidths=0.5, square=True
    )
    axes[0].set_title("Feature Correlation Heatmap (Top 12)")

    # Class imbalance bar
    churn_counts = y.value_counts()
    axes[1].bar(["Not Churned", "Churned"], churn_counts.values,
                color=["#2ecc71", "#e74c3c"], edgecolor="white", width=0.5)
    axes[1].set_title("Class Distribution")
    axes[1].set_ylabel("Count")
    for bar, count in zip(axes[1].patches, churn_counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
            f"{count}\n({count/len(y)*100:.1f}%)", ha="center", fontweight="bold"
        )

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda.png"), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("EDA charts saved.")


# ── Model Training ────────────────────────────────────────────────────────────

def train_models(X_train, y_train) -> dict:
    """Train LR, RF, XGBoost with GridSearchCV. Return fitted models."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Logistic Regression
    logger.info("Training Logistic Regression...")
    lr = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        {"C": [0.01, 0.1, 1, 10], "solver": ["lbfgs", "liblinear"]},
        cv=cv, scoring="f1", n_jobs=-1
    )
    lr.fit(X_train, y_train)

    # Random Forest
    logger.info("Training Random Forest...")
    rf = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [100, 200], "max_depth": [None, 10, 20], "min_samples_split": [2, 5]},
        cv=cv, scoring="f1", n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # XGBoost
    logger.info("Training XGBoost...")
    xgb = GridSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0),
        {"n_estimators": [100, 200], "max_depth": [4, 6], "learning_rate": [0.05, 0.1], "subsample": [0.8, 1.0]},
        cv=cv, scoring="f1", n_jobs=-1
    )
    xgb.fit(X_train, y_train)

    return {"logistic_regression": lr.best_estimator_, "random_forest": rf.best_estimator_, "xgboost": xgb.best_estimator_}


def build_ensemble(models: dict) -> VotingClassifier:
    """Build a soft-voting ensemble from the trained models."""
    return VotingClassifier(
        estimators=list(models.items()), voting="soft"
    )


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(models: dict, ensemble, X_test, y_test, feature_names: list, output_dir: str) -> None:
    """Evaluate all models, print metrics, generate ROC + SHAP charts."""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Model Evaluation", fontsize=15, fontweight="bold")

    print("\n" + "=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)

    all_models = {**models, "ensemble": ensemble}
    for name, model in all_models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        print(f"\n{name.upper().replace('_',' ')}")
        print(f"  F1 Score : {f1:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Not Churned", "Churned"]))

    # ROC curves
    for name, model in all_models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name.replace("_", " ").title(), ax=axes[0])
    axes[0].set_title("ROC Curves")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)

    # Confusion matrix for ensemble
    cm = confusion_matrix(y_test, ensemble.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
                xticklabels=["Not Churned", "Churned"], yticklabels=["Not Churned", "Churned"])
    axes[1].set_title("Ensemble Confusion Matrix")
    axes[1].set_ylabel("Actual")
    axes[1].set_xlabel("Predicted")

    # Feature importance from XGBoost
    xgb_model = models["xgboost"]
    importances = pd.Series(xgb_model.feature_importances_, index=feature_names).sort_values(ascending=True).tail(12)
    importances.plot(kind="barh", ax=axes[2], color="#9b59b6")
    axes[2].set_title("XGBoost Feature Importance (Top 12)")
    axes[2].set_xlabel("Importance Score")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "evaluation.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # SHAP values
    logger.info("Generating SHAP summary plot...")
    X_sample = pd.DataFrame(X_test[:300], columns=feature_names)
    explainer = shap.TreeExplainer(models["xgboost"])
    shap_values = explainer.shap_values(X_sample)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("All evaluation charts saved.")


# ── Flask Scoring API ─────────────────────────────────────────────────────────

app = Flask(__name__)
_model = _scaler = _features = None

def _load_artifacts():
    global _model, _scaler, _features
    _model   = joblib.load(MODEL_PATH)
    _scaler  = joblib.load(SCALER_PATH)
    _features = joblib.load(FEATURES_PATH)

@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: { "records": [ { feature: value, ... }, ... ] }
    Returns: { "predictions": [ { "churn_probability": 0.82, "churn_prediction": 1 }, ... ] }
    """
    global _model, _scaler, _features
    if _model is None:
        _load_artifacts()
    data = request.get_json()
    records = data.get("records", [])
    if not records:
        return jsonify({"error": "No records provided"}), 400
    try:
        df = pd.DataFrame(records)[_features]
        X_scaled = _scaler.transform(df)
        probs = _model.predict_proba(X_scaled)[:, 1]
        preds = (probs >= 0.5).astype(int)
        return jsonify({
            "predictions": [
                {"churn_probability": round(float(p), 4), "churn_prediction": int(pred)}
                for p, pred in zip(probs, preds)
            ]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/health")
def health():
    return jsonify({"status": "ok"})


# ── Main ──────────────────────────────────────────────────────────────────────

def main(data_path: str | None = None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load or generate data
    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
        logger.info(f"Loaded dataset: {df.shape}")
    else:
        logger.info("No data file provided — generating synthetic dataset.")
        df = generate_synthetic_data()

    X, y, feature_names = preprocess(df)
    run_eda(X, y, OUTPUT_DIR)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    models = train_models(X_train, y_train)
    ensemble = build_ensemble(models)
    ensemble.fit(X_train, y_train)

    evaluate(models, ensemble, X_test, y_test, feature_names, OUTPUT_DIR)

    # Save artifacts for the API
    joblib.dump(ensemble, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(feature_names, FEATURES_PATH)
    logger.info(f"Model artifacts saved to {OUTPUT_DIR}/")

    print(f"\n✅ Training complete. Artifacts in '{OUTPUT_DIR}/'")
    print(f"   Start scoring API: python {__file__} --serve")


if __name__ == "__main__":
    import sys
    if "--serve" in sys.argv:
        _load_artifacts()
        print("Starting churn scoring API at http://localhost:5001/predict")
        app.run(port=5001)
    else:
        data_file = sys.argv[1] if len(sys.argv) > 1 else None
        main(data_file)
