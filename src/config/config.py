from pathlib import Path


# ============================================================
# Project directories
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"

EDA_DIR = ARTIFACTS_DIR / "eda"


# ============================================================
# Source data
# ============================================================

SOURCE_DATA_PATH = DATA_DIR / "creditcard.csv"


# ============================================================
# Data ingestion outputs
# ============================================================

RAW_DATA_PATH = ARTIFACTS_DIR / "raw.csv"
TRAIN_DATA_PATH = ARTIFACTS_DIR / "train.csv"
TEST_DATA_PATH = ARTIFACTS_DIR / "test.csv"


# ============================================================
# Data validation outputs
# ============================================================

VALIDATION_STATUS_PATH = ARTIFACTS_DIR / "validation_status.txt"


# ============================================================
# Data transformation outputs
# ============================================================

PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.pkl"
FEATURE_NAMES_PATH = (
    ARTIFACTS_DIR / "feature_names.pkl"
)

# ============================================================
# EDA table outputs
# ============================================================

SUMMARY_STATISTICS = EDA_DIR / "summary_statistics.csv"
MISSING_VALUES = EDA_DIR / "missing_values.csv"
CLASS_DISTRIBUTION = EDA_DIR / "class_distribution.csv"


# ============================================================
# EDA visualisation outputs
# ============================================================

CLASS_DISTRIBUTION_PLOT = (
    EDA_DIR / "class_distribution.png"
)

AMOUNT_DISTRIBUTION_PLOT = (
    EDA_DIR / "amount_distribution.png"
)

AMOUNT_BOXPLOT = (
    EDA_DIR / "amount_boxplot.png"
)

CORRELATION_HEATMAP = (
    EDA_DIR / "correlation_heatmap.png"
)

FRAUD_AMOUNT_PLOT = (
    EDA_DIR / "fraud_vs_nonfraud_amount.png"
)

CORRELATION_HEATMAP = (
    EDA_DIR / "correlation_heatmap.png"
)

# ============================================================
# EDA report
# ============================================================

EDA_REPORT = EDA_DIR / "eda_report.md"


# ============================================================
# Baseline model outputs
# ============================================================

BASELINE_MODEL_PATH = (
    MODELS_DIR / "baseline_model.pkl"
)

BASELINE_METRICS_PATH = (
    ARTIFACTS_DIR / "baseline_metrics.json"
)

MODEL_COMPARISON_PATH = (
    ARTIFACTS_DIR / "model_comparison.csv"
)


# ============================================================
# Random Forest outputs
# ============================================================

RANDOM_FOREST_MODEL_PATH = (
    ARTIFACTS_DIR / "tuned_random_forest.pkl"
)

RANDOM_FOREST_METRICS_PATH = (
    ARTIFACTS_DIR / "tuned_random_forest_metrics.txt"
)

RANDOM_FOREST_FEATURE_IMPORTANCE_PATH = (
    ARTIFACTS_DIR / "random_forest_feature_importance.csv"
)

XGBOOST_MODEL_PATH = (
    MODELS_DIR / "xgboost_tuned_model.pkl"
)

XGBOOST_METRICS_PATH = (
    ARTIFACTS_DIR / "xgboost_tuned_metrics.json"
)


# ============================================================
# XGBoost outputs
# ============================================================

XGBOOST_MODEL_PATH = (
MODELS_DIR / "tuned_xgboost.pkl"
)

XGBOOST_METRICS_PATH = (
    ARTIFACTS_DIR / "tuned_xgboost_metrics.json"
)

XGBOOST_FEATURE_IMPORTANCE_PATH = (
    ARTIFACTS_DIR / "xgboost_feature_importance.csv"
)


# ============================================================
# Model comparison and final model outputs
# ============================================================

MODEL_COMPARISON_PATH = (
    ARTIFACTS_DIR / "model_comparison.csv"
)

FINAL_MODEL_PATH = (
    ARTIFACTS_DIR / "final_model.pkl"
)


# ============================================================
# Threshold optimisation outputs
# ============================================================

THRESHOLD_RESULTS_PATH = (
    ARTIFACTS_DIR / "threshold_results.csv"
)

FINAL_THRESHOLD_PATH = (
    ARTIFACTS_DIR / "final_threshold.txt"
)

# ============================================================
# SHAP Explainability
# ============================================================

SHAP_DIR = ARTIFACTS_DIR / "shap"

SHAP_SUMMARY_PLOT = (
    SHAP_DIR / "shap_summary.png"
)

SHAP_BAR_PLOT = (
    SHAP_DIR / "shap_bar.png"
)

FEATURE_IMPORTANCE_PATH = (
    SHAP_DIR / "feature_importance.csv"
)

SHAP_VALUES_PATH = (
    SHAP_DIR / "shap_values.pkl"
)


# ============================================================
# Directory creation
# ============================================================

def create_project_directories() -> None:
    """Create all required project directories."""

    directories = [
        DATA_DIR,
        ARTIFACTS_DIR,
        LOGS_DIR,
        MODELS_DIR,
        EDA_DIR,
        SHAP_DIR,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )