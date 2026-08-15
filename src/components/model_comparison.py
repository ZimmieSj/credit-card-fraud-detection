import json
import logging
import sys
from typing import Any
import joblib
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from xgboost import XGBClassifier

from src.exception import CustomException
from src.config.config import (
    BASELINE_MODEL_PATH,
    BASELINE_METRICS_PATH,
    MODEL_COMPARISON_PATH,
    create_project_directories,
)

class ModelComparison:
    """Train and compare baseline classification models."""

    def __init__(self) -> None:
        self.models = self._create_models()

    @staticmethod
    def _create_models() -> dict[str, ClassifierMixin]:
        """Create the baseline models used for comparison."""

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
            "Decision Tree": DecisionTreeClassifier(
                class_weight="balanced",
                random_state=42,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="binary:logistic",
                eval_metric="aucpr",
                random_state=42,
                n_jobs=-1,
            ),
        }

        logging.info(
            "Created %s baseline models.",
            len(models),
        )

        return models
    
    @staticmethod
    def evaluate_model(
        model: ClassifierMixin,
        X_test: Any,
        y_test: Any,
    ) -> dict[str, float]:
        """Evaluate a trained classification model."""

        predictions = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)[:, 1]

        elif hasattr(model, "decision_function"):
            probabilities = model.decision_function(X_test)

        else:
            raise ValueError(
                "The model does not support probability predictions."
            )

        metrics = {
            "precision": precision_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            "recall": recall_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            "f1_score": f1_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            "roc_auc": roc_auc_score(
                y_test,
                probabilities,
            ),
            "pr_auc": average_precision_score(
                y_test,
                probabilities,
            ),
        }

        return metrics
    
    @staticmethod
    def train_model(
        model: ClassifierMixin,
        X_train: Any,
        y_train: Any,
    ) -> ClassifierMixin:
        """Train and return a baseline model."""

        model.fit(
            X_train,
            y_train,
        )

        return model
    
    def compare_models(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any,
    ) -> dict:
        """Train, evaluate and compare all baseline models."""

        try:
            logging.info(
                "Baseline model comparison started."
            )

            create_project_directories()

            comparison_results = []
            trained_models = {}

            for model_name, model in self.models.items():
                logging.info(
                    "Training baseline model: %s",
                    model_name,
            )

                trained_model = self.train_model(
                    model=model,
                    X_train=X_train,
                    y_train=y_train,
                )

                metrics = self.evaluate_model(
                    model=trained_model,
                    X_test=X_test,
                    y_test=y_test,
                )

                trained_models[model_name] = trained_model

                model_result = {
                    "model": model_name,
                    **metrics,
                }

                comparison_results.append(model_result)

                logging.info(
                    "%s completed with PR-AUC: %.4f",
                    model_name,
                    metrics["pr_auc"],
                )

            comparison_dataframe = pd.DataFrame(
                comparison_results
            )

            comparison_dataframe = (
                comparison_dataframe
                .sort_values(
                    by="pr_auc",
                    ascending=False,
                )
                .reset_index(drop=True)
            )

            best_model_name = comparison_dataframe.loc[
                0,
                "model",
            ]

            best_model = trained_models[best_model_name]

            best_model_metrics = (
                comparison_dataframe
                .iloc[0]
                .to_dict()
            )

            joblib.dump(
                best_model,
                BASELINE_MODEL_PATH,
            )

            with open(
                BASELINE_METRICS_PATH,
                "w",
                encoding="utf-8",
            ) as metrics_file:
                json.dump(
                    best_model_metrics,
                    metrics_file,
                    indent=4,
                )

            logging.info(
                "Best baseline model: %s",
                best_model_name,
            )

            logging.info(
                "Model comparison completed successfully."
            )

            return {
                "comparison_results": comparison_dataframe,
                "best_model_name": best_model_name,
                "best_model": best_model,
                "best_model_metrics": best_model_metrics,
                "comparison_path": MODEL_COMPARISON_PATH,
                "baseline_model_path": BASELINE_MODEL_PATH,
                "baseline_metrics_path": BASELINE_METRICS_PATH,
            }

        except Exception as error:
            logging.error(
                "Baseline model comparison failed: %s",
                error,
            )

            raise CustomException(error, sys)