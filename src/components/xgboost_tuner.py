import sys
import json
import joblib
import numpy as np

from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from xgboost import XGBClassifier

from src.exception import CustomException
from src.logger import logging
from src.config.config import (
    XGBOOST_MODEL_PATH,
    XGBOOST_METRICS_PATH,
)


class XGBoostTuner:
    """
    Tune and evaluate an XGBoost classifier.
    """

    def __init__(self):
        self.parameter_grid = {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [
                0.01,
                0.03,
                0.05,
                0.1,
                0.2,
            ],
            "subsample": [
                0.7,
                0.8,
                0.9,
                1.0,
            ],
            "colsample_bytree": [
                0.7,
                0.8,
                0.9,
                1.0,
            ],
            "min_child_weight": [
                1,
                3,
                5,
                7,
            ],
            "gamma": [
                0,
                0.1,
                0.3,
                0.5,
            ],
            "reg_alpha": [
                0,
                0.01,
                0.1,
                1,
            ],
            "reg_lambda": [
                1,
                2,
                5,
                10,
            ],
        }

    def tune_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ):
        """
        Tune XGBoost using RandomizedSearchCV.
        """

        logging.info(
            "XGBoost hyperparameter tuning started."
        )

        try:
            negative_count = np.sum(y_train == 0)
            positive_count = np.sum(y_train == 1)

            scale_pos_weight = (
                negative_count / positive_count
            )

            logging.info(
                f"Calculated scale_pos_weight: "
                f"{scale_pos_weight:.4f}"
            )

            xgboost_model = XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                n_jobs=1,
            )

            randomized_search = RandomizedSearchCV(
                estimator=xgboost_model,
                param_distributions=self.parameter_grid,
                n_iter=5,
                scoring="average_precision",
                cv=3,
                verbose=2,
                random_state=42,
                n_jobs=-1,
            )

            randomized_search.fit(
                X_train,
                y_train,
            )

            logging.info(
                "XGBoost tuning completed."
            )

            logging.info(
                f"Best parameters: "
                f"{randomized_search.best_params_}"
            )

            logging.info(
                f"Best cross-validation PR-AUC: "
                f"{randomized_search.best_score_:.4f}"
            )

            return randomized_search

        except Exception as error:
            logging.error(
                "Error occurred during XGBoost tuning."
            )
            raise CustomException(error, sys)

    def evaluate_model(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ):
        """
        Evaluate the tuned XGBoost model.
        """

        try:
            predictions = model.predict(
                X_test
            )

            probabilities = model.predict_proba(
                X_test
            )[:, 1]

            metrics = {
                "model": "Tuned XGBoost",
                "precision": float(
                    precision_score(
                        y_test,
                        predictions,
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        y_test,
                        predictions,
                        zero_division=0,
                    )
                ),
                "f1_score": float(
                    f1_score(
                        y_test,
                        predictions,
                        zero_division=0,
                    )
                ),
                "roc_auc": float(
                    roc_auc_score(
                        y_test,
                        probabilities,
                    )
                ),
                "pr_auc": float(
                    average_precision_score(
                        y_test,
                        probabilities,
                    )
                ),
            }

            logging.info(
                f"Tuned XGBoost metrics: {metrics}"
            )

            return metrics

        except Exception as error:
            logging.error(
                "Error evaluating tuned XGBoost."
            )
            raise CustomException(error, sys)

    def run_tuning(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ):
        """
        Run tuning, evaluation and artifact saving.
        """

        try:
            randomized_search = self.tune_model(
                X_train,
                y_train,
            )

            best_model = (
                randomized_search.best_estimator_
            )

            metrics = self.evaluate_model(
                best_model,
                X_test,
                y_test,
            )

            metrics[
                "cross_validation_pr_auc"
            ] = float(
                randomized_search.best_score_
            )

            metrics[
                "best_parameters"
            ] = randomized_search.best_params_

            joblib.dump(
                best_model,
                XGBOOST_MODEL_PATH,
            )

            with open(
                XGBOOST_METRICS_PATH,
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    metrics,
                    file,
                    indent=4,
                )

            logging.info(
                f"Tuned XGBoost model saved at: "
                f"{XGBOOST_MODEL_PATH}"
            )

            logging.info(
                f"XGBoost metrics saved at: "
                f"{XGBOOST_METRICS_PATH}"
            )
            

            return {
                "model": best_model,
                "metrics": metrics,
                "model_path": XGBOOST_MODEL_PATH,
                "metrics_path": XGBOOST_METRICS_PATH,
            }

        except Exception as error:
            logging.error(
                "XGBoost tuning process failed."
            )
            raise CustomException(error, sys)