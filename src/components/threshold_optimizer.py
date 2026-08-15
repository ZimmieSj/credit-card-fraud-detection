import sys
from typing import Any

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)

from src.config.config import (
    FINAL_THRESHOLD_PATH,
    THRESHOLD_RESULTS_PATH,
    create_project_directories,
)
from src.exception import CustomException
from src.logger import logging


class ThresholdOptimizer:
    """
    Select a classification threshold using out-of-fold
    probabilities from the training dataset.
    """

    def __init__(
        self,
        minimum_precision: float = 0.80,
        cv_folds: int = 3,
    ) -> None:
        self.minimum_precision = minimum_precision
        self.cv_folds = cv_folds

    def generate_training_probabilities(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> np.ndarray:
        """
        Generate out-of-fold probabilities.

        Each transaction is scored by a model that was not
        trained on that transaction.
        """

        logging.info(
            "Generating out-of-fold probabilities for "
            "threshold optimisation."
        )

        cross_validation = StratifiedKFold(
            n_splits=self.cv_folds,
            shuffle=True,
            random_state=42,
        )

        model_copy = clone(model)

        probabilities = cross_val_predict(
            estimator=model_copy,
            X=X_train,
            y=y_train,
            cv=cross_validation,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]

        return probabilities

    def create_threshold_table(
        self,
        y_train: np.ndarray,
        probabilities: np.ndarray,
    ) -> pd.DataFrame:
        """Calculate metrics across possible thresholds."""

        precision, recall, thresholds = (
            precision_recall_curve(
                y_train,
                probabilities,
            )
        )

        # Precision and recall contain one additional value.
        precision = precision[:-1]
        recall = recall[:-1]

        denominator = precision + recall

        f1_scores = np.divide(
            2 * precision * recall,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator != 0,
        )

        threshold_table = pd.DataFrame(
            {
                "threshold": thresholds,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_scores,
            }
        )

        return threshold_table

    def select_threshold(
        self,
        threshold_table: pd.DataFrame,
    ) -> pd.Series:
        """
        Select the threshold that produces the highest recall
        while maintaining the required minimum precision.
        """

        acceptable_thresholds = threshold_table[
            threshold_table["precision"]
            >= self.minimum_precision
        ]

        if acceptable_thresholds.empty:
            logging.warning(
                "No threshold met minimum precision %.2f. "
                "Selecting the threshold with maximum F1-score.",
                self.minimum_precision,
            )

            best_index = threshold_table[
                "f1_score"
            ].idxmax()

            return threshold_table.loc[best_index]

        acceptable_thresholds = (
            acceptable_thresholds.sort_values(
                by=[
                    "recall",
                    "f1_score",
                    "precision",
                ],
                ascending=[
                    False,
                    False,
                    False,
                ],
            )
        )

        return acceptable_thresholds.iloc[0]

    @staticmethod
    def evaluate_threshold(
        model: Any,
        threshold: float,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict:
        """Evaluate the selected threshold on the test set."""

        test_probabilities = model.predict_proba(
            X_test
        )[:, 1]

        predictions = (
            test_probabilities >= threshold
        ).astype(int)

        return {
            "threshold": float(threshold),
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
                    test_probabilities,
                )
            ),
            "pr_auc": float(
                average_precision_score(
                    y_test,
                    test_probabilities,
                )
            ),
            "confusion_matrix": (
                confusion_matrix(
                    y_test,
                    predictions,
                ).tolist()
            ),
        }

    def run_optimization(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict:
        """Run threshold selection and final evaluation."""

        try:
            logging.info(
                "Threshold optimisation started."
            )

            create_project_directories()

            training_probabilities = (
                self.generate_training_probabilities(
                    model=model,
                    X_train=X_train,
                    y_train=y_train,
                )
            )

            threshold_table = (
                self.create_threshold_table(
                    y_train=y_train,
                    probabilities=training_probabilities,
                )
            )

            threshold_table.to_csv(
                THRESHOLD_RESULTS_PATH,
                index=False,
            )

            selected_row = self.select_threshold(
                threshold_table
            )

            selected_threshold = float(
                selected_row["threshold"]
            )

            test_metrics = self.evaluate_threshold(
                model=model,
                threshold=selected_threshold,
                X_test=X_test,
                y_test=y_test,
            )

            with open(
                FINAL_THRESHOLD_PATH,
                "w",
                encoding="utf-8",
            ) as threshold_file:
                threshold_file.write(
                    f"{selected_threshold:.10f}"
                )

            logging.info(
                "Selected threshold: %.6f",
                selected_threshold,
            )

            logging.info(
                "Threshold test metrics: %s",
                test_metrics,
            )

            logging.info(
                "Threshold optimisation completed."
            )

            return {
                "selected_threshold": (
                    selected_threshold
                ),
                "training_precision": float(
                    selected_row["precision"]
                ),
                "training_recall": float(
                    selected_row["recall"]
                ),
                "training_f1_score": float(
                    selected_row["f1_score"]
                ),
                "test_metrics": test_metrics,
                "threshold_results_path": (
                    THRESHOLD_RESULTS_PATH
                ),
                "final_threshold_path": (
                    FINAL_THRESHOLD_PATH
                ),
            }

        except Exception as error:
            logging.error(
                "Threshold optimisation failed: %s",
                error,
            )

            raise CustomException(error, sys)