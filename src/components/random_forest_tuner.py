import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src.exception import CustomException
from src.logger import logging
from src.utils.utils import load_object, save_object

from src.config.config import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    PREPROCESSOR_PATH,
    RANDOM_FOREST_MODEL_PATH,
    RANDOM_FOREST_METRICS_PATH,
    RANDOM_FOREST_FEATURE_IMPORTANCE_PATH,
)


@dataclass
class ModelTrainerConfig:
    model_file_path: str = os.path.join(
        RANDOM_FOREST_MODEL_PATH,
    )

    metrics_file_path: str = os.path.join(
        RANDOM_FOREST_METRICS_PATH,
    )

    feature_importance_file_path: str = os.path.join(
        RANDOM_FOREST_FEATURE_IMPORTANCE_PATH,
    )

    preprocessor_file_path: str = os.path.join(
        PREPROCESSOR_PATH,
    )


class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()

    @staticmethod
    def evaluate_model(
        model,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict:
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]

        return {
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
            "confusion_matrix": confusion_matrix(
                y_test,
                predictions,
            ),
            "classification_report": classification_report(
                y_test,
                predictions,
                zero_division=0,
            ),
        }

    def tune_random_forest(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
    ):
        logging.info("Random Forest hyperparameter tuning started.")

        random_forest = RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

        parameter_distributions = {
            "n_estimators": [
                100,
                150,
                200,
                300,
                400,
            ],
            "max_depth": [
                None,
                8,
                12,
                16,
                20,
            ],
            "min_samples_split": [
                2,
                5,
                10,
            ],
            "min_samples_leaf": [
                1,
                2,
                4,
            ],
            "max_features": [
                "sqrt",
                "log2",
                None,
            ],
            "class_weight": [
                "balanced",
                "balanced_subsample",
            ],
        }

        cross_validation = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=42,
        )

        search = RandomizedSearchCV(
            estimator=random_forest,
            param_distributions=parameter_distributions,
            n_iter=15,
            scoring="average_precision",
            cv=cross_validation,
            verbose=2,
            random_state=42,
            n_jobs=-1,
            refit=True,
        )

        search.fit(x_train, y_train)

        logging.info(
            f"Best parameters: {search.best_params_}"
        )

        logging.info(
            f"Best cross-validation PR-AUC: "
            f"{search.best_score_:.4f}"
        )

        return search.best_estimator_, search.best_params_, search.best_score_

    def get_feature_names(
        self,
        number_of_features: int,
    ) -> list[str]:
        try:
            preprocessor = load_object(
                self.config.preprocessor_file_path
            )

            feature_names = preprocessor.get_feature_names_out()

            cleaned_feature_names = []

            for feature_name in feature_names:
                cleaned_name = feature_name.split("__")[-1]
                cleaned_feature_names.append(cleaned_name)

            if len(cleaned_feature_names) != number_of_features:
                raise ValueError(
                    "The number of feature names does not match "
                    "the transformed feature count."
                )

            return cleaned_feature_names

        except Exception:
            logging.warning(
                "Could not retrieve feature names from the "
                "preprocessor. Generic names will be used."
            )

            return [
                f"feature_{index}"
                for index in range(number_of_features)
            ]

    def save_feature_importance(
        self,
        model: RandomForestClassifier,
        feature_names: list[str],
    ) -> pd.DataFrame:
        importance_dataframe = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        )

        importance_dataframe = importance_dataframe.sort_values(
            by="importance",
            ascending=False,
        ).reset_index(drop=True)

        importance_dataframe.to_csv(
            self.config.feature_importance_file_path,
            index=False,
        )

        logging.info(
            "Feature importance saved successfully at: "
            f"{self.config.feature_importance_file_path}"
        )

        return importance_dataframe

    def save_metrics(
        self,
        metrics: dict,
        best_parameters: dict,
        cross_validation_pr_auc: float,
    ) -> None:
        os.makedirs(
            os.path.dirname(self.config.metrics_file_path),
            exist_ok=True,
        )

        with open(
            self.config.metrics_file_path,
            "w",
            encoding="utf-8",
        ) as metrics_file:
            metrics_file.write(
                "Tuned Random Forest Results\n"
            )
            metrics_file.write(
                "=" * 60 + "\n\n"
            )

            metrics_file.write(
                f"Best parameters: {best_parameters}\n\n"
            )

            metrics_file.write(
                f"Cross-validation PR-AUC: "
                f"{cross_validation_pr_auc:.4f}\n"
            )
            metrics_file.write(
                f"Test precision: "
                f"{metrics['precision']:.4f}\n"
            )
            metrics_file.write(
                f"Test recall: "
                f"{metrics['recall']:.4f}\n"
            )
            metrics_file.write(
                f"Test F1-score: "
                f"{metrics['f1_score']:.4f}\n"
            )
            metrics_file.write(
                f"Test ROC-AUC: "
                f"{metrics['roc_auc']:.4f}\n"
            )
            metrics_file.write(
                f"Test PR-AUC: "
                f"{metrics['pr_auc']:.4f}\n\n"
            )

            metrics_file.write(
                "Confusion matrix:\n"
            )
            metrics_file.write(
                f"{metrics['confusion_matrix']}\n\n"
            )

            metrics_file.write(
                "Classification report:\n"
            )
            metrics_file.write(
                metrics["classification_report"]
            )

    def initiate_model_training(
        self,
        train_array: np.ndarray,
        test_array: np.ndarray,
    ):
        logging.info("Tuned model training started.")

        try:
            x_train = train_array[:, :-1]
            y_train = train_array[:, -1].astype(int)

            x_test = test_array[:, :-1]
            y_test = test_array[:, -1].astype(int)

            tuned_model, best_parameters, cv_pr_auc = (
                self.tune_random_forest(
                    x_train=x_train,
                    y_train=y_train,
                )
            )

            metrics = self.evaluate_model(
                model=tuned_model,
                x_test=x_test,
                y_test=y_test,
            )

            save_object(
                file_path=self.config.model_file_path,
                object_to_save=tuned_model,
            )

            feature_names = self.get_feature_names(
                number_of_features=x_train.shape[1]
            )

            feature_importance = self.save_feature_importance(
                model=tuned_model,
                feature_names=feature_names,
            )

            self.save_metrics(
                metrics=metrics,
                best_parameters=best_parameters,
                cross_validation_pr_auc=cv_pr_auc,
            )

            logging.info(
                "Tuned Random Forest saved successfully."
            )

            return {
                "model": tuned_model,
                "metrics": metrics,
                "best_parameters": best_parameters,
                "cross_validation_pr_auc": cv_pr_auc,
                "feature_importance": feature_importance,
            }

        except Exception as error:
            logging.error(
                "An error occurred during tuned model training."
            )
            raise CustomException(error, sys)


if __name__ == "__main__":
    from src.components.data_transformation import (
        DataTransformation,
    )

    transformation = DataTransformation()

    train_array, test_array, _ = (
        transformation.initiate_data_transformation(
            train_data_path= TRAIN_DATA_PATH,
            test_data_path=  TEST_DATA_PATH,
        )
    )

    trainer = ModelTrainer()

    results = trainer.initiate_model_training(
        train_array=train_array,
        test_array=test_array,
    )

    metrics = results["metrics"]

    print("\nTuned Random Forest completed successfully.")
    print(
        f"Cross-validation PR-AUC: "
        f"{results['cross_validation_pr_auc']:.4f}"
    )
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-score: {metrics['f1_score']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"PR-AUC: {metrics['pr_auc']:.4f}")

    print("\nBest parameters:")
    print(results["best_parameters"])

    print("\nTop 10 most important features:")
    print(
        results["feature_importance"].head(10).to_string(
            index=False
        )
    )

    print(
        f"\nModel saved at: "
        f"{trainer.config.model_file_path}"
    )