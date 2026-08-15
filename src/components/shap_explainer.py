import sys
import pickle

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from src.exception import CustomException
from src.logger import logging

from src.config.config import (
    SHAP_SUMMARY_PLOT,
    SHAP_BAR_PLOT,
    FEATURE_IMPORTANCE_PATH,
    SHAP_VALUES_PATH,
    FEATURE_NAMES_PATH,
    create_project_directories,
)

class SHAPExplainer:
    """
    Generate SHAP explanations for the tuned XGBoost model.
    """

    def __init__(self):
        create_project_directories()
    def calculate_shap_values(
        self,
        model,
        X_train,
    ):
        """
        Calculate SHAP values using a sample of the
        training data.
        """

        logging.info(
            "Calculating SHAP values."
        )

        try:

            sample_size = min(
                5000,
                len(X_train),
            )

            X_sample = X_train[:sample_size]

            explainer = shap.TreeExplainer(
                model
            )

            shap_values = explainer.shap_values(
                X_sample
            )

            logging.info(
                "SHAP values calculated successfully."
            )

            return (
                X_sample,
                shap_values,
            )

        except Exception as error:

            logging.error(
                "Failed to calculate SHAP values."
            )

            raise CustomException(
                error,
                sys,
            )    
            
    def save_feature_importance(
        self,
        shap_values,
        X_sample,
    ):
        """
        Save global feature importance.
        """

        logging.info(
            "Saving SHAP feature importance."
        )

        try:

            with open(
                FEATURE_NAMES_PATH,
                "rb",
            ) as file:
                feature_names = pickle.load(file)

            feature_names = [
                name.replace(
                    "remainder__",
                    ""
                ).replace(
                    "amount_pipeline__",
                    ""
                )
                for name in feature_names
            ]

            feature_importance = pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": np.abs(
                        shap_values
                    ).mean(axis=0),
                }
            )

            feature_importance = (
                feature_importance.sort_values(
                    by="importance",
                    ascending=False,
                )
            )

            feature_importance.to_csv(
                FEATURE_IMPORTANCE_PATH,
                index=False,
            )

            logging.info(
                "Feature importance saved successfully."
            )

            return feature_importance

        except Exception as error:

            logging.error(
                "Failed to save feature importance."
            )

            raise CustomException(
                error,
                sys,
            )
            
    def create_summary_plot(
        self,
        shap_values,
        X_sample,
    ):
        """
        Create and save the SHAP summary plot.
        """

        logging.info(
            "Creating SHAP summary plot."
        )

        try:

            plt.figure(
                figsize=(10, 8)
            )

            shap.summary_plot(
                shap_values,
                X_sample,
                show=False,
            )

            plt.tight_layout()

            plt.savefig(
                SHAP_SUMMARY_PLOT,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close()

            logging.info(
                "SHAP summary plot saved successfully."
            )

        except Exception as error:

            logging.error(
                "Failed to create SHAP summary plot."
            )

            raise CustomException(
                error,
                sys,
            )
            
    def create_bar_plot(
        self,
        shap_values,
        X_sample,
    ):
        """
        Create and save the SHAP bar plot.
        """

        logging.info(
            "Creating SHAP bar plot."
        )

        try:

            plt.figure(
                figsize=(10, 8)
            )

            shap.summary_plot(
                shap_values,
                X_sample,
                plot_type="bar",
                show=False,
            )

            plt.tight_layout()

            plt.savefig(
                SHAP_BAR_PLOT,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close()

            logging.info(
                "SHAP bar plot saved successfully."
            )

        except Exception as error:

            logging.error(
                "Failed to create SHAP bar plot."
            )

            raise CustomException(
                error,
                sys,
            )
            
    def run_explainer(
        self,
        model,
        X_train,
    ):
        """
        Run the complete SHAP explainability pipeline.
        """

        logging.info(
            "SHAP explainability started."
        )

        try:

            X_sample, shap_values = (
                self.calculate_shap_values(
                    model=model,
                    X_train=X_train,
                )
            )

            feature_importance = (
                self.save_feature_importance(
                    shap_values=shap_values,
                    X_sample=X_sample,
                )
            )

            self.create_summary_plot(
                shap_values=shap_values,
                X_sample=X_sample,
            )

            self.create_bar_plot(
                shap_values=shap_values,
                X_sample=X_sample,
            )

            with open(
                SHAP_VALUES_PATH,
                "wb",
            ) as file:

                pickle.dump(
                    shap_values,
                    file,
                )

            logging.info(
                "SHAP explainability completed successfully."
            )

            return {
                "feature_importance": feature_importance,
                "summary_plot_path": SHAP_SUMMARY_PLOT,
                "bar_plot_path": SHAP_BAR_PLOT,
                "feature_importance_path": FEATURE_IMPORTANCE_PATH,
                "shap_values_path": SHAP_VALUES_PATH,
            }

        except Exception as error:

            logging.error(
                "SHAP explainability failed."
            )

            raise CustomException(
                error,
                sys,
            )