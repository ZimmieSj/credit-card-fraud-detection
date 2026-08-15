import sys
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from src.config.config import (
    RAW_DATA_PATH,
    SUMMARY_STATISTICS,
    MISSING_VALUES,
    CLASS_DISTRIBUTION,
    CLASS_DISTRIBUTION_PLOT,
    AMOUNT_DISTRIBUTION_PLOT,
    AMOUNT_BOXPLOT,
    FRAUD_AMOUNT_PLOT,
    CORRELATION_HEATMAP,
    create_project_directories,
)

from src.exception import CustomException
from src.logger import logging


class ExploratoryDataAnalysis:
    """Generate and save exploratory data analysis outputs."""

    @staticmethod
    def load_data() -> pd.DataFrame:
        """Load the raw transaction dataset."""

        logging.info("Loading dataset for exploratory data analysis.")

        dataframe = pd.read_csv(RAW_DATA_PATH)

        logging.info(
            "Dataset loaded successfully with shape: %s",
            dataframe.shape,
        )

        return dataframe

    @staticmethod
    def generate_summary_statistics(
        dataframe: pd.DataFrame,
    ) -> None:
        """Generate and save descriptive statistics."""

        summary_statistics = dataframe.describe().transpose()

        summary_statistics.to_csv(
            SUMMARY_STATISTICS,
            index=True,
        )

        logging.info("Summary statistics saved successfully.")

    @staticmethod
    def generate_missing_values(
        dataframe: pd.DataFrame,
    ) -> None:
        """Calculate and save missing-value information."""

        missing_values = (
            dataframe.isnull()
            .sum()
            .rename("missing_values")
            .to_frame()
        )

        missing_values["missing_percentage"] = (
            missing_values["missing_values"]
            / len(dataframe)
            * 100
        )

        missing_values.to_csv(
            MISSING_VALUES,
            index=True,
        )

        logging.info("Missing-values report saved successfully.")

    @staticmethod
    def generate_class_distribution(
        dataframe: pd.DataFrame,
    ) -> pd.Series:
        """Calculate and save the target-class distribution."""

        class_distribution = (
            dataframe["Class"]
            .value_counts()
            .sort_index()
        )

        class_distribution_table = (
            class_distribution
            .rename("transaction_count")
            .to_frame()
        )

        class_distribution_table["percentage"] = (
            class_distribution_table["transaction_count"]
            / len(dataframe)
            * 100
        )

        class_distribution_table.to_csv(
            CLASS_DISTRIBUTION,
            index=True,
        )

        logging.info("Class distribution saved successfully.")

        return class_distribution

    @staticmethod
    def generate_class_distribution_plot(
        class_distribution: pd.Series,
    ) -> None:
        """Generate and save the class-distribution bar chart."""

        plt.figure(figsize=(8, 5))

        class_distribution.plot(
            kind="bar",
        )

        plt.title("Transaction Class Distribution")
        plt.xlabel("Transaction Class")
        plt.ylabel("Number of Transactions")
        plt.xticks(
            ticks=[0, 1],
            labels=["Non-Fraud", "Fraud"],
            rotation=0,
        )

        plt.tight_layout()

        plt.savefig(
            CLASS_DISTRIBUTION_PLOT,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        logging.info(
            "Class distribution plot saved successfully."
        )

    @staticmethod
    def generate_amount_distribution_plot(
        dataframe: pd.DataFrame,
    ) -> None:
        """Generate and save the transaction-amount histogram."""

        plt.figure(figsize=(10, 6))

        plt.hist(
            dataframe["Amount"],
            bins=50,
        )

        plt.title("Transaction Amount Distribution")
        plt.xlabel("Transaction Amount")
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            AMOUNT_DISTRIBUTION_PLOT,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        logging.info(
            "Amount distribution plot saved successfully."
        )

    @staticmethod
    def generate_amount_boxplot(
        dataframe: pd.DataFrame,
    ) -> None:
        """Generate and save the transaction-amount boxplot."""

        plt.figure(figsize=(10, 6))

        plt.boxplot(
            dataframe["Amount"],
            vert=True,
        )

        plt.title("Transaction Amount Boxplot")
        plt.ylabel("Transaction Amount")

        plt.tight_layout()

        plt.savefig(
            AMOUNT_BOXPLOT,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        logging.info("Amount boxplot saved successfully.")

    @staticmethod
    def generate_fraud_amount_plot(
        dataframe: pd.DataFrame,
    ) -> None:
        """Compare fraud and non-fraud transaction amounts."""

        non_fraud_amounts = dataframe.loc[
            dataframe["Class"] == 0,
            "Amount",
        ]

        fraud_amounts = dataframe.loc[
            dataframe["Class"] == 1,
            "Amount",
        ]

        plt.figure(figsize=(10, 6))

        plt.boxplot(
            [non_fraud_amounts, fraud_amounts],
            tick_labels=["Non-Fraud", "Fraud"],
            showfliers=False,
        )

        plt.title("Transaction Amount: Fraud vs Non-Fraud")
        plt.xlabel("Transaction Class")
        plt.ylabel("Transaction Amount")

        plt.tight_layout()

        plt.savefig(
            FRAUD_AMOUNT_PLOT,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        logging.info(
            "Fraud vs non-fraud amount plot saved successfully."
        )

    @staticmethod
    def generate_correlation_heatmap(
        dataframe: pd.DataFrame,
    ) -> None:
        """Generate and save the numerical correlation heatmap."""

        correlation_matrix = dataframe.corr(
            numeric_only=True,
        )

        plt.figure(figsize=(16, 12))

        plt.imshow(
            correlation_matrix,
            cmap="coolwarm",
            aspect="auto",
        )

        plt.colorbar(
            label="Correlation coefficient",
        )

        plt.xticks(
            ticks=range(len(correlation_matrix.columns)),
            labels=correlation_matrix.columns,
            rotation=90,
            fontsize=8,
        )

        plt.yticks(
            ticks=range(len(correlation_matrix.columns)),
            labels=correlation_matrix.columns,
            fontsize=8,
        )

        plt.title("Feature Correlation Heatmap")

        plt.tight_layout()

        plt.savefig(
            CORRELATION_HEATMAP,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        logging.info(
            "Correlation heatmap saved successfully."
        )

    def run_eda(self) -> dict:
        """Run the complete exploratory data analysis workflow."""

        try:
            logging.info(
                "Exploratory data analysis started."
            )

            create_project_directories()

            dataframe = self.load_data()

            self.generate_summary_statistics(dataframe)
            self.generate_missing_values(dataframe)

            class_distribution = (
                self.generate_class_distribution(dataframe)
            )

            self.generate_class_distribution_plot(
                class_distribution
            )

            self.generate_amount_distribution_plot(dataframe)
            self.generate_amount_boxplot(dataframe)
            self.generate_fraud_amount_plot(dataframe)
            self.generate_correlation_heatmap(dataframe)

            results = {
                "dataset_shape": dataframe.shape,
                "summary_statistics_path": SUMMARY_STATISTICS,
                "missing_values_path": MISSING_VALUES,
                "class_distribution_path": CLASS_DISTRIBUTION,
                "class_distribution_plot_path": (
                    CLASS_DISTRIBUTION_PLOT
                ),
                "amount_distribution_plot_path": (
                    AMOUNT_DISTRIBUTION_PLOT
                ),
                "amount_boxplot_path": AMOUNT_BOXPLOT,
                "fraud_amount_plot_path": FRAUD_AMOUNT_PLOT,
                "correlation_heatmap_path": (
                    CORRELATION_HEATMAP
                ),
            }

            logging.info(
                "Exploratory data analysis completed successfully."
            )

            return results

        except Exception as error:
            logging.error(
                "Exploratory data analysis failed: %s",
                error,
            )

            raise CustomException(error, sys)

if __name__ == "__main__":
    eda = ExploratoryDataAnalysis()
    results = eda.run_eda()

    print(
        "Exploratory data analysis completed successfully."
    )

    print(
        f"Dataset shape: {results['dataset_shape']}"
    )

    print(
        "Summary statistics saved at: "
        f"{results['summary_statistics_path']}"
    )

    print(
        "Missing values saved at: "
        f"{results['missing_values_path']}"
    )

    print(
        "Class distribution saved at: "
        f"{results['class_distribution_path']}"
    )

    print(
        "Class distribution plot saved at: "
        f"{results['class_distribution_plot_path']}"
    )

    print(
        "Amount distribution plot saved at: "
        f"{results['amount_distribution_plot_path']}"
    )

    print(
        "Amount boxplot saved at: "
        f"{results['amount_boxplot_path']}"
    )

    print(
        "Fraud vs non-fraud amount plot saved at: "
        f"{results['fraud_amount_plot_path']}"
    )

    print(
        "Correlation heatmap saved at: "
        f"{results['correlation_heatmap_path']}"
    )