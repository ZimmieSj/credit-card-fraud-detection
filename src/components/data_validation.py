
import os
import sys
from dataclasses import dataclass

import pandas as pd

from src.exception import CustomException
from src.logger import logging

from src.config.config import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    VALIDATION_STATUS_PATH,
)


@dataclass
class DataValidationConfig:
    validation_status_file: str = os.path.join(
        "artifacts",
        "validation_status.txt",
    )


class DataValidation:
    def __init__(self):
        self.config = DataValidationConfig()

        self.required_columns = [
            "Time",
            "V1",
            "V2",
            "V3",
            "V4",
            "V5",
            "V6",
            "V7",
            "V8",
            "V9",
            "V10",
            "V11",
            "V12",
            "V13",
            "V14",
            "V15",
            "V16",
            "V17",
            "V18",
            "V19",
            "V20",
            "V21",
            "V22",
            "V23",
            "V24",
            "V25",
            "V26",
            "V27",
            "V28",
            "Amount",
            "Class",
        ]

    def validate_columns(self, dataframe: pd.DataFrame) -> bool:
        missing_columns = [
            column
            for column in self.required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            logging.error(
                f"Missing required columns: {missing_columns}"
            )
            return False

        logging.info("All required columns are present.")
        return True

    def validate_empty_dataset(self, dataframe: pd.DataFrame) -> bool:
        if dataframe.empty:
            logging.error("Dataset is empty.")
            return False

        logging.info("Dataset is not empty.")
        return True

    def validate_missing_values(self, dataframe: pd.DataFrame) -> bool:
        missing_values = dataframe.isnull().sum().sum()

        if missing_values > 0:
            logging.warning(
                f"Dataset contains {missing_values} missing values."
            )
            return False

        logging.info("No missing values detected.")
        return True

    def validate_target_column(self, dataframe: pd.DataFrame) -> bool:
        if "Class" not in dataframe.columns:
            logging.error("Target column 'Class' is missing.")
            return False

        valid_target_values = set(dataframe["Class"].unique())
        expected_target_values = {0, 1}

        if not valid_target_values.issubset(expected_target_values):
            logging.error(
                f"Unexpected target values found: {valid_target_values}"
            )
            return False

        logging.info("Target column contains valid values.")
        return True

    def validate_class_distribution(
        self,
        dataframe: pd.DataFrame,
    ) -> bool:
        class_counts = dataframe["Class"].value_counts()

        if 0 not in class_counts.index or 1 not in class_counts.index:
            logging.error(
                "Both fraud and non-fraud classes must be present."
            )
            return False

        fraud_ratio = dataframe["Class"].mean()

        logging.info(
            f"Fraud ratio in dataset: {fraud_ratio:.6f}"
        )

        if fraud_ratio <= 0 or fraud_ratio >= 1:
            logging.error("Invalid fraud class distribution.")
            return False

        return True

    def validate_duplicates(self, dataframe: pd.DataFrame) -> bool:
        duplicate_count = dataframe.duplicated().sum()

        if duplicate_count > 0:
            logging.warning(
                f"Dataset contains {duplicate_count} duplicate rows."
            )

        else:
            logging.info("No duplicate rows detected.")

        return True

    def initiate_data_validation(
        self,
        train_data_path: str,
        test_data_path: str,
    ) -> bool:
        logging.info("Data validation started.")

        try:
            train_dataframe = pd.read_csv(TRAIN_DATA_PATH)
            test_dataframe = pd.read_csv(TEST_DATA_PATH)

            logging.info(
                f"Training dataset shape: {train_dataframe.shape}"
            )
            logging.info(
                f"Test dataset shape: {test_dataframe.shape}"
            )

            validation_checks = [
                self.validate_empty_dataset(train_dataframe),
                self.validate_empty_dataset(test_dataframe),
                self.validate_columns(train_dataframe),
                self.validate_columns(test_dataframe),
                self.validate_missing_values(train_dataframe),
                self.validate_missing_values(test_dataframe),
                self.validate_target_column(train_dataframe),
                self.validate_target_column(test_dataframe),
                self.validate_class_distribution(train_dataframe),
                self.validate_class_distribution(test_dataframe),
                self.validate_duplicates(train_dataframe),
                self.validate_duplicates(test_dataframe),
            ]

            validation_status = all(validation_checks)

            os.makedirs(
                os.path.dirname(
                    self.config.validation_status_file
                ),
                exist_ok=True,
            )

            with open(
                self.config.validation_status_file,
                "w",
                encoding="utf-8",
            ) as file:
                file.write(
                    f"Validation status: {validation_status}"
                )

            if validation_status:
                logging.info(
                    "Data validation completed successfully."
                )
            else:
                logging.error(
                    "Data validation failed."
                )

            return validation_status

        except Exception as error:
            logging.error(
                "An error occurred during data validation."
            )
            raise CustomException(error, sys)


if __name__ == "__main__":
    validation = DataValidation()

    status = validation.initiate_data_validation(
        train_data_path="artifacts/train.csv",
        test_data_path="artifacts/test.csv",
    )

    print(f"Validation status: {status}")