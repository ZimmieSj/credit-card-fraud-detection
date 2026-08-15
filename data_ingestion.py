
import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join("artifacts", "raw.csv")
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")
    source_data_path: str = os.path.join("data", "creditcard.csv")


class DataIngestion:
    def __init__(self):
        self.config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Data ingestion started.")

        try:
            dataframe = pd.read_csv(self.config.source_data_path)

            logging.info(
                f"Dataset loaded successfully with shape: {dataframe.shape}"
            )

            os.makedirs(
                os.path.dirname(self.config.raw_data_path),
                exist_ok=True,
            )

            dataframe.to_csv(
                self.config.raw_data_path,
                index=False,
            )

            logging.info("Raw dataset saved in the artifacts folder.")

            train_data, test_data = train_test_split(
                dataframe,
                test_size=0.20,
                random_state=42,
                stratify=dataframe["Class"],
            )

            train_data.to_csv(
                self.config.train_data_path,
                index=False,
            )

            test_data.to_csv(
                self.config.test_data_path,
                index=False,
            )

            logging.info("Training and test datasets saved successfully.")

            return (
                self.config.train_data_path,
                self.config.test_data_path,
            )

        except Exception as error:
            logging.error("An error occurred during data ingestion.")
            raise CustomException(error, sys)


if __name__ == "__main__":
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()

    print("Data ingestion completed successfully.")
    print(f"Training data saved at: {train_path}")
    print(f"Test data saved at: {test_path}")