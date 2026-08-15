
import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging

from src.config.config import (
    RAW_DATA_PATH,
    SOURCE_DATA_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    create_project_directories,
)

@dataclass
class DataIngestionConfig:
    raw_data_path: str = str(RAW_DATA_PATH)
    train_data_path: str = str(TRAIN_DATA_PATH)
    test_data_path: str = str(TEST_DATA_PATH)
    source_data_path: str = str(SOURCE_DATA_PATH)


class DataIngestion:
    def __init__(self):
        self.config = DataIngestionConfig()

    # def initiate_data_ingestion(self):
    #     #create_project_directories()
    #     logging.info("Data ingestion started.")

    def initiate_data_ingestion(self):
        try:
            create_project_directories()

            dataframe = pd.read_csv(
                self.config.source_data_path
            )

            logging.info(
                f"Dataset loaded successfully with shape: "
                f"{dataframe.shape}"
            )

            dataframe.to_csv(
                self.config.raw_data_path,
                index=False,
            )

            logging.info("Raw dataset saved successfully.")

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

            logging.info(
                "Train and test datasets saved successfully."
            )

            return (
                self.config.train_data_path,
                self.config.test_data_path,
            )

        except Exception as error:
            logging.error(
                "An error occurred during data ingestion."
            )
            raise CustomException(error, sys)
            
if __name__ == "__main__":
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()
    print("Data ingestion completed successfully.")
    print(f"Training data saved at: {train_path}")
    print(f"Test data saved at: {test_path}")
            