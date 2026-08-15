import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.exception import CustomException
from src.logger import logging
from src.utils.utils import save_object
import pickle
from src.config.config import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    PREPROCESSOR_PATH,
    FEATURE_NAMES_PATH,
)

@dataclass
class DataTransformationConfig:
    preprocessor_file_path: str = os.path.join(
       PREPROCESSOR_PATH,
    )


class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

    def get_data_transformer_object(self) -> ColumnTransformer:
        """
        Create and return the preprocessing object.
        """

        try:
            logging.info(
                "Creating the data transformation object."
            )

            numerical_columns_to_scale = [
                "Amount",
            ]

            amount_pipeline = Pipeline(
                steps=[
                    (
                        "robust_scaler",
                        RobustScaler(),
                    ),
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "amount_pipeline",
                        amount_pipeline,
                        numerical_columns_to_scale,
                    ),
                ],
                remainder="passthrough",
            )

            logging.info(
                "Data transformation object created successfully."
            )

            return preprocessor

        except Exception as error:
            logging.error(
                "An error occurred while creating the preprocessor."
            )
            raise CustomException(error, sys)

    def initiate_data_transformation(
        self,
        train_data_path: str,
        test_data_path: str,
    ):
        """
        Transform the training and testing data.
        """

        logging.info(
            "Data transformation started."
        )

        try:
            train_dataframe = pd.read_csv(
                train_data_path
            )
            test_dataframe = pd.read_csv(
                test_data_path
            )

            logging.info(
                f"Training data loaded with shape: "
                f"{train_dataframe.shape}"
            )
            logging.info(
                f"Testing data loaded with shape: "
                f"{test_dataframe.shape}"
            )

            target_column = "Class"

            train_input_features = train_dataframe.drop(
                columns=[target_column]
            )
            train_target = train_dataframe[
                target_column
            ]

            test_input_features = test_dataframe.drop(
                columns=[target_column]
            )
            test_target = test_dataframe[
                target_column
            ]

            logging.info(
                "Input features and target columns separated."
            )

            preprocessor = (
                self.get_data_transformer_object()
            )

            train_input_transformed = (
                preprocessor.fit_transform(
                    train_input_features
                )
            )
            
            feature_names = (
                preprocessor.get_feature_names_out()
            )

            with open(
                FEATURE_NAMES_PATH,
                "wb",
            ) as file:
                pickle.dump(
                    feature_names,
                    file,
                )

            test_input_transformed = (
                preprocessor.transform(
                    test_input_features
                )
            )

            logging.info(
                "Training and testing data transformed."
            )

            train_array = np.c_[
                train_input_transformed,
                np.array(train_target),
            ]

            test_array = np.c_[
                test_input_transformed,
                np.array(test_target),
            ]

            save_object(
                file_path=self.config.preprocessor_file_path,
                object_to_save=preprocessor,
            )

            logging.info(
                "Preprocessor saved successfully."
            )

            return (
                train_array,
                test_array,
                self.config.preprocessor_file_path,
            )

        except Exception as error:
            logging.error(
                "An error occurred during data transformation."
            )
            raise CustomException(error, sys)


if __name__ == "__main__":
    transformation = DataTransformation()

    train_array, test_array, preprocessor_path = (
        transformation.initiate_data_transformation(
            train_data_path= TRAIN_DATA_PATH,
            test_data_path= TEST_DATA_PATH,
        )
    )

    print("Data transformation completed successfully.")
    print(f"Training array shape: {train_array.shape}")
    print(f"Testing array shape: {test_array.shape}")
    print(f"Preprocessor saved at: {preprocessor_path}")