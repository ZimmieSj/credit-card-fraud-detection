import sys
#import pickle
#import numpy as np
import pandas as pd

from src.exception import CustomException
from src.logger import logging

from src.config.config import (
    PREPROCESSOR_PATH,
    FINAL_MODEL_PATH,
    FINAL_THRESHOLD_PATH,
)

from src.utils.utils import load_object

class PredictPipeline:
    
    def __init__(self):
        pass

    def load_artifacts(self):
        """
        Load the preprocessor, final model,
        and optimized threshold.
        """

        logging.info(
            "Loading prediction artifacts."
        )

        try:

            preprocessor = load_object(
                PREPROCESSOR_PATH
            )

            model = load_object(
                FINAL_MODEL_PATH
            )

            with open(
                FINAL_THRESHOLD_PATH,
                "r",
            ) as file:

                threshold = float(
                    file.read().strip()
                )

            logging.info(
                "Prediction artifacts loaded successfully."
            )

            return (
                preprocessor,
                model,
                threshold,
            )

        except Exception as error:

            logging.error(
                "Failed to load prediction artifacts: %s",
                error,
            )

            raise CustomException(
                error,
                sys,
            )

    def predict(
        self,
        input_data,
    ):
        # your existing predict method
        """
        Predict whether a transaction is fraud.
        """

        logging.info(
            "Prediction started."
        )

        try:

            (
                preprocessor,
                model,
                threshold,
            ) = self.load_artifacts()

            transformed_data = (
                preprocessor.transform(
                    input_data
                )
            )

            fraud_probability = (
                model.predict_proba(
                    transformed_data
                )[:, 1]
            )

            prediction = (
                fraud_probability >= threshold
            ).astype(int)

            logging.info(
                "Prediction completed successfully."
            )

            return {
                "prediction": int(
                    prediction[0]
                ),
                "fraud_probability": float(
                    fraud_probability[0]
                ),
                "threshold": threshold,
            }

        except Exception as error:

            raise CustomException(
                error,
                sys,
            )
            
# if __name__ == "__main__":
    
#     pipeline = PredictPipeline()

#     print(
#         "PredictPipeline created successfully."
#     )

# if __name__ == "__main__":
    
#     pipeline = PredictPipeline()

#     data = pd.read_csv(
#         "data/creditcard.csv"
#     )

#     fraud_index = data[
#     data["Class"] == 1
# ].index[0]

#     sample_transaction = (
#         data.drop(
#             columns=["Class"]
#         ).loc[[fraud_index]]
#     )

#     actual_class = int(
#         data.loc[fraud_index, "Class"]
#     )

#     result = pipeline.predict(
#         sample_transaction
#     )

#     print(
#         "Prediction result:"
#     )

#     print(result)

#     print(
#         f"Actual class: {actual_class}"
#     )