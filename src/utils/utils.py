
import os
import sys

import joblib

from src.exception import CustomException
from src.logger import logging


def save_object(file_path: str, object_to_save) -> None:
    """
    Save a Python object using joblib.
    """

    try:
        directory_path = os.path.dirname(file_path)

        os.makedirs(directory_path, exist_ok=True)

        joblib.dump(object_to_save, file_path)

        logging.info(
            f"Object saved successfully at {file_path}"
        )

    except Exception as error:
        raise CustomException(error, sys)
    
    import os
import sys

import joblib

from src.exception import CustomException
from src.logger import logging


def save_object(file_path: str, object_to_save) -> None:
    try:
        directory_path = os.path.dirname(file_path)

        if directory_path:
            os.makedirs(directory_path, exist_ok=True)

        joblib.dump(object_to_save, file_path)

        logging.info(f"Object saved successfully at: {file_path}")

    except Exception as error:
        raise CustomException(error, sys)


def load_object(file_path: str):
    try:
        logging.info(f"Loading object from: {file_path}")

        return joblib.load(file_path)

    except Exception as error:
        raise CustomException(error, sys)