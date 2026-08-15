
import sys

from src.exception import CustomException
from src.logger import logging


try:
    result = 10 / 0

except Exception as error:
    logging.error("An error occurred while testing the custom exception.")
    raise CustomException(error, sys)