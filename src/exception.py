
import sys


def error_message_detail(error: Exception, error_detail: sys) -> str:
    _, _, exc_tb = error_detail.exc_info()

    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno

    return (
        f"Error occurred in Python script: {file_name}, "
        f"line number: {line_number}, "
        f"error message: {str(error)}"
    )


class CustomException(Exception):
    def __init__(self, error_message: Exception, error_detail: sys):
        super().__init__(str(error_message))

        self.error_message = error_message_detail(
            error=error_message,
            error_detail=error_detail,
        )

    def __str__(self) -> str:
        return self.error_message