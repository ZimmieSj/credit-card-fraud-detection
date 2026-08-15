import logging
import sys

from src.components.data_transformation import DataTransformation
from src.components.model_comparison import ModelComparison
from src.exception import CustomException
from src.utils.utils import save_object

from src.components.xgboost_tuner import (
    XGBoostTuner,
)


from src.config.config import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
)

from src.config.config import (
    FINAL_MODEL_PATH,
)

from src.components.threshold_optimizer import (
    ThresholdOptimizer,
)

from src.components.shap_explainer import (
    SHAPExplainer,
)


class TrainPipeline:
    """Orchestrate data transformation and model comparison."""

    def run_training_pipeline(self) -> dict:
        """Run the model training workflow."""

        try:
            logging.info("Training pipeline started.")

            data_transformation = DataTransformation()
            
            train_array, test_array, preprocessor_path = (
                data_transformation.initiate_data_transformation(
                    train_data_path=str(TRAIN_DATA_PATH),
                    test_data_path=str(TEST_DATA_PATH),
                )
            )


            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]
            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            logging.info(
                "Training features shape: %s",
                X_train.shape,
            )

            logging.info(
                "Testing features shape: %s",
                X_test.shape,
            )

            model_comparison = ModelComparison()

            comparison_results = model_comparison.compare_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
            )
            
            # Tune XGBoost
            xgboost_tuner = XGBoostTuner()

            xgboost_results = xgboost_tuner.run_tuning(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
            )
            
            save_object(
                file_path=FINAL_MODEL_PATH,
                object_to_save=xgboost_results["model"],
            )

            logging.info(
            "Final model saved successfully."
            )
     
            threshold_optimizer = ThresholdOptimizer(
                minimum_precision=0.80,
                cv_folds=3,
            )

            threshold_results = (
                threshold_optimizer.run_optimization(
                    model=xgboost_results["model"],
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
            )
                ) 
            
            shap_explainer = SHAPExplainer()
            shap_results = (
                shap_explainer.run_explainer(
                    model=xgboost_results["model"],
                    X_train=X_train,
                    )
            )
            
            logging.info(
            "Training pipeline completed successfully."
                        )

            return {
                "baseline_results": comparison_results,
                "xgboost_results": xgboost_results,
                "threshold_results": threshold_results,
                "preprocessor_path": preprocessor_path,
                 "shap_results": shap_results,
            }

        except Exception as error:
            logging.error(
                "Training pipeline failed: %s",
                error,
            )

            raise CustomException(error, sys)
if __name__ == "__main__":
    
    train_pipeline = TrainPipeline()

    train_pipeline.run_training_pipeline()

    print("Training pipeline completed successfully.")