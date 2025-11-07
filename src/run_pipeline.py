import os
import sys
from pathlib import Path
root_path = Path(__file__).parent.parent  # src/ → root/
sys.path.insert(0, str(root_path))
from utils.logger import setup_logger
src_path = str(Path(__file__).parent.parent)
sys.path.append(src_path)

from utils.config import Config
import mlflow
from src.data.data_loader import  DataLoader
from src.data.data_preprocessor import DataPreprocessor
from src.models.model import ModelEvaluator
from sklearn.model_selection import train_test_split
import pandas as pd
logger = setup_logger("Running Pipeline")

def setup_mlflow():
    """Setup MLflow tracking"""
    try:
        # Set MLflow tracking URI
        tracking_uri = Config.MLFLOW_TRACKING_URI
        mlflow.set_tracking_uri(tracking_uri)
        experiment_name = Config.MLFLOW_EXPERIMENT_NAME
        # Create or get experiment
        try:
            experiment_id = mlflow.create_experiment(experiment_name)
        except:
            experiment_id = mlflow.get_experiment_by_name(experiment_name).experiment_id
        
        mlflow.set_experiment(experiment_name)
        logger.info("MLflow setup completed successfully")
        return experiment_name
    except Exception as e:
        logger.error(f"Error setting up MLflow: {str(e)}")
        raise 
    
def run_preprocessing():
    logger.info("Starting pipeline execution")
    #Load data
    logger.info("Step 1: loading data")
    house = pd.read_csv(Config.DATA_DIR)
    _ , data_test = train_test_split(house, test_size=0.2, random_state=Config.RANDOM_STATE)
    data_loader = DataLoader(data_test)
    X , y = data_loader.run_loader()

    # Log data info

    mlflow.log_param("Feature_shape", str(X.shape))
    mlflow.log_param("Feature_columns", str(list(X.columns)))

    #Preprocessing
    logger.info("Step 2: Preprocessing Data")
    data_preprocessing = DataPreprocessor(X)
    X = data_preprocessing.run_processing()
    return X, y

def run_pipeline():
    """
    run the complete pipeline preprocessing -> prediction -> evaluation -> mlflow registration
    """
    try:
        X, y = run_preprocessing()
        #Prediction and Evaluation
        logger.info("Step 3: Predict and Evaluation")
        model_evaluator = ModelEvaluator()
        ann_model , xgb_model , rf_model = model_evaluator.get_all_models()
        list_model = {
            "ANN": ann_model,
            "XGB": xgb_model,
            "RF": rf_model
        }
        param_dict = model_evaluator.model_getparams(list_model)
        experiment_name = setup_mlflow()

        for model_name, model_info in param_dict.items():
            with mlflow.start_run(run_name=model_name, nested=True):
                # Log params
                mlflow.log_params(model_info["params"])
                model = model_info["model"]
                y_pred = model.predict(X)
                metrics = model_evaluator.calculate_metrics(y, y_pred)
                mlflow.log_metrics(metrics)
                # Log model
                if model_name == "ANN":
                    mlflow.keras.log_model(model, artifact_path=model_name,
                                        registered_model_name=f"house_predicted_{model_name}")
                else:
                    mlflow.sklearn.log_model(model, artifact_path=model_name,
                                            registered_model_name=f"house_predicted_{model_name}")          
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        raise

if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    mlflow_db = Path("mlflow.db")
    if mlflow_db.exists():
        mlflow_db.unlink()
        logger.info("Deleted existing MLflow database")
    
    # Run pipeline
    run_pipeline()