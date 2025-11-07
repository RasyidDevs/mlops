import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from utils.logger  import setup_logger
from utils.config import Config
logger = setup_logger('data loader')
class DataLoader:
    "Data loading utilities"
    def __init__(self, data:pd.DataFrame):
        self.data = data
        logger.info(f"Initialized Dataloader")

    def validate_data(self, data):
        """Validate data for correct structure"""
        try:
            logger.info("Validating data")
            required_columns = Config.REQUIRED_COLUMNS.copy()  

            if "SalePrice" not in data.columns and "SalePrice" in required_columns:
                required_columns.remove("SalePrice")

            missing_columns = [col for col in required_columns if col not in data.columns]
            if missing_columns:
                logger.error(f"Missing columns: {missing_columns}")
                return False

            return True

        except Exception as e:
            logger.error(f"Error during data validation: {e}")
            return False

        except Exception as e:
            logger.error(f"Error during data validation: {e}")
            False

            
    def split_features_target(self, data:pd.DataFrame):
        "Split data into features and target"
        try:
            target_column = Config.TARGET_COLUMN
            logger.info(f"Splitting data into features and target '{target_column}'")
            X = data.drop(columns=[target_column])
            y = data[target_column]
            logger.info(f"Data split successfully Feature Shape: {X.shape}, Target Shape: {y.shape}")
            return X, y
        except Exception as e:
            logger.error(f"Error splitting features and target: {e}")
            raise
        
    def run_loader(self) -> Tuple[pd.DataFrame, pd.Series]:
        if not self.validate_data(self.data):
            raise ValueError("Data validation failed")
        X, y = self.split_features_target(self.data)
        return X, y
