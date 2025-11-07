import pandas as pd
import numpy as np
from utils.logger import setup_logger
from utils.config import Config
import json
import pickle
logger = setup_logger('data preprocessor')

class DataPreprocessor:
    def __init__(self, data: pd.DataFrame):
        self.data = data
        with open(Config.KNOWLEDGE_PREPROCESSING_DIR, "r") as f:
            self.knowledge = json.load(f)
        logger.info("DataPreprocessor initialized")
    def drop_columns(self):
        "Drop unnecessary columns from the dataset if there is one"
        try:
            logger.info("Dropping unnecessary columns")
            columns_to_drop = [col for col in self.data.columns if col not in Config.REQUIRED_COLUMNS + [Config.TARGET_COLUMN]]
            self.data.drop(columns=columns_to_drop, inplace=True)
            logger.info(f"Dropped columns: {columns_to_drop}")
        except Exception as e:
            logger.error(f"Error dropping columns: {e}")
            raise
    def impute_missing(self):
        "Impute missing values in the dataset"
        try:
            logger.info("Imputing missing values")
            for column in self.data.columns:
                if self.data[column].dtype == np.number:
                    median_value = self.knowledge["missing_value"][column]
                    self.data[column].fillna(median_value, inplace=True)
                    logger.info(f"Imputed missing values in numeric column '{column}' with median: {median_value}")
                else:
                    mode_value = self.knowledge["missing_value"][column]
                    self.data[column].fillna(mode_value, inplace=True)
                    logger.info(f"Imputed missing values in categorical column '{column}' with mode: {mode_value}")
        except Exception as e:
            logger.error(f"Error imputing missing values: {e}")
            raise
    def encode(self):
        "Encode categorical variables using One-Hot Encoding"
        try:
            logger.info("Encoding categorical variables")
            categorical_cols = self.knowledge["cat_cols"]
            with open(Config.OHE_PREPROCESSOR_DIR, 'rb') as f:
                ohe_pickle = pickle.load(f)
            encoded = ohe_pickle.transform(self.data[categorical_cols])

            encoded_df = pd.DataFrame(
                encoded,
                columns=ohe_pickle.get_feature_names_out(categorical_cols),
                index=self.data.index
            )
            self.data = pd.concat(
                [self.data.drop(columns=categorical_cols), encoded_df],
                axis=1
            )
            logger.info("Encoding selesai")
            return self.data
        except Exception as e:
            logger.error(f"Error encoding categorical variables: {e}")
            raise
    
    def scaler(self):
        try:
            logger.info("Scalling numerical columns")
            num_cols = self.knowledge["num_cols"]
            with open(Config.SCALER_PREPROCESSOR_DIR, "rb") as f:
                 robust_scaler = pickle.load(f)
            self.data[num_cols] = robust_scaler.transform(self.data[num_cols])
            logger.info("Scalling numerical succeds!")
            return self.data 
        except Exception as e:
            logger.error("Error scaling numerical columns")
            raise
        
    def run_processing(self):
        self.drop_columns()
        self.impute_missing()
        self.encode()
        return self.scaler()
    
    