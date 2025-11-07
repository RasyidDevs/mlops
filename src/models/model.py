from sklearn.metrics import r2_score , mean_squared_error, mean_absolute_error, root_mean_squared_error
import pandas as pd
import numpy as np
from utils.logger import setup_logger
from typing import Dict, Any, List, Tuple
from utils.config import Config
from tensorflow.keras.models import load_model
import pickle
logger = setup_logger("Validation")

class ModelEvaluator:
      def get_all_models(self):
          try:
            logger.info("Get all models..")
            ann_model = load_model(Config.ANN_MODEL_DIR)
            with open(Config.XGB_MODEL_DIR, "rb") as f:
                xgb_model = pickle.load(f)
            with open(Config.RF_MODEL_DIR, "rb") as f:
                rf_model = pickle.load(f)
            logger.info("get all models successful")
            return ann_model , xgb_model, rf_model
          except Exception as e:
              logger.error("Failed to get all models")
              raise
          
     
      
      def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
          try: 
            logger.info("calculating metrics")
            metrics = {
                "r2_score":r2_score(y_true,y_pred),
                "mean_squared_error":mean_squared_error(y_true,y_pred),
                "mean_absolute_error":mean_absolute_error(y_true,y_pred),
                "root_mean_squared_error": root_mean_squared_error(y_true,y_pred)
            }
            logger.info("success calculating metrics")
            return metrics
          except Exception as e:
              logger.error(f"error calculating metrics")
              raise
          
      def model_getparams(self, list_model: list):
          """
          Return dictionary of params for each model
          list_model: dict, format {"ANN": ann_model, "RF": rf_model}
          """
          params_dict = {}
          for name, model in list_model.items():
             if hasattr(model, "get_params"):  # sklearn / xgboost
                params_dict[name] = {
                    "model": model,
                    "params": {k: v for k, v in model.get_params().items()}
                }
             elif hasattr(model, "count_params"):  
                  ann_struct = self.get_ann_structure(model)
                  flat_ann = {}
                  for layer_name, layer_info in ann_struct.items():
                      for k, v in layer_info.items():
                           flat_ann[f"{layer_name}_{k}"] = v
                  params_dict[name] = {
                      "model" : model,
                      "params" : flat_ann
                  }
          return params_dict
      def get_ann_structure(self, ann_model):
          """
          Return ANN structure as a dict:
          {
              "layer_1": {"type": "Dense", "units": 32, "activation": "relu"},
              "layer_2": {"type": "Dense", "units": 1, "activation": "linear"}
          }
          """
          structure = {}
          for i, layer in enumerate(ann_model.layers, 1):
              layer_info = {
                  "type": layer.__class__.__name__,
              }
              if hasattr(layer, "units"):
                  layer_info["units"] = layer.units
              if hasattr(layer, "activation"):
                  layer_info["activation"] = layer.activation.__name__
              structure[f"layer_{i}"] = layer_info
          return structure

