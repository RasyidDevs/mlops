from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import pandas as pd
from utils.config import Config
from utils.logger import setup_logger
from src.data.data_preprocessor import DataPreprocessor
import uvicorn
from pydantic import Field
logger = setup_logger('api')
from pydantic import BaseModel
from typing import Optional
from src.data.data_loader import DataLoader
from src.models.model import ModelEvaluator
class FeatureInput(BaseModel):
    MSSubClass: int
    MSZoning: str
    LotFrontage: Optional[float]
    LotArea: int
    Street: str
    Alley: Optional[str]
    LotShape: str
    LandContour: str
    Utilities: str
    LotConfig: str
    LandSlope: str
    Condition1: str
    Condition2: str
    BldgType: str
    HouseStyle: str
    OverallQual: int
    OverallCond: int
    YearBuilt: int
    YearRemodAdd: int
    RoofStyle: str
    RoofMatl: str
    Exterior1st: str
    Exterior2nd: str
    MasVnrArea: Optional[float]
    ExterQual: str
    ExterCond: str
    Foundation: str
    BsmtQual: Optional[str]
    BsmtCond: Optional[str]
    BsmtExposure: Optional[str]
    BsmtFinType1: Optional[str]
    BsmtFinSF1: int
    BsmtFinSF2: int
    BsmtUnfSF: int
    TotalBsmtSF: int
    Heating: str
    HeatingQC: str
    CentralAir: str
    Electrical: Optional[str]
    SecondFlrSF: int = Field(..., alias="2ndFlrSF")
    LowQualFinSF: int
    GrLivArea: int
    BsmtFullBath: int
    BsmtHalfBath: int
    FullBath: int
    HalfBath: int
    BedroomAbvGr: int
    KitchenAbvGr: int
    KitchenQual: str
    Functional: str
    Fireplaces: int
    GarageType: Optional[str]
    GarageFinish: Optional[str]
    GarageCars: int
    GarageQual: Optional[str]
    GarageCond: Optional[str]
    PavedDrive: str
    WoodDeckSF: int
    OpenPorchSF: int
    EnclosedPorch: int
    ThirdSsnPorch: int = Field(..., alias="3SsnPorch")
    ScreenPorch: int
    PoolArea: int
    PoolQC: Optional[str]
    Fence: Optional[str]
    MiscFeature: Optional[str]
    MiscVal: int
    MoSold: int
    YrSold: int
    SaleType: str

app = FastAPI(
    title=Config.API_TITLE,
    description=Config.API_DESCRIPTION,
    version=Config.API_VERSION
)

model = ModelEvaluator()
ann_model , xgb_model , rf_model = model.get_all_models()

@app.post("/predict")
async def predict(features:FeatureInput):
    try:
        logger.info("Running on prediction Request")
        data = pd.DataFrame([features.model_dump(by_alias=True)])
        
        data_loader = DataLoader(data)
        logger.info(f"length column {len(data.columns)}")
        if not data_loader.validate_data(data):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid Columns"
            )
        #Preprocessing pipeline
        data_processor = DataPreprocessor(data)
        data = data_processor.run_processing()
        y_pred_xgb = xgb_model.predict(data)
        y_pred_ann = ann_model.predict(data)
        y_pred_rf = rf_model.predict(data)
        logger.info("succesfully predict data")
        return {
            "prediction": {
                "xgb": float(y_pred_xgb[0]) if len(y_pred_xgb) == 1 else y_pred_xgb.tolist(),
                "ann": float(y_pred_ann[0]) if len(y_pred_ann) == 1 else y_pred_ann.tolist(),
                "rf": float(y_pred_rf[0]) if len(y_pred_rf) == 1 else y_pred_rf.tolist()
            }
        }
    except Exception as e:
        logger.error(f"failed to predict data {str(e)}")
        raise

