from pathlib import Path
class Config:
    BASE_DIR = Path(__file__).resolve().parent.parent
    ARTIFACTS_DIR = BASE_DIR / "artifacts"
    DATA_DIR = ARTIFACTS_DIR / "house.csv"
    SRC_DIR = BASE_DIR / "src"

    #Models and Preprocessing objects
    MODELS_DIR = ARTIFACTS_DIR / "models"
    TRADITIONAL_DIR = MODELS_DIR / "traditional_model"
    DEEPLEARNING_DIR = MODELS_DIR / "deeplearning_model"

    XGB_MODEL_DIR = TRADITIONAL_DIR / "xgb.pkl"
    RF_MODEL_DIR = TRADITIONAL_DIR / "rf.pkl"
    ANN_MODEL_DIR = DEEPLEARNING_DIR / "ann.h5"

    PREPROCESSED_TRAIN_OBJECT = MODELS_DIR / "preprocessing"
    OHE_PREPROCESSOR_DIR = PREPROCESSED_TRAIN_OBJECT / "ohe.pkl"
    SCALER_PREPROCESSOR_DIR = PREPROCESSED_TRAIN_OBJECT / "scaler.pkl"
    

    # Modelling
    RANDOM_STATE = 42

    # Columns:
    REQUIRED_COLUMNS = ['MSSubClass', 'MSZoning', 'LotFrontage', 'LotArea', 'Street', 'Alley', 'LotShape', 'LandContour', 'Utilities', 'LotConfig', 'LandSlope', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle', 'OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd', 'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrArea', 'ExterQual', 'ExterCond', 'Foundation', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'Heating', 'HeatingQC', 'CentralAir', 'Electrical', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'KitchenQual', 'Functional', 'Fireplaces', 'GarageType', 'GarageFinish', 'GarageCars', 'GarageQual', 'GarageCond', 'PavedDrive', 'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'PoolArea', 'PoolQC', 'Fence', 'MiscFeature', 'MiscVal', 'MoSold', 'YrSold', 'SaleType', 'SalePrice']
    TARGET_COLUMN = 'SalePrice'

    # Articats 
    KNOWLEDGE_PREPROCESSING_DIR = ARTIFACTS_DIR / "preprocessing_knowledge.json"

    # MLFLOW
    MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
    MLFLOW_EXPERIMENT_NAME= "house_price_prediction"

    #API 
    API_TITLE = "House Price Prediction API"
    API_DESCRIPTION = "API for predicting house prices using the Boston Housing Dataset"
    API_VERSION = "1.0.0"
    HOST = "0.0.0.0"
    PORT = 8000
    