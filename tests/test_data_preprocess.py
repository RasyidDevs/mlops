import sys
from pathlib import Path
root_path = Path(__file__).parent.parent
sys.path.append(str(root_path))
import pandas as pd
from src.data.data_preprocessor import DataPreprocessor
from src.data.data_loader import DataLoader
from utils.config import Config
from sklearn.model_selection import train_test_split


house = pd.read_csv(Config.DATA_DIR)
_ , data_test = train_test_split(house, test_size=0.2, random_state=Config.RANDOM_STATE)
data_loader = DataLoader(data_test)
X, y = data_loader.run_loader()
data_preprocess = DataPreprocessor(X)
X = data_preprocess.run_processing()
print(len(X.columns))