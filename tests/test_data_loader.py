import sys
from pathlib import Path
root_path = Path(__file__).parent.parent
sys.path.append(str(root_path))
import pandas as pd
from src.data.data_loader import DataLoader
from sklearn.model_selection import train_test_split
from utils.config import Config

house = pd.read_csv(Config.DATA_DIR)
_ , data_test = train_test_split(house, test_size=0.2, random_state=Config.RANDOM_STATE)
data_loader = DataLoader(data_test)
X, y = data_loader.run_loader()
print(X)
print(y)