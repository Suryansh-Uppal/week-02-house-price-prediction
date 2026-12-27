from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "reports" / "figures"
RANDOM_STATE = 42

NUMERIC_FEATURES = ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF",
                    "FullBath", "YearBuilt", "YearRemodAdd", "Fireplaces"]
CATEGORICAL_FEATURES = ["Neighborhood", "KitchenQual", "CentralAir"]



def load_data():

    """Read train.csv and return X (features) and y (log of SalePrice)."""
    df = pd.read_csv(DATA_DIR / "train.csv")

    # Remove the 2 outliers from GrLivArea
    outliers = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000)
    df = df[~outliers]

    # Target : log of SalePrice
    y = np.log1p(df["SalePrice"])

    # Input: Shortlisted features
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    return X, y

def main():
    X, y = load_data()
    print(X.shape, y.shape)
    print(X.head())
    print(y.head())

if __name__ == "__main__":
    main()