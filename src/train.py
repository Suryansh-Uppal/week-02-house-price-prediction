from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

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

def build_preprocessor():
    """Fill missing values scale numbers, one hot encoder category"""
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    Categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", numeric_steps, NUMERIC_FEATURES),
        ("cat", Categorical_steps, CATEGORICAL_FEATURES)
    ])

def main():
    X, y = load_data()
    prep = build_preprocessor()
    X_ready = prep.fit_transform(X)
    print(X_ready.shape)
    print(prep.get_feature_names_out()[:12])

if __name__ == "__main__":
    main()