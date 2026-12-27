from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge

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

def rmse(y_pred, y_test):
    return np.sqrt(mean_squared_error(y_test, y_pred))

def main():
    X, y = load_data()

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    print("Train:", X_train.shape, "Validation:", X_val.shape)

    results = []

    # 1) Baseline: always predict the median of the TRAINING prices
    baseline_pred = np.full(len(y_val), y_train.median())
    results.append({
        "model": "Median baseline",
        "rmse_log": rmse(y_val, baseline_pred),
        "r2": r2_score(y_val, baseline_pred)
    })

    print(pd.DataFrame(results).round(4))

    # 2) Linear Regression model, 3) Ridge with same processing

    model = {
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=10)": Ridge(alpha=10)
    }

    fitted = {}

    for name, model in model.items():
        pipe = Pipeline([
            ("prep", build_preprocessor()),
            ("model", model),
        ])
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)

        results.append({
            "model": name,
            "rmse_log": rmse(y_val, val_pred),
            "r2": r2_score(y_val, val_pred),
        })
        fitted[name] = pipe

    print(pd.DataFrame(results).sort_values("rmse_log").round(4))


    # prep = build_preprocessor()
    # X_ready = prep.fit_transform(X)
    # print(X_ready.shape)
    # print(prep.get_feature_names_out()[:12])

if __name__ == "__main__":
    main()