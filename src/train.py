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
import matplotlib.pyplot as plt
import joblib

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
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

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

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

    # 2) Linear Regression model, 3) Ridge with same processing

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=10)": Ridge(alpha=10)
    }

    fitted = {}

    for name, model in models.items():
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



    # ---------- Residual plot for the best model ----------

    res_df = pd.DataFrame(results)
    best_name = (res_df[res_df["model"] != "Median baseline"]
                 .sort_values("rmse_log").iloc[0]["model"])
    best_pipe = fitted[best_name]

    val_pred = best_pipe.predict(X_val)
    residuals = y_val - val_pred

    plt.figure(figsize=(8, 5))
    plt.scatter(val_pred, residuals, alpha=0.5)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted log(SalePrice)")
    plt.ylabel("Residual (actual - predicted)")
    plt.title(f"Residuals on validation set: {best_name}")
    plt.savefig(FIG_DIR / "07_residuals.png", bbox_inches="tight")
    plt.close()

    # ---------- Top 10 coefficients (from Ridge: more stable) ----------
    
    ridge_pipe = fitted["Ridge(alpha=10)"]
    names = ridge_pipe.named_steps["prep"].get_feature_names_out()
    coefs = ridge_pipe.named_steps["model"].coef_

    coef_df = pd.DataFrame({"feature": names, "coef": coefs})
    coef_df["effect_%"] = (np.exp(coef_df["coef"]) - 1) * 100
    top10 = coef_df.reindex(coef_df["coef"].abs().sort_values(ascending=False).index).head(10)
    print("\nTop 10 features by effect on price:")
    print(top10.round(3).to_string(index=False))

    plt.figure(figsize=(8, 5))
    top10.sort_values("coef").plot(kind="barh", x="feature", y="effect_%", legend=False, color="steelblue")
    plt.xlabel("Approx. effect on price (%)")
    plt.title("Top 10 features (Ridge)")
    plt.savefig(FIG_DIR / "08_top_coefficients.png", bbox_inches="tight")
    plt.close()

    print(f"\nFigures saved to {FIG_DIR}")

    # Final model

    final_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("models", LinearRegression() if best_name == "LinearRegression" else Ridge(alpha=10)),
    ])

    final_pipe.fit(X,y)

    # saved the trained pipeline
    
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final_pipe, MODEL_DIR / "house_price_model.joblib")
    print(f"Model saved to {MODEL_DIR/ 'house_price_model.joblib'}")

    # ---------- Predicted vs Actual (for README / LinkedIn) ----------
    actual = np.expm1(y_val)        # convert log prices back to real $
    predicted = np.expm1(val_pred)
    best_rmse = res_df.loc[res_df["model"] == best_name, "rmse_log"].iloc[0]
    best_r2 = res_df.loc[res_df["model"] == best_name, "r2"].iloc[0]

    plt.figure(figsize=(7, 7))
    plt.scatter(actual, predicted, alpha=0.5, edgecolor="k")
    lims = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlabel("Actual Sale Price ($)")
    plt.ylabel("Predicted Sale Price ($)")
    plt.title(f"House Prices: Predicted vs Actual\n{best_name} | RMSE (log) {best_rmse:.3f} | R² {best_r2:.3f}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(FIG_DIR / "09_predicted_vs_actual.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()