from pathlib import Path
import pandas as pd
import joblib
import numpy as np


# Creating the pathway

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"


def main():

    # Loading the model and test.csv file
    model = joblib.load(MODEL_PATH)
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    # predict log price
    log_pred = model.predict(test_df)
    prices = np.expm1(log_pred)

    # Save in Kaggle format
    submission = pd.DataFrame({"Id": test_df["Id"], "SalePrice": prices})
    submission.to_csv(ROOT / "submission.csv", index=False)

    print(f"Saved {len(submission)} predictions to submission.csv")
    print(submission.head())

if __name__ == "__main__":
    main()
