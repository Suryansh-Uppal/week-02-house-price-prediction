# House Price Prediction: EDA + Regression

Predicting house sale prices in Ames, Iowa (USA) from property features, and explaining **what drives the price**.

**Week 2 of my 12-week hands-on AI project series** (#84DaysOfAI)

---

## Problem

A real-estate agency wants consistent, data-driven price estimates instead of relying on gut feel.
Using **1,460 home sales (2006–2010)** from the Kaggle *House Prices: Advanced Regression Techniques* dataset, I:

1. Explored which features drive sale price (EDA)
2. Built regression models to predict price
3. Compared them against a simple baseline and interpreted the results

**Data:** [Kaggle: House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data): 79 features, target = `SalePrice` (USD)

---

## Results

| Model | RMSE (log price) | R² |
|---|---|---|
| Median baseline | 0.4117 | -0.005 |
| **Linear Regression** | **0.1456** | **0.874** |
| Ridge (α = 10) | 0.1461 | 0.873 |

- Both models cut the baseline error by **~65%**. Predictions are typically within **±15%** of the actual price.
- The models explain **~87%** of the variation in house prices.
- Ridge gave no extra gain because near-duplicate features were already removed during EDA.

Scores are on a held-out 20% validation set. RMSE on log price measures *relative* error, the same metric Kaggle uses.

---

## Key EDA findings

**1. Sale price is right-skewed**, so I modelled `log(SalePrice)`.

![Target distribution](reports/figures/01_target.png)

**2. Most "missing" values aren't missing.** In `PoolQC`, `Alley`, `Fence`, the garage and basement columns, NaN means *the house doesn't have one*. I filled these with `"None"` (text) or `0` (area). Only 3 columns were truly missing; a median / most-frequent imputer handles those.

![Missing values](reports/figures/02_missing.png)

**3. Quality and size matter most.** `OverallQual` (r ≈ 0.79) and `GrLivArea` (r ≈ 0.71) correlate most strongly with price. Several features were near-duplicates (`GarageCars`–`GarageArea` r ≈ 0.88), so I kept only one of each pair.

![Correlation heatmap](reports/figures/03_corr_heatmap.png)

**4. Two outliers removed.** Two very large houses (> 4,000 sq ft) sold far below trend. Both were *partial* (unfinished) sales, so I removed them as unrepresentative.

![Outliers](reports/figures/04_grlivarea_outlier.png)

**5. Location matters.** Median price varies more than 3× between neighbourhoods.

![Neighbourhood prices](reports/figures/06_neighborhood.png)

---

## What drives the price (model coefficients)

![Top coefficients](reports/figures/08_top_coefficients.png)

- **Size and quality drive price most.** +1 standard deviation in living area (~500 sq ft) adds **~14%**, and in overall quality **~9%**.
- **Location still matters after size and quality.** For a comparable house, Crawford sells **~11% higher** and Meadow Village **~10% lower**.
- **Raw prices ≠ model effects.** Northridge Heights is the most expensive area in raw prices, but most of that comes from its houses being larger and newer, not from the location itself.

**Residuals:** Errors are randomly scattered around zero with no funnel shape, so the model performs consistently across price levels. A few houses, mostly at the cheaper end, sold for much less than predicted (the worst at about half the predicted price). These are likely abnormal sales or houses in poor condition, which my 11 features don't capture.

![Residuals](reports/figures/07_residuals.png)
---

## 📈 Predicted vs Actual Prices

Each dot is a house from the validation set. The red dashed line shows a perfect prediction, so the closer the dots are to it, the better the model. Most houses sit close to the line, which means the model predicts prices well. The spread grows slightly for very expensive houses, which are harder to predict.

![Predicted vs Actual](reports/figures/09_predicted_vs_actual.png)
---

## Features used

| Type | Features |
|---|---|
| Numeric (8) | OverallQual, GrLivArea, GarageCars, TotalBsmtSF, FullBath, YearBuilt, YearRemodAdd, Fireplaces |
| Categorical (3) | Neighborhood, KitchenQual, CentralAir |

Preprocessing runs in a scikit-learn `Pipeline` (median/most-frequent imputation → scaling → one-hot encoding), fitted on training data only to avoid data leakage.

---

## How to run

```bash
# 1. Clone and set up
git clone git@github.com:Suryansh-Uppal/week-02-house-prices.git
cd week-02-house-prices
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash); on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Download train.csv and test.csv from Kaggle into data/

# 3. Train, compare models, save figures + model
python src/train.py

# 4. Predict on test.csv -> submission.csv
python src/predict.py
```

---

## Project structure

```
week-02-house-prices/
├── data/                  # Kaggle data (not in repo)
├── notebooks/
│   └── 01_eda.ipynb       # exploratory data analysis
├── src/
│   ├── train.py           # load, preprocess, train, evaluate, save model
│   └── predict.py         # load saved model, predict test set
├── models/                # saved pipeline (not in repo)
├── reports/figures/       # all plots
├── requirements.txt
└── README.md
```

---

## Limitations and next steps

- Only 11 of 79 features used. Adding more (with feature engineering, e.g. total square footage) may improve accuracy.
- Linear models assume straight-line effects. Tree-based models (Random Forest, Gradient Boosting) could capture interactions.
- A single 80/20 split; **5-fold cross-validation** would give a more reliable score.

---

## Tech stack

Python 3.11 · pandas · NumPy · scikit-learn · Matplotlib · seaborn · joblib