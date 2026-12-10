# ML Practice Notebooks

Hands-on notebooks on regression, classification and clustering with scikit-learn and statsmodels, from real datasets to small synthetic examples.

## Projects

| Folder | Task | Dataset | Methods |
|---|---|---|---|
| [`california-housing-regression`](california-housing-regression) | Regression | California Housing (20,640 districts) | Missing-value imputation, dummies, outlier filtering by quantile, log transform, VIF, scaling, Linear Regression |
| [`insurance-linear-regression`](insurance-linear-regression) | Regression | Medical Cost / Insurance (1,338 rows) | EDA, quantile-based outlier removal, log transform of `charges`, dummies, VIF check |
| [`ames-house-price-ridge`](ames-house-price-ridge) | Regression (Kaggle-style) | Ames Housing (1,460 train / 1,459 test rows, 79 features) | Median / "none" imputation, one-hot encoding, train/test column alignment, `log1p` target, Ridge (alpha=10), submission file |
| [`synthetic-examples`](synthetic-examples) | Regression, classification, clustering | Generated in code | OLS (statsmodels) + LinearRegression, Logistic Regression for churn, K-Means -> classifier -> regressor pipeline |

## Project structure

```
.
├── california-housing-regression/
│   ├── california_housing_regression.ipynb
│   └── data/housing.csv
├── insurance-linear-regression/
│   ├── insurance_linear_regression.ipynb
│   └── data/insurance.csv
├── ames-house-price-ridge/
│   ├── ames_house_price_ridge.ipynb
│   ├── my_submission.csv
│   └── data/ (train.csv, test.csv, sample_submission.csv, data_description.txt)
├── synthetic-examples/
│   ├── linear_regression_house_price.ipynb
│   ├── logistic_regression_churn.ipynb
│   └── kmeans_logistic_linear_pipeline.ipynb
├── requirements.txt
└── README.md
```

## Run it

```bash
git clone <your-repo-url>
cd ml-practice-notebooks
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Open a notebook from its own folder; data paths are relative (`data/...`). The synthetic examples need no data files.

## Data sources

- California Housing: 1990 US census data, available on [Kaggle](https://www.kaggle.com/datasets/camnugent/california-housing-prices)
- Insurance: [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) on Kaggle
- Ames Housing: [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) on Kaggle (original data by Dean De Cock)

Datasets belong to their respective owners and are included here for educational use only.
