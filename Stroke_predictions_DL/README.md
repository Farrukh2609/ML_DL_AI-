# Stroke Prediction: Deep Learning vs Classical ML

Predicting stroke from patient health data with a PyTorch MLP, compared against Logistic Regression, Random Forest and XGBoost on a highly imbalanced dataset.

## Dataset

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (Kaggle): 5,110 patients, 10 features (age, gender, hypertension, heart disease, marital status, work type, residence type, average glucose level, BMI, smoking status).

- Positive class (stroke): 249 patients (~4.9%), so the data is heavily imbalanced
- `bmi` has 201 missing values, imputed with the **train-set median**

## Approach

1. One-hot encoding, then a stratified 80 / 10 / 10 train / val / test split
2. Median BMI imputation and `StandardScaler`, fitted on train only (no leakage)
3. **MLP (PyTorch):** 2 hidden layers (64 and 32) with BatchNorm, ReLU and Dropout(0.3)
   - Class-weighted `CrossEntropyLoss` for imbalance
   - Adam, `ReduceLROnPlateau`, early stopping on validation **PR-AUC**
4. Decision threshold chosen on the validation set (highest threshold with recall >= 0.80)
5. Baselines: Logistic Regression, Random Forest, XGBoost, all class-weighted
6. Repeated stratified 5-fold CV (3 repeats) for the classical models

## Results

**Hold-out test set** (511 patients, 25 strokes):

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| MLP (DL) | 0.186 | 0.787 |
| LogReg | 0.237 | 0.805 |
| RandomForest | 0.177 | 0.806 |
| XGBoost | 0.215 | 0.802 |

**5-fold x 3 repeats CV:**

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| LogReg | 0.200 ± 0.028 | 0.837 ± 0.017 |
| RandomForest | 0.184 ± 0.025 | 0.835 ± 0.017 |
| XGBoost | 0.196 ± 0.030 | 0.823 ± 0.014 |

MLP at the chosen threshold (0.684): precision 0.174, recall 0.480, F1 0.255.

**Takeaways**

- On this small tabular dataset the deep model does not beat simple baselines; Logistic Regression is on par or better.
- The test set has only 25 positives, so test metrics are noisy. The CV numbers are more reliable.
- The threshold was tuned for recall >= 0.80 on validation, but test recall is 0.48, which shows how unstable threshold selection is with so few positives.

## Project structure

```
.
├── data/
│   └── healthcare-dataset-stroke-data.csv
├── models/
│   └── best_model.pt              # best MLP weights (state_dict)
├── notebooks/
│   └── stroke_prediction.ipynb    # full pipeline
├── results/
│   ├── comparison.csv
│   ├── cv_comparison.csv
│   └── results_mlp.json
├── requirements.txt
└── README.md
```

## Run it

```bash
git clone <your-repo-url>
cd stroke-prediction-dl
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/stroke_prediction.ipynb
```

The notebook uses relative paths, so run it from inside `notebooks/`.

## Disclaimer

This is an educational project, not a medical device. It must not be used for clinical decisions.
