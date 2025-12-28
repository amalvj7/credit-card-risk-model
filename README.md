# Credit Card Risk Prediction

This repository contains a credit risk modeling project built from scratch using Python and Jupyter Notebook. The goal is to predict the likelihood that a customer will default on a loan / credit product, using historical loan, customer, and bureau-level data.

## Project Structure

- `CREDIT_CARD_RISK_PREDICTION.ipynb` – Main notebook containing EDA, feature engineering, model building, and evaluation.
- `loans.csv` – Loan-level data used as a primary input.
- `customers.csv` – Customer demographic and profile information.
- `bureau_data.csv` – Bureau / credit history data.
- `artifacts/model_data.joblib` – Serialized model and related preprocessing objects.

## Getting Started

### 1. Create and activate a virtual environment (recommended)

```bash
# On Windows (CMD)
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook CREDIT_CARD_RISK_PREDICTION.ipynb
```

Make sure `loans.csv`, `customers.csv`, and `bureau_data.csv` are present in the project root so the notebook can load them.

## Main Techniques Used

- Exploratory Data Analysis (EDA) with pandas, seaborn, and matplotlib
- Data cleaning and preprocessing (handling missing values, duplicates, and inconsistent categories)
- Feature engineering (ratios, delinquency-related features, etc.)
- Feature selection using VIF, Weight of Evidence (WoE), and Information Value (IV)
- Scaling / normalization with `MinMaxScaler`
- Class imbalance handling (RandomUnderSampler, SMOTETomek)
- Model training and tuning:
  - Logistic Regression (with RandomizedSearchCV and Optuna hyperparameter tuning)
  - Random Forest
  - XGBoost
- Model evaluation: classification report, ROC/AUC, KS statistic, Gini coefficient, rank ordering

## Reproducing the Model Artifact

To regenerate `artifacts/model_data.joblib`:

1. Run all cells in `CREDIT_CARD_RISK_PREDICTION.ipynb`.
2. The final cells will train the chosen model and dump the dictionary containing:
   - Trained model
   - Feature list
   - Scaler
   - Columns used for scaling

## Notes

- This repo is designed to be self-contained for educational / portfolio purposes.
- Consider adding a LICENSE file before making the repository public.
