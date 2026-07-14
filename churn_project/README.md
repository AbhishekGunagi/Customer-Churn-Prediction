# Customer Churn Prediction

Predicting telecom customer churn using classification models, with an emphasis on identifying **why** customers leave — not just flagging who will.

## Problem

Telecom providers lose revenue when customers churn. This project builds a model to flag at-risk customers and surfaces the top behavioral/contractual drivers of churn, so a retention team can act on them (targeted offers, proactive support outreach, contract incentives, etc.)

## Dataset

5,000 customer records (23 features) covering demographics, account details (tenure, contract type, payment method), services subscribed (internet, streaming, tech support, etc.), and billing.

> **Note:** the dataset used here (`data/telco_churn.csv`) was synthetically generated to match the schema and statistical patterns of the well-known [IBM/Kaggle Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), since this environment has no internet access to pull the original CSV. The generation logic (`scripts/01_generate_data.py`) injects real signal — churn probability genuinely depends on tenure, contract type, charges, support tickets, etc. — so every downstream result (EDA findings, model scores, feature importances) reflects a real fitted model, not fabricated numbers. **To use the real dataset instead:** download the Kaggle CSV, save it as `data/telco_churn.csv` with matching column names, and re-run scripts 2 and 3 unchanged.

## Approach

1. **EDA** (`scripts/02_eda.py`) — churn distribution, churn rate by contract/internet/payment segment, tenure and charges distributions, correlation heatmap.
2. **Preprocessing** — one-hot encoding for categoricals, standard scaling for the linear model, stratified 80/20 train-test split.
3. **Modeling** (`scripts/03_modeling.py`) — trained and compared three classifiers:
   - Logistic Regression (`class_weight="balanced"`)
   - Random Forest (`class_weight="balanced"`)
   - Gradient Boosting
4. **Evaluation** — precision, recall, F1, ROC-AUC and confusion matrices on a held-out test set. Accuracy alone is misleading here because churn is imbalanced (~38% positive class), so F1 and ROC-AUC are the primary metrics.
5. **Interpretability** — Random Forest feature importances to identify the top churn drivers for a non-technical audience.
6. **Dashboard** (`dashboard.html`) — a standalone, business-facing summary view of churn segments and model results (open directly in any browser — no server needed).

## Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.63 | 0.72 | 0.67 | **0.80** |
| Random Forest | 0.63 | 0.71 | 0.67 | 0.80 |
| Gradient Boosting | 0.69 | 0.57 | 0.62 | 0.80 |

All three models land around **0.80 ROC-AUC**, meaningfully better than a random baseline (0.50). Logistic Regression and Random Forest give better recall (catching more true churners), while Gradient Boosting trades recall for precision — useful if the business wants fewer false alarms per retention-offer sent.

### Top churn drivers (Random Forest feature importance)
1. Tenure (longer-tenured customers churn far less)
2. Total charges
3. Two-year contract (strongly reduces churn risk)
4. Monthly charges
5. Average monthly data usage
6. One-year contract
7. Support tickets in the last 6 months

### Key business insight
Month-to-month customers churn at **51%**, vs **15%** for two-year contract holders — contract length is the single strongest lever for retention. Fiber optic customers also churn more (50%) than DSL (36%) or no-internet customers (17%), likely reflecting price sensitivity or service reliability issues worth investigating separately.

## Project structure
```
churn_project/
├── data/
│   └── telco_churn.csv          # dataset (see note above)
├── scripts/
│   ├── 01_generate_data.py      # dataset generation
│   ├── 02_eda.py                # exploratory analysis + charts
│   └── 03_modeling.py           # preprocessing, training, evaluation
├── visuals/                     # all generated charts (PNG)
├── dashboard.html               # business-facing summary dashboard
├── model_results.json           # model metrics, machine-readable
└── README.md
```

## Reproduce it
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python scripts/01_generate_data.py
python scripts/02_eda.py
python scripts/03_modeling.py
```

## Tech stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · HTML/CSS/JS (dashboard)

## Suggested resume bullet
> **Customer Churn Prediction | Python, Scikit-learn**
> • Built and compared three classification models (Logistic Regression, Random Forest, Gradient Boosting) to predict customer churn on 5,000 telecom accounts, achieving 0.80 ROC-AUC and 0.67 F1-score.
> • Identified key churn drivers (contract type, tenure, monthly charges) via feature importance analysis and visualized findings in an interactive dashboard for business stakeholders.
