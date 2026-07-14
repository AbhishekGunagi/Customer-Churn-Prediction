"""
Generates a synthetic telecom customer dataset that mirrors the structure and
statistical patterns of the well-known Telco Customer Churn dataset (IBM/Kaggle).

Note: This is a synthetically generated dataset (no internet access in this
environment to pull the original Kaggle CSV). It reproduces realistic feature
distributions and injects genuine churn signal (tenure, contract type, monthly
charges, support tickets, etc.) so the downstream EDA/ML pipeline behaves like
it would on the real data. For your actual resume/GitHub submission, swap this
CSV for the real dataset from Kaggle ("Telco Customer Churn") if you want to
cite the original source -- the rest of the pipeline (scripts 02 and 03) will
run unchanged since column names/schema match.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 5000

customer_id = [f"CUST-{10000+i}" for i in range(N)]
gender = np.random.choice(["Male", "Female"], N)
senior_citizen = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N, p=[0.48, 0.52])
dependents = np.random.choice(["Yes", "No"], N, p=[0.30, 0.70])

tenure = np.random.exponential(scale=24, size=N).clip(0, 72).astype(int)

contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.24, 0.21]
)
internet_service = np.random.choice(
    ["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22]
)
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    N, p=[0.34, 0.23, 0.22, 0.21]
)
paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.59, 0.41])

phone_service = np.random.choice(["Yes", "No"], N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No", "No phone service",
    np.random.choice(["Yes", "No"], N, p=[0.42, 0.58])
)

def addon(base_p_yes=0.35):
    return np.where(
        internet_service == "No", "No internet service",
        np.random.choice(["Yes", "No"], N, p=[base_p_yes, 1 - base_p_yes])
    )

online_security = addon(0.28)
online_backup = addon(0.34)
device_protection = addon(0.34)
tech_support = addon(0.29)
streaming_tv = addon(0.38)
streaming_movies = addon(0.39)

base_charge = np.select(
    [internet_service == "DSL", internet_service == "Fiber optic", internet_service == "No"],
    [45, 75, 20]
).astype(float)

addon_cost = (
    (online_security == "Yes").astype(int) * 5
    + (online_backup == "Yes").astype(int) * 5
    + (device_protection == "Yes").astype(int) * 5
    + (tech_support == "Yes").astype(int) * 5
    + (streaming_tv == "Yes").astype(int) * 8
    + (streaming_movies == "Yes").astype(int) * 8
    + (phone_service == "Yes").astype(int) * 8
)

monthly_charges = (base_charge + addon_cost + np.random.normal(0, 4, N)).clip(18, 120).round(2)
total_charges = (monthly_charges * tenure + np.random.normal(0, 20, N)).clip(0, None).round(2)

support_tickets_6mo = np.random.poisson(1.1, N)
support_tickets_6mo = np.where(internet_service == "No",
                                np.random.poisson(0.4, N), support_tickets_6mo)

avg_monthly_gb_usage = np.where(
    internet_service == "Fiber optic", np.random.normal(220, 60, N),
    np.where(internet_service == "DSL", np.random.normal(90, 30, N), 0)
).clip(0, None).round(1)

# --- Build churn probability (this is where real signal gets injected) ---
logit = (
    -1.6
    - 0.045 * tenure
    + np.select([contract == "Month-to-month", contract == "One year", contract == "Two year"],
                [1.1, -0.3, -1.2])
    + np.select([internet_service == "Fiber optic", internet_service == "DSL", internet_service == "No"],
                [0.55, 0.05, -0.6])
    + 0.012 * monthly_charges
    + 0.28 * support_tickets_6mo
    + np.where(payment_method == "Electronic check", 0.45, 0.0)
    + np.where(tech_support == "No", 0.25, 0.0)
    + np.where(paperless_billing == "Yes", 0.15, 0.0)
    + np.where(senior_citizen == 1, 0.2, 0.0)
    - np.where(dependents == "Yes", 0.15, 0.0)
    + np.random.normal(0, 0.5, N)
)
churn_prob = 1 / (1 + np.exp(-logit))
churn = (np.random.rand(N) < churn_prob).astype(int)
churn_label = np.where(churn == 1, "Yes", "No")

df = pd.DataFrame({
    "customerID": customer_id,
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "SupportTickets6mo": support_tickets_6mo,
    "AvgMonthlyGBUsage": avg_monthly_gb_usage,
    "Churn": churn_label,
})

out_path = "/home/claude/churn_project/data/telco_churn.csv"
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path}")
print(df["Churn"].value_counts(normalize=True))
