"""Exploratory Data Analysis on the telecom churn dataset."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="Set2")
df = pd.read_csv("/home/claude/churn_project/data/telco_churn.csv")

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nChurn rate:\n", df["Churn"].value_counts(normalize=True))

VIZ = "/home/claude/churn_project/visuals"

# 1. Overall churn distribution
fig, ax = plt.subplots(figsize=(5, 4))
df["Churn"].value_counts().plot(kind="bar", color=["#4C956C", "#D64545"], ax=ax)
ax.set_title("Overall Churn Distribution")
ax.set_xlabel("Churn"); ax.set_ylabel("Customers")
plt.tight_layout(); plt.savefig(f"{VIZ}/01_churn_distribution.png", dpi=150); plt.close()

# 2. Churn rate by contract type
fig, ax = plt.subplots(figsize=(6, 4))
rate = df.groupby("Contract")["Churn"].apply(lambda x: (x == "Yes").mean()).sort_values()
rate.plot(kind="barh", color="#D64545", ax=ax)
ax.set_title("Churn Rate by Contract Type")
ax.set_xlabel("Churn Rate")
plt.tight_layout(); plt.savefig(f"{VIZ}/02_churn_by_contract.png", dpi=150); plt.close()

# 3. Tenure distribution by churn
fig, ax = plt.subplots(figsize=(6, 4))
sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=24, ax=ax)
ax.set_title("Tenure Distribution by Churn Status")
plt.tight_layout(); plt.savefig(f"{VIZ}/03_tenure_by_churn.png", dpi=150); plt.close()

# 4. Monthly charges by churn
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=ax)
ax.set_title("Monthly Charges by Churn Status")
plt.tight_layout(); plt.savefig(f"{VIZ}/04_charges_by_churn.png", dpi=150); plt.close()

# 5. Churn rate by internet service
fig, ax = plt.subplots(figsize=(6, 4))
rate2 = df.groupby("InternetService")["Churn"].apply(lambda x: (x == "Yes").mean()).sort_values()
rate2.plot(kind="barh", color="#3A6EA5", ax=ax)
ax.set_title("Churn Rate by Internet Service")
ax.set_xlabel("Churn Rate")
plt.tight_layout(); plt.savefig(f"{VIZ}/05_churn_by_internet.png", dpi=150); plt.close()

# 6. Churn rate by payment method
fig, ax = plt.subplots(figsize=(7, 4))
rate3 = df.groupby("PaymentMethod")["Churn"].apply(lambda x: (x == "Yes").mean()).sort_values()
rate3.plot(kind="barh", color="#8856A7", ax=ax)
ax.set_title("Churn Rate by Payment Method")
ax.set_xlabel("Churn Rate")
plt.tight_layout(); plt.savefig(f"{VIZ}/06_churn_by_payment.png", dpi=150); plt.close()

# 7. Correlation heatmap (numeric features)
fig, ax = plt.subplots(figsize=(7, 5))
numeric_df = df.copy()
numeric_df["ChurnFlag"] = (numeric_df["Churn"] == "Yes").astype(int)
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SupportTickets6mo",
            "AvgMonthlyGBUsage", "SeniorCitizen", "ChurnFlag"]
sns.heatmap(numeric_df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set_title("Correlation Heatmap")
plt.tight_layout(); plt.savefig(f"{VIZ}/07_correlation_heatmap.png", dpi=150); plt.close()

print("\nSaved 7 charts to", VIZ)
