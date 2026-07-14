"""Train and evaluate churn prediction models."""
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_fscore_support
)

VIZ = "/home/claude/churn_project/visuals"
df = pd.read_csv("/home/claude/churn_project/data/telco_churn.csv")

# --- Feature engineering ---
df = df.drop(columns=["customerID"])
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn"])

cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = X.select_dtypes(exclude="object").columns.tolist()

X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42),
}

results = {}
roc_data = {}

for name, model in models.items():
    Xtr = X_train_scaled if name == "Logistic Regression" else X_train
    Xte = X_test_scaled if name == "Logistic Regression" else X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")
    auc = roc_auc_score(y_test, y_proba)

    results[name] = {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1_score": round(f1, 3),
        "roc_auc": round(auc, 3),
    }
    roc_data[name] = roc_curve(y_test, y_proba)

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print("ROC-AUC:", round(auc, 3))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No Churn", "Churn"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No Churn", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    fname = name.lower().replace(" ", "_")
    plt.savefig(f"{VIZ}/cm_{fname}.png", dpi=150)
    plt.close()

# --- Model comparison bar chart ---
comp_df = pd.DataFrame(results).T
fig, ax = plt.subplots(figsize=(8, 5))
comp_df[["precision", "recall", "f1_score", "roc_auc"]].plot(kind="bar", ax=ax)
ax.set_title("Model Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.legend(loc="lower right")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(f"{VIZ}/08_model_comparison.png", dpi=150)
plt.close()

# --- ROC curves ---
fig, ax = plt.subplots(figsize=(6, 5))
for name, (fpr, tpr, _) in roc_data.items():
    ax.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{VIZ}/09_roc_curves.png", dpi=150)
plt.close()

# --- Feature importance (Random Forest = best interpretable tree model) ---
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(7, 5))
importances.sort_values().plot(kind="barh", color="#4C956C", ax=ax)
ax.set_title("Top 12 Churn Drivers (Random Forest Feature Importance)")
plt.tight_layout()
plt.savefig(f"{VIZ}/10_feature_importance.png", dpi=150)
plt.close()

# --- Save results summary ---
with open("/home/claude/churn_project/model_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n=== FINAL COMPARISON ===")
print(comp_df)
print("\nTop churn drivers:\n", importances.sort_values(ascending=False))
