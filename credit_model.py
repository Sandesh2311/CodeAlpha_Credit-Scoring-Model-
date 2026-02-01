# ==============================
# CREDITWORTHINESS PREDICTION
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve
)

# ------------------------------
# 1. CREATE SAMPLE DATASET
# ------------------------------
np.random.seed(42)

data = {
    "income": np.random.randint(20000, 100000, 500),
    "debts": np.random.randint(1000, 50000, 500),
    "credit_history": np.random.randint(1, 10, 500),
    "payment_delay": np.random.randint(0, 60, 500),
    "loan_amount": np.random.randint(5000, 50000, 500),
    "creditworthy": np.random.randint(0, 2, 500)
}

df = pd.DataFrame(data)

# ------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------
df["debt_income_ratio"] = df["debts"] / df["income"]

X = df.drop("creditworthy", axis=1)
y = df["creditworthy"]

# ------------------------------
# 3. TRAIN TEST SPLIT
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# 4. FEATURE SCALING
# ------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------------
# 5. MODEL TRAINING
# ------------------------------
lr = LogisticRegression()
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

# ------------------------------
# 6. PREDICTIONS
# ------------------------------
models = {
    "Logistic Regression": lr,
    "Decision Tree": dt,
    "Random Forest": rf
}

results = {}

for name, model in models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "y_prob": y_prob
    }

# ------------------------------
# 7. PRINT RESULTS
# ------------------------------
print("\nMODEL PERFORMANCE SUMMARY\n")
for model, metrics in results.items():
    print(model)
    print("-" * 30)
    print(f"Accuracy : {metrics['Accuracy']:.2f}")
    print(f"Precision: {metrics['Precision']:.2f}")
    print(f"Recall   : {metrics['Recall']:.2f}")
    print(f"F1-Score : {metrics['F1-Score']:.2f}")
    print(f"ROC-AUC  : {metrics['ROC-AUC']:.2f}")
    print()

# ------------------------------
# 8. ROC CURVE
# ------------------------------
plt.figure(figsize=(8, 6))

for name, metrics in results.items():
    fpr, tpr, _ = roc_curve(y_test, metrics["y_prob"])
    plt.plot(fpr, tpr, label=name)

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()

# ------------------------------
# 9. FEATURE IMPORTANCE
# ------------------------------
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("FEATURE IMPORTANCE (Random Forest)")
print(feature_importance)

# ------------------------------
# 10. FINAL PREDICTION EXAMPLE
# ------------------------------
sample_customer = np.array([[50000, 10000, 7, 5, 20000, 10000/50000]])
sample_customer = scaler.transform(sample_customer)

prediction = rf.predict(sample_customer)

print("\nNEW CUSTOMER CREDIT STATUS:")
print("Creditworthy" if prediction[0] == 1 else "Not Creditworthy")
