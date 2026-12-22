"""
Customer Churn Predictor: Logistic Regression vs XGBoost, explained with SHAP.
Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Put 'WA_Fn-UseC_-Telco-Customer-Churn.csv' in this folder.
Install: python -m pip install pandas scikit-learn xgboost shap matplotlib
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures instead of opening blocking windows
import matplotlib.pyplot as plt
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

CSV = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SEED = 42

# ---------------------------------------------------------------
# STEP 1: Load + clean
# ---------------------------------------------------------------
df = pd.read_csv(CSV)
print("Shape:", df.shape)                                   # expect (7043, 21)
print(f"Churn rate: {(df['Churn'] == 'Yes').mean() * 100:.1f}%")

# TotalCharges has blank strings (new customers with tenure 0) -> numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Blank TotalCharges rows:", df["TotalCharges"].isna().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0)

df = df.drop(columns=["customerID"])
df["Churn"] = (df["Churn"] == "Yes").astype(int)

# Quick business look at the raw data (useful for the manager line later)
print("\nChurn rate by contract type:")
print(df.groupby("Contract")["Churn"].mean().round(3))
print("\nChurn rate by tenure (months):")
print(df.groupby(pd.cut(df["tenure"], [-1, 12, 24, 48, 72]), observed=True)["Churn"]
        .mean().round(3))

# ---------------------------------------------------------------
# STEP 2: Encode + stratified split
# ---------------------------------------------------------------
X = pd.get_dummies(df.drop(columns="Churn"), drop_first=True).astype(float)
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

# ---------------------------------------------------------------
# STEP 3: Logistic Regression first, then XGBoost
# ---------------------------------------------------------------
lr = Pipeline([
    ("prep", ColumnTransformer([("num", StandardScaler(), num_cols)], remainder="passthrough")),
    ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
])
lr.fit(X_train, y_train)

xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8,
                    eval_metric="logloss", random_state=SEED)
xgb.fit(X_train, y_train)

# ---------------------------------------------------------------
# STEP 4: Compare on precision and recall (at two thresholds)
# ---------------------------------------------------------------
rows = []
for name, model in [("LogReg", lr), ("XGBoost", xgb)]:
    prob = model.predict_proba(X_test)[:, 1]
    for t in (0.5, 0.3):
        pred = (prob >= t).astype(int)
        rows.append({
            "Model": name, "Threshold": t,
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, prob),
            "Avg Precision": average_precision_score(y_test, prob),
        })
        if t == 0.5:
            print(f"\n{name} confusion matrix @0.5 (rows=true, cols=pred):")
            print(confusion_matrix(y_test, pred))
summary = pd.DataFrame(rows)
print("\n=== MODEL COMPARISON ===")
print(summary.round(3).to_string(index=False))
summary.round(3).to_csv("model_comparison.csv", index=False)

# What Logistic Regression thinks matters (coefficients)
names = [n.split("__", 1)[1] for n in lr.named_steps["prep"].get_feature_names_out()]
coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values()
print("\nLogReg: strongest features pushing AWAY from churn:")
print(coefs.head(5).round(3))
print("LogReg: strongest features pushing TOWARD churn:")
print(coefs.tail(5).round(3))

# ---------------------------------------------------------------
# STEP 5: SHAP on XGBoost
# ---------------------------------------------------------------
explainer = shap.TreeExplainer(xgb)
sv = explainer(X_test)

plt.figure()
shap.plots.beeswarm(sv, max_display=15, show=False)
plt.tight_layout()
plt.savefig("shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure()
shap.plots.bar(sv, max_display=15, show=False)
plt.tight_layout()
plt.savefig("shap_bar.png", dpi=150, bbox_inches="tight")
plt.close()

# One customer: the test customer the model is most sure will churn
prob_xgb = xgb.predict_proba(X_test)[:, 1]
i = int(np.argmax(prob_xgb))
plt.figure()
shap.plots.waterfall(sv[i], max_display=12, show=False)
plt.tight_layout()
plt.savefig("shap_one_customer.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nHighest-risk test customer: churn probability {prob_xgb[i]:.2f}")

mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=X_test.columns)
print("\nTop 8 features by mean |SHAP| (global importance):")
print(mean_abs.sort_values(ascending=False).head(8).round(3))

# ---------------------------------------------------------------
# STEP 6: Manager line -> write it yourself from YOUR results.
# Template: "Customers on <contract/feature> with <tenure/feature> churn most;
#            offer <action> to <segment> in their first <N> months."
# ---------------------------------------------------------------
print("\nSaved: model_comparison.csv, shap_beeswarm.png, shap_bar.png, shap_one_customer.png")