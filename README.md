# Customer Churn Predictor

Predicts which telecom customers are likely to leave, compares Logistic Regression with XGBoost, and uses SHAP to explain what drives churn.

## Tech Stack
Python, pandas, scikit-learn, XGBoost, SHAP, matplotlib

## Dataset
[Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 21 columns, 26.5% churned. The CSV is not included in this repo; download it and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the project folder.

## Approach
1. Clean data: `TotalCharges` had 11 blank values (new customers with tenure 0), set to 0; dropped `customerID`
2. One-hot encode categorical columns, stratified 80/20 split (1,409 test customers, 374 of whom churned)
3. Logistic Regression (numeric features scaled), then XGBoost (300 trees, depth 3, learning rate 0.05)
4. Compare precision, recall, F1, ROC-AUC and average precision at two decision thresholds (0.5 and 0.3)
5. Explain the XGBoost model with SHAP

## What the raw data says
| Segment | Churn rate |
|---|---|
| Month-to-month contract | 42.7% |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| Tenure 0-12 months | 47.4% |
| Tenure 13-24 months | 28.7% |
| Tenure 25-48 months | 20.4% |
| Tenure 49-72 months | 9.5% |

## Model comparison (test set)

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | Avg Precision |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.5 | 0.659 | 0.559 | 0.605 | 0.842 | 0.635 |
| Logistic Regression | 0.3 | 0.520 | 0.757 | 0.617 | 0.842 | 0.635 |
| XGBoost | 0.5 | 0.668 | 0.527 | 0.589 | 0.846 | 0.663 |
| XGBoost | 0.3 | 0.526 | 0.767 | 0.624 | 0.846 | 0.663 |

Confusion matrices at threshold 0.5 (rows = true, columns = predicted):

| | LogReg: stay | LogReg: churn | XGBoost: stay | XGBoost: churn |
|---|---|---|---|---|
| **Stayed** | 927 | 108 | 937 | 98 |
| **Churned** | 165 | 209 | 177 | 197 |

**XGBoost is only marginally better than Logistic Regression here.** ROC-AUC differs by 0.004, and the recall gap at threshold 0.3 (76.7% vs 75.7%) is roughly 4 customers out of 374. A simple, interpretable model is almost as good on this dataset.

**Threshold matters more than model choice.** Lowering the threshold from 0.5 to 0.3 lifts recall from about 53-56% to about 76-77%, but precision falls from about 66% to about 52%. The right threshold depends on the cost of a retention offer versus the value of a lost customer.

## SHAP explanations (XGBoost)

Global importance (mean absolute SHAP value):

| Feature | Mean abs SHAP |
|---|---|
| tenure | 0.533 |
| Contract: two year | 0.498 |
| Internet service: fiber optic | 0.356 |
| MonthlyCharges | 0.239 |
| Contract: one year | 0.225 |
| TotalCharges | 0.195 |
| Payment method: electronic check | 0.190 |
| Paperless billing | 0.151 |

![SHAP beeswarm](shap_beeswarm.png)
![SHAP bar](shap_bar.png)
![One customer explained](shap_one_customer.png)

Logistic Regression points the same way: the largest coefficients pushing away from churn are a two-year contract, tenure and a one-year contract, and the largest pushing toward churn is fiber optic internet. Two completely different models agreeing makes the finding more trustworthy.

## Takeaway for the business
> Month-to-month customers in their first year are the highest churn risk (43% churn on month-to-month vs 3% on two-year contracts; 47% churn in the first 12 months vs 9.5% after year four), so offer a discounted 1-2 year contract in the first few months. Fiber optic customers also deserve a look.

## Limitations
- SHAP and model coefficients show **association, not causation**. Fiber optic customers churn more, but this data cannot say whether the service, the price or competitors is the reason.
- Features such as `tenure`, `MonthlyCharges` and `TotalCharges` are correlated, so individual coefficients should not be over-interpreted.
- Single train/test split with one random seed; no hyperparameter tuning or cross-validation.
- The business impact of the 0.3 threshold is not quantified because retention costs are unknown.

## Run
```bash
pip install -r requirements.txt
python churn_predictor.py
```
