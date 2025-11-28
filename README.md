# ASSIGNMENT---1
🛒 Customer Churn Prediction for Turkish E-Commerce Marketplace
README.md
📌 Project Overview

This project builds an explainable churn prediction model for a Turkish e-commerce marketplace.
Management wants to identify customers who are at risk of not purchasing again within the next 90 days, so retention campaigns (discounts, reminders, personalized offers) can be targeted effectively.

A strict business requirement is model explainability, meaning no ensemble of different model families.
We therefore test two families independently and select one:

Logistic Regression (interpretable, coefficient-based explainability)

Random Forest (interpretable via feature importance & SHAP)

The final recommended model is whichever achieves the higher PR-AUC on the time-aware test set.

📁 Dataset

The dataset used is:

marketplace_transactions.csv


It contains 18 columns, including:

Order Info: Order_ID, Date

Customer Info: Customer_ID, Age, Gender, City

Product Data: Product_Category, Unit_Price, Quantity

Transaction Details: Discount_Amount, Total_Amount, Payment_Method

Behavior Metrics: Device_Type, Session_Duration_Minutes, Pages_Viewed, Is_Returning_Customer

Post-Purchase: Delivery_Time_Days, Customer_Rating

🧠 Churn Definition

A customer is labeled as churned if:

They do NOT place any order within 90 days after their latest snapshot date.

Snapshot Rule

We take one snapshot per customer using their latest transaction BEFORE the cutoff date.

Cutoff = max_date_in_data - 90 days

This ensures no data leakage (no future information enters the model).

🛠️ Feature Engineering

For each snapshot, we compute:

RFM-style metrics

recency_days

lifetime_orders

frequency_90d

frequency_365d

monetary_total_90d

monetary_avg_order

avg_days_between_orders

Behavioral Metrics

avg_session_duration

avg_pages_viewed

had_order_last_30d

pct_orders_with_discount

Categorical Modes

most_common_device

most_common_payment

preferred_category

city

🔧 Preprocessing & Pipeline

We build an end-to-end scikit-learn pipeline:

Impute missing numerics → median

Standard-scale numeric features

Impute + One-Hot Encode categorical features

Train model (Logistic Regression or Random Forest)

This ensures clean, repeatable, production-ready preprocessing.

🤖 Model Development

We evaluate two model families separately:

Logistic Regression

Random Forest

Why PR-AUC?

Because:

Churn is highly imbalanced

Precision = cost of wrong targeting

Recall = ability to capture true churners

PR-AUC is more informative than ROC-AUC in imbalance scenarios

Hyperparameter Tuning

Small time-aware CV grid search using:

TimeSeriesSplit
scoring = average_precision_score

🏆 Model Selection

The model with the highest PR-AUC on the test set is chosen.
This satisfies the “single model architecture” constraint.

We also extract:

LR → coefficients for explainability

RF → feature importances (and SHAP if required)

🎯 Decision Thresholding

Default 0.5 is not used. We choose threshold by:

First targeting Precision ≥ 0.60, otherwise

Maximizing F1-score, or optionally

Flagging top K% of customers based on predicted probability

This aligns predictions with marketing budget & business goals.

🧪 Subgroup Fairness Evaluation

We compute PR-AUC, Precision, Recall, F1 for:

📱 By Device Type

Mobile

Desktop

Tablet

Unknown

🌆 By City

Only cities with ≥10 samples

Reports Top 3 and Bottom 3 by F1-score

This ensures the model works fairly across customer segments.

📥 Output Files

The pipeline generates:

churn_scores.csv


Columns include:

Customer_ID

snapshot_date

true_label

pred_proba

pred_label

most_common_device

city

This can be directly fed to a CRM or retention system.

▶️ How to Run in Google Colab

Open Colab

Paste the full pipeline code (provided separately)

Upload marketplace_transactions.csv

Run all cells

Download churn_scores.csv and plots
