# AI-Powered Smart Warehouse Analytics & Inventory Optimization Using Machine Learning

A machine learning-based demand forecasting system that predicts future product sales using historical sales patterns, product information, warehouse details, pricing, discounts, and calendar features.

---

### 1. Overview

Traditional warehouse inventory planning often relies on historical averages and manual decisions. This project uses Machine Learning to analyze historical warehouse sales data and forecast future product demand.

The system uses a **Random Forest Regressor** to predict sales demand and provides an interactive web application where users can enter product and warehouse information to generate predictions.

The project combines data analysis, feature engineering, machine learning, model explainability, and API development into an end-to-end application.

**Objectives**

1. Analyze historical product sales across warehouses.
2. Identify patterns and trends affecting product demand.
3. Engineer meaningful time-based and historical sales features.
4. Compare multiple machine learning regression algorithms.
5. Optimize the selected model using hyperparameter tuning.
6. Predict future sales demand using a future-safe model.
7. Explain model predictions using Feature Importance and SHAP.
8. Develop an interactive application using FastAPI and HTML.

---

### 2. Features

1. Historical sales analysis and exploratory data analysis.
2. Data cleaning and preprocessing.
3. Time-based and historical sales feature engineering.
4. Comparison of multiple regression algorithms.
5. Random Forest hyperparameter tuning.
6. Future-safe demand prediction using 30 input features.
7. Feature importance analysis.
8. SHAP-based model explainability.
9. Model and encoder serialization using Joblib.
10. Interactive demand prediction through a web interface.
11. FastAPI backend for model predictions.
12. JSON-based experiment record containing model parameters and evaluation metrics.

---

### 3. Dataset

**Dataset Source:** [Rohlik Sales Forecasting Challenge – Kaggle](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2)

The project uses the following datasets:

| Dataset | Description |
|---|---|
| `sales_train.csv` | Historical product sales records |
| `sales_test.csv` | Records used for testing |
| `inventory.csv` | Product and warehouse information |
| `calendar.csv` | Calendar, holiday, and warehouse information |
| `solution.csv` | Reference solution file |
| `test_weights.csv` | Test evaluation weights |

**Dataset Summary**

| Description | Records |
|---|---:|
| Raw sales training data | 4,007,419 |
| Rows after preprocessing | 4,007,367 |
| Rows after feature engineering | 3,932,096 |
| Inventory records
