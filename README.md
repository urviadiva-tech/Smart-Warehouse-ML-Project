# AI-Powered Smart Warehouse Analytics & Inventory Optimization Using Machine Learning

A machine learning-based demand forecasting system that predicts future product sales using historical sales patterns, product information, warehouse details, pricing, availability, discounts, and calendar features.

## Overview

Traditional warehouse inventory planning often relies on historical averages and manual decisions. This project uses Machine Learning to analyze historical warehouse sales data and predict future product demand.

The system uses a **Random Forest Regressor** to forecast sales demand and provides an interactive web application where users can enter product and warehouse information to generate predictions.

The project combines data analysis, feature engineering, machine learning, model explainability, and API development into an end-to-end application.

## Features

- Historical sales analysis and exploratory data analysis.
- Data cleaning and preprocessing.
- Time-based and historical sales feature engineering.
- Comparison of multiple regression algorithms.
- Random Forest hyperparameter tuning.
- Future-safe demand prediction using 30 input features.
- Feature importance analysis.
- SHAP-based model explainability.
- FastAPI backend for prediction requests.
- Interactive web-based frontend.
- Model and encoder serialization using Joblib.

## Dataset

**Dataset:** Rohlik Sales Forecasting Challenge v2 
https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2?utm_source=chatgpt.com

The project uses three primary datasets:

| Dataset | Description |
|---|---|
| `sales_train.csv` | Historical product sales records |
| `inventory.csv` | Product and category information |
| `calendar.csv` | Calendar, holiday, and warehouse-related information |

Additional dataset files include:

- `sales_test.csv`
- `solution.csv`
- `test_weights.csv`

### Dataset Information

| Description | Value |
|---|---:|
| Original Sales Training Rows | 4,007,419 |
| Rows After Preprocessing | 4,007,367 |
| Rows After Feature Engineering | 3,932,096 |
| Inventory Records | 5,432 |
| Calendar Records | 23,016 |
| Number of Warehouses | 7 |
| Sales Date Range | 2020-08-01 to 2024-06-02 |

## Features Used

The model uses 30 input features.

| Feature Category | Examples |
|---|---|
| Product Information | Product ID, unique ID |
| Warehouse Information | Warehouse |
| Historical Sales | `sales_lag_1`, `sales_lag_7`, `sales_lag_14` |
| Rolling Statistics | `rolling_mean_7`, `rolling_mean_14` |
| Calendar Features | Year, month, day, week of year |
| Pricing | Selling price |
| Availability | Product availability |
| Discounts | Discount-related features |
| Product Categories | L1, L2, L3, L4 categories |
| Holiday Information | Holiday and calendar features |

**Target Variable:** `sales`

## Project Workflow

1. Dataset collection and understanding.
2. Data preprocessing and cleaning.
3. Exploratory Data Analysis (EDA).
4. Feature engineering.
5. Chronological train-test splitting.
6. Machine Learning model development.
7. Model comparison.
8. Hyperparameter tuning.
9. Future-safe model development.
10. Model evaluation.
11. Feature importance and SHAP analysis.
12. Model serialization.
13. FastAPI backend development.
14. Frontend integration.

## Machine Learning Models

Four regression algorithms were implemented and compared.

1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression
4. K-Nearest Neighbors (KNN) Regression

**Final Model:** Random Forest Regressor

The final model was selected after model comparison and hyperparameter experimentation.

## Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Regressor |
| Number of Estimators | 50 |
| Maximum Depth | 15 |
| Random State | 42 |
| Input Features | 30 |
| Prediction Target | Sales |

The feature `total_orders` was excluded from the final model because it represents same-day information that may not be available when forecasting future demand.

## Model Performance

### Model Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 29.0047 | 85.5610 | 0.9482 |
| Decision Tree | 31.0956 | 124.2654 | 0.8907 |
| Random Forest | 25.5905 | 93.9033 | 0.9376 |
| KNN Regression | 37.1400 | 112.5893 | 0.9103 |

### Final Future-Safe Model Performance

Evaluated on the chronological held-out test dataset.

| Metric | Value |
|---|---:|
| MAE | 25.6995 |
| RMSE | 93.7575 |
| R² | 0.9378 |

### Additional Validation

A 10,000-row sample from the held-out test period was also evaluated.

| Metric | Value |
|---|---:|
| MAE | 25.2789 |
| RMSE | 89.7079 |
| R² | 0.9582 |

**Note:** The additional validation sample comes from the existing held-out test period. It is not an independent external dataset.

## Model Explainability

Two techniques were used to understand the model's predictions.

### 1. Feature Importance

Random Forest feature importance identifies the features that contribute most to the model.

The most influential features include:

1. `sales_lag_1`
2. `rolling_mean_7`
3. `sales_lag_7`
4. `rolling_mean_14`
5. `sales_lag_14`

![Feature Importance](feature_importance.png)

### 2. SHAP Summary Plot

SHAP (SHapley Additive exPlanations) helps explain how individual features influence model predictions.

The summary plot shows feature importance, feature values, and their impact on the model output.

![SHAP Summary Plot](shap_summary.png)

## Web Application

The trained model is integrated into a web application using FastAPI and HTML, CSS, and JavaScript.

### Demand Prediction

Users can enter:

- Product and unique ID information.
- Warehouse details.
- Selling price and availability.
- Historical sales values.
- Rolling average values.
- Discount information.
- Product category information.
- Calendar and holiday information.

The application generates predicted sales demand using the trained Random Forest model.

### Dashboard

The dashboard displays:

- Total products.
- Active warehouses.
- Model performance.
- Number of model features.
- Project dataset summary.
- Warehouse information.

### Model Information

Displays the final model configuration and evaluation metrics.

### Recent Predictions

Displays recently generated demand predictions within the application.

## Project Structure

```text
Smart-Warehouse-ML-Project/
│
├── ml_kaggle_notebook.ipynb
│
├── main.py
├── frontend.html
│
├── future_safe_random_forest.pkl
├── ordinal_encoder.pkl
│
├── inventory_demand_summary.csv
├── mlflow_experiment_record.json
│
├── feature_importance.png
├── shap_summary.png
│
├── requirements.txt
│
└── README.md
```

## File Descriptions

| File | Description |
|---|---|
| `ml_kaggle_notebook.ipynb` | Complete Machine Learning workflow |
| `main.py` | FastAPI backend and prediction service |
| `frontend.html` | Interactive web frontend |
| `future_safe_random_forest.pkl` | Trained Random Forest model |
| `ordinal_encoder.pkl` | Saved categorical encoder |
| `inventory_demand_summary.csv` | Generated inventory demand summary |
| `mlflow_experiment_record.json` | Saved experiment parameters and evaluation metrics |
| `feature_importance.png` | Feature importance chart |
| `shap_summary.png` | SHAP summary visualization |
| `requirements.txt` | Required Python libraries |

## Installation

Clone the repository:

```bash
git clone https://github.com/urviadiva-tech/Smart-Warehouse-ML-Project.git
```

Navigate to the project directory:

```bash
cd Smart-Warehouse-ML-Project
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Start the FastAPI Backend

```bash
uvicorn main:app --reload
```

### 2. Access the API

API URL:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 3. Open the Frontend

Open `frontend.html` in a browser.

Ensure that the FastAPI backend is running while using the prediction functionality.

## Results

The project successfully demonstrates an end-to-end Machine Learning demand forecasting workflow.

Key results:

- Developed and compared four regression algorithms.
- Selected Random Forest as the final prediction model.
- Achieved an R² score of 0.9378 on the chronological held-out test set.
- Used 30 future-safe input features.
- Identified important demand-related features using Feature Importance and SHAP.
- Saved the trained model and encoder using Joblib.
- Integrated the model with FastAPI.
- Developed an interactive frontend for generating demand predictions.

## Limitations

- The dataset does not provide actual stock-on-hand quantities.
- The system predicts sales demand but does not calculate exact reorder quantities or detect actual stockouts.
- The additional validation sample is drawn from the held-out test period.
- Model performance depends on the quality and availability of input features.
- The application currently runs locally and is not deployed as a production service.
- Experiment information is saved in JSON format; full MLflow tracking has not been implemented.

## Future Improvements

- Integrate real-time warehouse inventory data.
- Develop reorder quantity recommendations using actual stock levels and lead times.
- Implement complete MLflow experiment tracking.
- Deploy the application to a cloud platform.
- Add automated model retraining.
- Improve dashboard analytics and visualizations.
- Evaluate the model on independent datasets.

## Author
**Urvi Adivarekar**

