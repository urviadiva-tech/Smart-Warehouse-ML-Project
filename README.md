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
| Inventory records | 5,432 |
| Calendar records | 23,016 |
| Warehouses | 7 |

The dataset contains historical sales information from August 2020 to June 2024.

---

### 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning algorithms and evaluation |
| SHAP | Model explainability |
| Joblib | Saving trained models and encoders |
| FastAPI | Backend API development |
| Uvicorn | Running the FastAPI application |
| HTML, CSS, JavaScript | Frontend development |
| Kaggle | Dataset and notebook environment |
| GitHub | Project hosting and version control |

---

### 5. Project Workflow

The project follows these major stages:

1. **Data Collection:** Loading sales, inventory, and calendar datasets.
2. **Data Preprocessing:** Handling missing values and preparing the datasets.
3. **Exploratory Data Analysis:** Understanding sales patterns and distributions.
4. **Feature Engineering:** Creating lag features, rolling averages, and date-related features.
5. **Model Training:** Training and comparing different regression algorithms.
6. **Hyperparameter Tuning:** Testing different Random Forest configurations.
7. **Model Evaluation:** Evaluating performance using MAE, RMSE, and R².
8. **Model Explainability:** Understanding feature contributions using Feature Importance and SHAP.
9. **Model Saving:** Saving the trained model and encoder using Joblib.
10. **API Development:** Creating prediction endpoints using FastAPI.
11. **Frontend Development:** Building an interactive warehouse demand prediction interface.

---

### 6. Feature Engineering

Feature engineering was performed to extract useful information from historical sales data.

**Important Engineered Features**

| Feature | Description |
|---|---|
| `sales_lag_1` | Sales recorded one day earlier |
| `sales_lag_7` | Sales recorded seven days earlier |
| `sales_lag_14` | Sales recorded fourteen days earlier |
| `rolling_mean_7` | Average sales over the previous seven days |
| `rolling_mean_14` | Average sales over the previous fourteen days |
| `day` | Day of the month |
| `month` | Month of the year |
| `year` | Year of the record |
| `day_of_week_num` | Numerical representation of the weekday |
| `week_of_year` | Week number of the year |

Additional features include product information, warehouse information, availability, selling price, discounts, and holiday-related information.

The final future-safe model uses **30 input features**.

The `total_orders` feature was excluded from the final model because it represents same-day information that may not be available when predicting future demand.

---

### 7. Machine Learning Models

Four regression algorithms were trained and compared.

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. K-Nearest Neighbors (KNN) Regressor

**Model Comparison**

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 29.0047 | 85.5610 | 0.9482 |
| Decision Tree | 31.0956 | 124.2654 | 0.8907 |
| Random Forest | 25.5905 | 93.9033 | 0.9376 |
| KNN | 37.1400 | 112.5893 | 0.9103 |

Random Forest performed best among the compared models based on MAE.

---

### 8. Hyperparameter Tuning

Random Forest hyperparameters were tested to improve model performance.

The following configurations were evaluated:

| Number of Trees | Maximum Depth | MAE | RMSE | R² |
|---:|---:|---:|---:|---:|
| 50 | 15 | 25.3931 | 92.2353 | 0.9398 |
| 100 | 15 | 25.3422 | 93.0386 | 0.9387 |
| 100 | 10 | 25.8894 | 96.2761 | 0.9344 |
| 50 | 10 | 25.9487 | 97.3676 | 0.9329 |

**Final Future-Safe Model Configuration**

1. Algorithm: Random Forest Regressor
2. Number of estimators: 50
3. Maximum depth: 15
4. Random state: 42
5. Input features: 30

---

### 9. Model Performance

The final future-safe Random Forest model was evaluated on a chronological held-out test set.

**Final Test Results**

| Metric | Value |
|---|---:|
| MAE | 25.6995 |
| RMSE | 93.7575 |
| R² | 0.9378 |

**Additional Validation**

An additional sample of 10,000 records was evaluated from the existing held-out test period.

| Metric | Value |
|---|---:|
| MAE | 25.2789 |
| RMSE | 89.7079 |
| R² | 0.9582 |

**Note:** The additional validation sample comes from the existing held-out test period. It is not an independent external dataset.

**Understanding the Metrics**

1. **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted sales.
2. **RMSE (Root Mean Squared Error):** Measures prediction error while giving greater weight to larger errors.
3. **R² (Coefficient of Determination):** Measures how much variation in sales is explained by the model.

Since this is a regression problem, classification accuracy is not an appropriate evaluation metric.

---

### 10. Model Explainability
Two techniques were used to understand the model's predictions.

**1. Feature Importance**

Random Forest feature importance identifies which features contribute most to the model.

The most influential features include:

1. `sales_lag_1`
2. `rolling_mean_7`
3. `sales_lag_7`
4. `rolling_mean_14`
5. `sales_lag_14`

The results indicate that historical sales patterns play an important role in predicting future demand.

**2. SHAP Summary Plot**

SHAP (SHapley Additive exPlanations) helps explain how individual features influence model predictions.

The summary plot displays:

1. Features ranked by their impact on predictions.
2. The distribution of SHAP values.
3. How high and low feature values influence the model output.
---

### 11. Web Application

An interactive web application was developed to make the trained model accessible through a user-friendly interface.

**Main Features**

1. **Demand Prediction:** Enter product and warehouse information to predict sales demand.
2. **Warehouse Dashboard:** Displays an overview of the dataset, warehouses, and model results.
3. **Model Information:** Displays the final model configuration and evaluation metrics.
4. **Historical Demand:** Accepts previous sales values and rolling averages.
5. **Discount Information:** Allows users to enter discount-related values.
6. **Category Information:** Includes product category details.
7. **Calendar Information:** Includes holiday and warehouse calendar details.
8. **Recent Predictions:** Displays previously generated predictions.

The frontend communicates with the FastAPI backend to generate predictions using the saved Random Forest model.

---

### 12. Project Structure

```text
Smart-Warehouse-ML-Project/
│
├── ml_kaggle_notebook.ipynb
│
├── main.py
├── frontend.html
├── requirements.txt
│
├── future_safe_random_forest.pkl
├── ordinal_encoder.pkl
│
├── feature_importance.png
├── shap_summary.png
│
├── inventory_demand_summary.csv
├── mlflow_experiment_record.json
│
└── README.md
```

**File Description**

| File | Purpose |
|---|---|
| `ml_kaggle_notebook.ipynb` | Main machine learning workflow |
| `main.py` | FastAPI backend |
| `frontend.html` | Interactive web interface |
| `requirements.txt` | Required Python libraries |
| `future_safe_random_forest.pkl` | Saved trained Random Forest model |
| `ordinal_encoder.pkl` | Saved categorical encoder |
| `feature_importance.png` | Feature importance visualization |
| `shap_summary.png` | SHAP summary visualization |
| `inventory_demand_summary.csv` | Generated inventory demand summary |
| `mlflow_experiment_record.json` | Saved experiment parameters and evaluation metrics |
| `README.md` | Project documentation |

---

### 13. Installation and Setup

**1. Clone the Repository**

```bash
git clone https://github.com/urviadiva-tech/Smart-Warehouse-ML-Project.git
```

**2. Open the Project Folder**

```bash
cd Smart-Warehouse-ML-Project
```

**3. Create a Virtual Environment (Recommended)**

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

**4. Install Dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the FastAPI Application**

```bash
uvicorn main:app --reload
```

The API runs locally at:

`http://127.0.0.1:8000`

Interactive API documentation is available at:

`http://127.0.0.1:8000/docs`

**6. Open the Frontend**

Open `frontend.html` in your web browser while the FastAPI server is running.

---

### 14. Important Notes

1. The project uses the Rohlik Sales Forecasting Challenge dataset from Kaggle.
2. The final model predicts sales demand, not actual stock-on-hand quantities.
3. The project supports inventory planning through demand forecasting; it does not calculate exact reorder quantities or confirm actual stockouts.
4. The final model excludes `total_orders` to avoid relying on same-day information for future predictions.
5. The saved model and encoder are required by the API for generating predictions.
6. The JSON experiment record stores model configuration and evaluation metrics. It does not represent a full MLflow tracking run.
7. Predictions depend on providing input features in the expected format.

---

### 15. Future Enhancements

1. Integrate real-time inventory and stock-on-hand data.
2. Develop automated reorder recommendations.
3. Add stockout risk prediction using actual inventory information.
4. Explore advanced forecasting algorithms such as XGBoost and LightGBM.
5. Deploy the application to a cloud platform.
6. Integrate a database to store prediction history.
7. Implement complete MLflow experiment tracking and model versioning.

---

### 16. Project Repository

**GitHub Repository:** [Smart Warehouse ML Project](https://github.com/urviadiva-tech/Smart-Warehouse-ML-Project)

**Developer:** Urvi Adivarekar

**Project Domain:** Machine Learning, Demand Forecasting, Inventory Analytics, and API Development
