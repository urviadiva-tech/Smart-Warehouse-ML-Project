from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# ---------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------

app = FastAPI(
    title="Smart Warehouse Inventory Optimization API",
    description="ML-based warehouse demand prediction and inventory planning",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Load Model
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "future_safe_random_forest.pkl"
)

encoder = joblib.load(
    BASE_DIR / "ordinal_encoder.pkl"
)


# ---------------------------------------------------------
# Input Model
# ---------------------------------------------------------

class DemandPredictionRequest(BaseModel):
    unique_id: int
    warehouse: str
    sell_price_main: float
    availability: float

    type_0_discount: float
    type_1_discount: float
    type_2_discount: float
    type_3_discount: float
    type_4_discount: float
    type_5_discount: float
    type_6_discount: float

    year: int
    month: int
    day: int
    day_of_week_num: int
    week_of_year: int

    sales_lag_1: float
    sales_lag_7: float
    sales_lag_14: float

    rolling_mean_7: float
    rolling_mean_14: float

    product_unique_id: int

    L1_category_name_en: str
    L2_category_name_en: str
    L3_category_name_en: str
    L4_category_name_en: str

    holiday: int
    shops_closed: int
    winter_school_holidays: int
    school_holidays: int


# ---------------------------------------------------------
# Features
# ---------------------------------------------------------

future_features = [
    "unique_id",
    "warehouse",
    "sell_price_main",
    "availability",
    "type_0_discount",
    "type_1_discount",
    "type_2_discount",
    "type_3_discount",
    "type_4_discount",
    "type_5_discount",
    "type_6_discount",
    "year",
    "month",
    "day",
    "day_of_week_num",
    "week_of_year",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
    "product_unique_id",
    "L1_category_name_en",
    "L2_category_name_en",
    "L3_category_name_en",
    "L4_category_name_en",
    "holiday",
    "shops_closed",
    "winter_school_holidays",
    "school_holidays"
]

categorical_cols = [
    "warehouse",
    "product_unique_id",
    "L1_category_name_en",
    "L2_category_name_en",
    "L3_category_name_en",
    "L4_category_name_en"
]


# ---------------------------------------------------------
# Home
# ---------------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Smart Warehouse ML API is running",
        "model": "Future-Safe Random Forest Regressor",
        "purpose": "Warehouse demand prediction"
    }


# ---------------------------------------------------------
# Health
# ---------------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "encoder_loaded": True
    }


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------

@app.post("/predict")
def predict_demand(request: DemandPredictionRequest):

    input_data = pd.DataFrame(
        [request.model_dump()]
    )

    input_data = input_data[future_features]

    input_data[categorical_cols] = encoder.transform(
        input_data[categorical_cols]
    )

    prediction = model.predict(input_data)

    return {
        "predicted_demand": round(float(prediction[0]), 2),
        "unit": "sales value",
        "model": "Random Forest Regressor"
    }


# ---------------------------------------------------------
# Model Information
# ---------------------------------------------------------

@app.get("/model-info")
def model_info():
    return {
        "model": "Random Forest Regressor",
        "n_estimators": 50,
        "max_depth": 15,
        "features": 30,
        "prediction_target": "sales",
        "future_safe": True
    }