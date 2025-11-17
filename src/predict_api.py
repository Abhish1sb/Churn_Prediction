from fastapi import FastAPI
import pandas as pd
import joblib

app = FastAPI(title="Customer Churn Prediction API")

model = joblib.load("../models/churn_model.pkl")

@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running 🚀"}

@app.post("/predict")
def predict(customer_data: dict):
    df = pd.DataFrame([customer_data])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]
    return {
        "churn_prediction": int(prediction),
        "churn_probability": round(float(probability), 3)
    }
