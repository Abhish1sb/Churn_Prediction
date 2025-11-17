# Customer Churn Prediction System

A machine learning project to predict customer churn using Logistic Regression, with a FastAPI backend for real-time predictions.

## Features
- Data cleaning and transformation using Pandas and SQL
- Logistic Regression model for churn prediction
- FastAPI integration for RESTful API deployment

## Tech Stack
Python, Pandas, SQLAlchemy, Scikit-learn, FastAPI, Uvicorn, Joblib

## How to Run
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Run preprocessing: `python src/data_preprocessing.py`
4. Train the model: `python src/train_model.py`
5. Start API: `uvicorn src.predict_api:app --reload`
6. Test at: `http://127.0.0.1:8000/docs`
