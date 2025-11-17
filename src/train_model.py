import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

def load_data_from_sql(db_name="churn_data.db"):
    engine = create_engine(f"sqlite:///{db_name}")
    df = pd.read_sql("SELECT * FROM customer_data", con=engine)
    return df

def train_model(df):
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("✅ Model trained successfully")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "../models/churn_model.pkl")
    print("💾 Model saved to ../models/churn_model.pkl")

if __name__ == "__main__":
    df = load_data_from_sql()
    train_model(df)
