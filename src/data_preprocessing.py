import pandas as pd
from sqlalchemy import create_engine

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def clean_data(df):
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].mean(), inplace=True)

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df = pd.get_dummies(df, drop_first=True)

    return df

def save_to_sql(df, db_name="churn_data.db"):
    engine = create_engine(f"sqlite:///{db_name}")
    df.to_sql("customer_data", con=engine, if_exists="replace", index=False)
    print("✅ Data saved to SQLite database")

if __name__ == "__main__":
    df = load_data("../data/Telco-Customer-Churn.csv")
    df = clean_data(df)
    save_to_sql(df)
