import pandas as pd

def encode_input(data_dict, ref_df):
    df = pd.DataFrame([data_dict])
    df = df.reindex(columns=ref_df.columns.drop("Churn"), fill_value=0)
    return df
