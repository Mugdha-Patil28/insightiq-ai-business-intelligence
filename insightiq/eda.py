import pandas as pd

def numeric(df):
    return df.select_dtypes("number").drop(columns=[c for c in df if c.endswith("_id")], errors="ignore")

def summary(df):
    return {"rows": len(df), "columns": df.shape[1], "missing": int(df.isna().sum().sum())}

def outliers(df):
    """Count values beyond 1.5 x IQR in each numeric column."""
    n = numeric(df)
    q1, q3 = n.quantile(.25), n.quantile(.75)
    return ((n < q1 - 1.5*(q3-q1)) | (n > q3 + 1.5*(q3-q1))).sum()
