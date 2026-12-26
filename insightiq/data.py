import numpy as np, pandas as pd

def load(file, name, max_mb=20):
    if getattr(file, "size", 0) > max_mb * 1e6: raise ValueError(f"File exceeds {max_mb} MB.")
    ext = name.lower().rsplit(".", 1)[-1]
    if ext not in ("csv", "xlsx"): raise ValueError("Upload a CSV or XLSX file.")
    try: df = pd.read_csv(file) if ext == "csv" else pd.read_excel(file)
    except Exception as e: raise ValueError(f"Could not read file: {e}")
    if df.empty: raise ValueError("The dataset has no rows.")
    return df

def clean(df):
    """Normalise names, parse dates, drop duplicates. Missing values are kept, not invented."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if df.columns.duplicated().any(): raise ValueError("Duplicate column names.")
    for c in df.columns:
        if "date" in c: df[c] = pd.to_datetime(df[c], errors="coerce")
    return df.drop_duplicates().reset_index(drop=True)

def kpis(df):
    out = {"Records": len(df)}
    for col, label in (("sales", "Total sales"), ("profit", "Total profit")):
        if col in df and pd.api.types.is_numeric_dtype(df[col]): out[label] = float(df[col].sum())
    if {"order_id", "sales"} <= set(df) and "Total sales" in out:
        out["Avg order value"] = out["Total sales"] / max(df.order_id.nunique(), 1)
    if "customer_id" in df: out["Customers"] = int(df.customer_id.nunique())
    return out

def sample(n=3000, seed=42):
    """SYNTHETIC demo data, not from any real company."""
    r = np.random.default_rng(seed)
    d = pd.Timestamp("2023-01-01") + pd.to_timedelta(r.integers(0, 1095, n), "D")
    s = r.gamma(3, 80, n) * (1 + .3 * np.isin(d.month, [10, 11, 12]))
    return pd.DataFrame({"order_id": range(n), "order_date": d, "customer_id": r.integers(1, 500, n),
        "region": r.choice(["North", "South", "East", "West"], n),
        "product": r.choice(["Laptop", "Phone", "Desk", "Chair"], n),
        "sales": s.round(2), "profit": (s * r.normal(.18, .1, n)).round(2)})

def sample_churn(n=1000, seed=42):
    """SYNTHETIC labelled customers for the churn demo."""
    r = np.random.default_rng(seed)
    t, o, c = r.integers(1, 61, n), r.poisson(8, n), r.poisson(1, n)
    p = 1 / (1 + np.exp(-(.8*c - .05*t - .12*o + .8)))
    return pd.DataFrame({"tenure_months": t, "orders": o, "complaints": c, "churn": (r.random(n) < p).astype(int)})
