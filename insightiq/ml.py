import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

def monthly(df):
    if not {"order_date", "sales"} <= set(df): raise ValueError("Need order_date and sales columns.")
    d = df.dropna(subset=["order_date", "sales"])
    if d.empty: raise ValueError("No valid dated sales.")
    return d.set_index("order_date").sales.resample("MS").sum()

def _row(hist, month):  # features: last 3 months and season
    return [hist[-1], hist[-2], hist[-3], np.sin(month*np.pi/6), np.cos(month*np.pi/6)]

def forecast(df, horizon=6):
    s = monthly(df)
    if (s != 0).sum() < 18: raise ValueError("Need at least 18 months with sales to forecast.")
    v = list(s.values)
    X = np.array([_row(v[:i], s.index[i].month) for i in range(3, len(v))]); y = np.array(v[3:])
    cut = len(y) - 6  # time-ordered split, never shuffled
    models = {"Linear regression": LinearRegression(),
              "Random forest": RandomForestRegressor(200, random_state=42),
              "XGBoost": XGBRegressor(n_estimators=100, max_depth=2, random_state=42)}
    scores = {"Naive (last month)": mean_absolute_error(y[cut:], X[cut:, 0])}
    for name, m in models.items():
        scores[name] = mean_absolute_error(y[cut:], m.fit(X[:cut], y[:cut]).predict(X[cut:]))
    best = min(scores, key=scores.get)
    model = models[best].fit(X, y) if best in models else None
    dates = pd.date_range(s.index[-1], periods=horizon+1, freq="MS")[1:]
    for d in dates:
        v.append(float(model.predict([_row(v, d.month)])[0]) if model else v[-1])
    return pd.Series(v[-horizon:], index=dates), scores, best

def anomalies(df):
    cols = [c for c in ("sales", "profit") if c in df]
    d = df.dropna(subset=cols) if cols else df.iloc[:0]
    if len(d) < 20: raise ValueError("Need 20+ rows with sales or profit.")
    return d[IsolationForest(contamination=.02, random_state=42).fit_predict(d[cols]) == -1]
