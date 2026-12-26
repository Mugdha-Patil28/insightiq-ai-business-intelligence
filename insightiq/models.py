import joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, recall_score, roc_auc_score, silhouette_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

def _search(X, y, candidates, cv, scoring):
    """Tune each candidate with cross-validation on training data only."""
    num = list(X.select_dtypes("number").columns); cat = [c for c in X if c not in num]
    prep = ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=30), cat)])
    fits = {n: GridSearchCV(Pipeline([("prep", prep), ("model", m)]), g, cv=cv, scoring=scoring).fit(X, y)
            for n, (m, g) in candidates.items()}
    best = max(fits, key=lambda n: fits[n].best_score_)
    return best, fits[best].best_estimator_, {n: float(f.best_score_) for n, f in fits.items()}

def train_value(df, target):
    """Predict sales or profit per transaction from region, product and month."""
    feats = [c for c in ("region", "product") if c in df]
    if target not in df or "order_date" not in df or not feats:
        raise ValueError(f"Need order_date, {target} and region or product.")
    d = df.dropna(subset=["order_date", target]).sort_values("order_date").tail(20000)
    if len(d) < 200: raise ValueError("Need at least 200 complete rows.")
    X = d[feats].astype(str).assign(month=d.order_date.dt.month); y = d[target]
    cut = int(len(d) * .8)
    best, model, cv = _search(X[:cut], y[:cut], {
        "Baseline (mean)": (DummyRegressor(), {}),
        "Random forest": (RandomForestRegressor(50, random_state=42), {"model__max_depth": [3, 6]}),
        "XGBoost": (XGBRegressor(n_estimators=60, random_state=42), {"model__max_depth": [2, 3]})},
        TimeSeriesSplit(3), "neg_mean_absolute_error")
    pred = model.predict(X[cut:])
    return {"model": model, "name": best, "cv": cv, "X": X,
            "metrics": {"MAE": float(mean_absolute_error(y[cut:], pred)), "R2": float(r2_score(y[cut:], pred))}}

def train_churn(df, target="churn"):
    """Expects one row per customer and a 0/1 churn column."""
    if target not in df or set(df[target].dropna().unique()) != {0, 1}:
        raise ValueError("Need a 'churn' column containing both 0 and 1.")
    d = df.dropna(subset=[target])
    X = d.drop(columns=[c for c in d if c == target or c.endswith("_id") or "date" in c])
    y = d[target].astype(int)
    if y.value_counts().min() < 20 or X.shape[1] == 0: raise ValueError("Need 20+ rows per class and some features.")
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    best, model, cv = _search(Xa, ya, {
        "Baseline": (DummyClassifier(), {}),
        "Random forest": (RandomForestClassifier(60, class_weight="balanced", random_state=42), {"model__max_depth": [3, 6]}),
        "XGBoost": (XGBClassifier(n_estimators=60, random_state=42), {"model__max_depth": [2, 3]})},
        StratifiedKFold(3, shuffle=True, random_state=42), "roc_auc")
    return {"model": model, "name": best, "cv": cv, "X": X, "metrics": {
        "ROC AUC": float(roc_auc_score(yb, model.predict_proba(Xb)[:, 1])),
        "Recall": float(recall_score(yb, model.predict(Xb)))}}

def segment(df):
    """Recency, frequency, monetary clustering; k chosen by silhouette score."""
    if not {"customer_id", "order_id", "order_date", "sales"} <= set(df):
        raise ValueError("Need customer_id, order_id, order_date and sales.")
    d = df.dropna(subset=["customer_id", "order_date", "sales"])
    if d.customer_id.nunique() < 20: raise ValueError("Need at least 20 customers.")
    r = d.groupby("customer_id").agg(last=("order_date", "max"), frequency=("order_id", "nunique"), monetary=("sales", "sum"))
    r["recency_days"] = (d.order_date.max() - r.pop("last")).dt.days
    X = make_pipeline(StandardScaler()).fit_transform(np.log1p(r.clip(lower=0)))
    runs = {k: KMeans(k, n_init=10, random_state=42).fit_predict(X) for k in range(2, 7)}
    scores = {k: silhouette_score(X, v, sample_size=min(len(X), 3000), random_state=42) for k, v in runs.items()}
    k = max(scores, key=scores.get)
    return r.assign(segment=runs[k]), float(scores[k])

def save(result, name, folder="models"):
    Path(folder).mkdir(exist_ok=True)
    path = Path(folder) / f"{name}.joblib"; joblib.dump(result["model"], path)
    return path
