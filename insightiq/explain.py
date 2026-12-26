import numpy as np, pandas as pd, shap

def explain(result, row):
    """Return (global importance, contributions for one row)."""
    pipe = result["model"]; prep, model = pipe["prep"], pipe["model"]
    if type(model).__name__.startswith("Dummy"): raise ValueError("The baseline won, so there are no features to explain.")
    dense = lambda X: np.asarray(getattr(prep.transform(X), "toarray", lambda: prep.transform(X))(), dtype=float)
    ex = shap.TreeExplainer(model)
    def values(X):
        v = np.asarray(ex.shap_values(dense(X)))
        return v[..., 1] if v.ndim == 3 else v
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    overall = pd.Series(np.abs(values(result["X"].head(200))).mean(0), names).nlargest(10)
    one = pd.Series(values(row)[0], names)
    return overall, one[one.abs().nlargest(10).index]
