"""Live data: US Census retail sales (RSXFS) via FRED. Monthly, revised, no API key."""
import io, os, time, pandas as pd, requests

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=RSXFS"

def parse(text):
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] != 2 or "RSXFS" not in df: raise ValueError("unexpected columns from source")
    df.columns = ["order_date", "sales"]
    df["order_date"] = pd.to_datetime(df.order_date, errors="coerce")
    df["sales"] = pd.to_numeric(df.sales, errors="coerce")
    df = df.dropna().sort_values("order_date").reset_index(drop=True)
    if len(df) < 18 or (df.sales <= 0).any(): raise ValueError("source data failed validation")
    return df

def live(get=requests.get):
    """Return (data, fetched_at_epoch, error). Never returns demo data."""
    url = os.getenv("INSIGHTIQ_LIVE_URL", URL)
    cache = os.getenv("INSIGHTIQ_CACHE", os.path.join(os.path.dirname(__file__), "..", "data", "live_cache.csv"))
    try:
        r = get(url, timeout=10)
        if r.status_code == 429: raise ValueError("rate limit reached")
        r.raise_for_status()
        df = parse(r.text)
    except (requests.RequestException, ValueError) as e:
        try:
            with open(cache) as f: return parse(f.read()), os.path.getmtime(cache), str(e)
        except (OSError, ValueError):
            raise ValueError(f"Live data unavailable: {e}")
    try:
        with open(cache, "w") as f: f.write(r.text)
    except OSError: pass  # read-only host: still usable
    return df, time.time(), None
