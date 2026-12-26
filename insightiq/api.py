from fastapi import FastAPI, HTTPException, UploadFile
from insightiq import data, db, eda, ml, sources

app = FastAPI(title="InsightIQ API")

def read(file):
    try: return data.clean(data.load(file.file, file.filename, max_mb=20))
    except ValueError as e: raise HTTPException(422, str(e))

@app.get("/health")
def health(): return {"status": "ok"}

@app.post("/analyze")
def analyze(file: UploadFile):
    if (file.size or 0) > 20e6: raise HTTPException(413, "File exceeds 20 MB.")
    df = read(file); db.log(file.filename, len(df))
    return {**eda.summary(df), "kpis": data.kpis(df)}

@app.post("/forecast")
def forecast(file: UploadFile):
    if (file.size or 0) > 20e6: raise HTTPException(413, "File exceeds 20 MB.")
    try: fc, scores, best = ml.forecast(read(file))
    except ValueError as e: raise HTTPException(422, str(e))
    return {"model": best, "mae": scores, "forecast": {str(d.date()): v for d, v in fc.items()}}

@app.get("/live")
def live():
    try: df, fetched, error = sources.live()
    except ValueError as e: raise HTTPException(503, str(e))
    return {"latest_month": str(df.order_date.iloc[-1].date()), "sales_usd_millions": float(df.sales.iloc[-1]),
            "fetched_at_epoch": fetched, "stale": bool(error), "error": error}

@app.get("/history")
def history(): return db.history()
