import io, pytest, requests
import pandas as pd
from fastapi.testclient import TestClient
from insightiq.api import app
from scripts.prepare_uci import prepare
from streamlit.testing.v1 import AppTest
from insightiq import data, explain, llm, ml, models, query, report, sources

df = data.clean(data.sample())

def test_bad_files():
    for body, name in (("a", "x.txt"), ("a,b\n", "x.csv")):
        with pytest.raises(ValueError): data.load(io.StringIO(body), name)

def test_forecast_and_anomalies():
    fc, scores, best = ml.forecast(df)
    assert len(fc) == 6 and best in scores and len(ml.anomalies(df)) > 0
    with pytest.raises(ValueError): ml.forecast(df.head(2))

@pytest.mark.parametrize("sql", ["DROP TABLE data", "DELETE FROM data", "SELECT 1; DROP TABLE data",
                                 "ATTACH 'a.db' AS a", "PRAGMA table_info(data)"])
def test_unsafe_sql(sql):
    with pytest.raises(ValueError): query.run_sql(df, sql)

def test_assistant():
    assert query.ask(df, "highest profit product?")[1] is not None
    assert query.ask(df, "why is the sky blue")[1] is None

CSV = "observation_date,RSXFS\n" + "".join(f"{d:%Y-%m-%d},{1000+i}\n" for i, d in
      enumerate(pd.date_range("2022-01-01", periods=36, freq="MS")))

class Reply:
    def __init__(self, text=CSV, code=200): self.text, self.status_code = text, code
    def raise_for_status(self): pass

def down(*a, **k): raise requests.ConnectionError("offline")

def test_live_success_then_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("INSIGHTIQ_CACHE", str(tmp_path / "c.csv"))
    with pytest.raises(ValueError): sources.live(down)
    assert sources.live(lambda *a, **k: Reply())[2] is None
    for bad in (down, lambda *a, **k: Reply("", 429), lambda *a, **k: Reply("<html>")):
        d, _, err = sources.live(bad)
        assert len(d) == 36 and err

@pytest.mark.parametrize("page", ["Dashboard", "Data", "Analytics", "Prediction", "Models", "Assistant", "Reports", "Settings"])
@pytest.mark.parametrize("mode", ["demo", "live", "fallback"])
def test_pages(page, mode, tmp_path, monkeypatch):
    cache = tmp_path / "c.csv"
    if mode == "live": cache.write_text(CSV)
    monkeypatch.setenv("INSIGHTIQ_CACHE", str(cache))
    monkeypatch.setenv("INSIGHTIQ_LIVE_URL", "http://127.0.0.1:9")
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    if mode == "demo": at.sidebar.radio[1].set_value("Demo Data")
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception and not at.error

def test_upload_mode_empty():
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.run().sidebar.radio[1].set_value("Upload My Own Dataset").run()
    assert not at.exception

def test_uploaded_data_variants():
    big = data.sample(200_000).to_csv(index=False)
    assert len(data.clean(data.load(io.StringIO(big), "big.csv"))) == 200_000
    other = data.clean(data.load(io.StringIO("name\na\n"), "m.csv"))
    with pytest.raises(ValueError): ml.forecast(other)

def test_real_connection():
    try: r = requests.get(sources.URL, timeout=10); r.raise_for_status()
    except requests.RequestException as e: pytest.skip(f"no live access: {e}")
    assert len(sources.parse(r.text)) > 100

def test_api(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/t.db")
    c = TestClient(app)
    up = lambda body, name="s.csv": {"file": (name, body)}
    body = data.sample().to_csv(index=False)
    assert c.post("/analyze", files=up(body)).json()["rows"] == 3000
    assert len(c.post("/forecast", files=up(body)).json()["forecast"]) == 6
    assert c.post("/analyze", files=up("x", "a.txt")).status_code == 422
    assert c.post("/forecast", files=up("name\na\n")).status_code == 422
    assert c.get("/history").json()[0]["rows"] == 3000

def test_uci_preprocessing():
    raw = pd.DataFrame({"Invoice": ["1", "C2"], "InvoiceDate": ["2011-01-01"]*2, "Quantity": [2, -1],
        "Price": [5.0, 5.0], "Customer ID": [1, 1], "Country": ["UK"]*2, "Description": ["Mug"]*2})
    assert prepare(raw).sales.tolist() == [10.0]

def test_value_churn_segments(tmp_path):
    res = models.train_value(df, "profit")
    assert res["name"] in res["cv"] and models.save(res, "p", tmp_path).exists()
    assert models.train_churn(data.sample_churn())["metrics"]["ROC AUC"] > .6
    seg, score = models.segment(df)
    assert seg.segment.nunique() >= 2 and -1 <= score <= 1
    for fn in (lambda: models.train_churn(df), lambda: models.segment(df.head(3))):
        with pytest.raises(ValueError): fn()

def test_train_button():
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.sidebar.radio[1].set_value("Demo Data")
    at.sidebar.radio[0].set_value("Models").run()
    at.selectbox[0].set_value("Churn").run()
    next(b for b in at.button if b.label == "Train model").click().run()
    assert not at.exception and len(at.metric) == 1

@pytest.mark.parametrize("task", ["sales", "churn"])
def test_shap(task):
    res = models.train_churn(data.sample_churn()) if task == "churn" else models.train_value(df, task)
    if not res["name"].startswith("Baseline"):
        overall, local = explain.explain(res, res["X"].head(1))
        assert len(overall) and len(local)

def test_report():
    sec = report.sections(df, "Demo Data")
    assert report.pdf(sec).startswith(b"%PDF") and "Limitations" in report.csv(sec)
    assert query.ask(df, "why did sales decrease?")[0]

def test_llm(monkeypatch):
    for k in ("LLM_URL", "LLM_API_KEY", "LLM_MODEL"): monkeypatch.setenv(k, "x")
    class R:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "```sql\nDROP TABLE data\n```"}}]}
    sql = llm.to_sql("q", ["a"], post=lambda *a, **k: R())
    with pytest.raises(ValueError): query.run_sql(df, sql)
    with pytest.raises(ValueError): llm.to_sql("q", ["a"], post=down)
