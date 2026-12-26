import io, pandas as pd
from xml.sax.saxutils import escape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate
from insightiq import data, ml

def sections(df, source):
    """Every statement is computed from df; missing analyses say why."""
    k = {} if source == "Live Data" else data.kpis(df)
    out = {"Executive summary": [f"Source: {source}. Records analysed: {len(df):,}."],
           "Business KPIs": [f"{n}: {v:,.2f}" for n, v in k.items()] or ["See trends (monthly national series)."]}
    advice = []
    try:
        s = ml.monthly(df)
        a, b = s.iloc[-3:].sum(), s.iloc[-6:-3].sum()
        out["Trends"] = [f"Last 3 months vs previous 3: {(a/b-1)*100:+.1f}% (latest month may be partial)."] if len(s) >= 6 and b else ["Not enough history."]
        fc, scores, best = ml.forecast(df)
        out["Predictions"] = [f"{d:%b %Y}: {v:,.0f}" for d, v in fc.items()] + [f"Model: {best}, holdout MAE {scores[best]:,.0f}."]
        if len(s) >= 6 and a < b: advice.append("Sales fell recently: compare products and regions to find where.")
    except ValueError as e: out["Predictions"] = [str(e)]
    try: out["Anomalies"] = [f"{len(ml.anomalies(df))} unusual rows flagged (the method flags about 2% by design)."]
    except ValueError as e: out["Anomalies"] = [str(e)]
    for dim in ("region", "product"):
        if {dim, "profit"} <= set(df) and source != "Live Data":
            t = df.groupby(dim).profit.sum()
            if len(t): advice.append(f"Review {dim} '{t.idxmin()}', which has the lowest total profit.")
    out["Recommendations"] = advice or ["No rule-based recommendation for this data."]
    out["Limitations"] = ["Rule-based findings are not causal. Forecast error is optimistic and gives no interval."
                          + (" Demo data is synthetic." if source == "Demo Data" else "")]
    return out

def pdf(sec):
    buf, st = io.BytesIO(), getSampleStyleSheet()
    flow = [Paragraph("InsightIQ Management Report", st["Title"])]
    for h, lines in sec.items():
        flow += [Paragraph(h, st["Heading2"])] + [Paragraph(escape(x), st["BodyText"]) for x in lines]
    SimpleDocTemplate(buf).build(flow)
    return buf.getvalue()

def csv(sec):
    return pd.DataFrame([(h, x) for h, v in sec.items() for x in v], columns=["section", "finding"]).to_csv(index=False)
