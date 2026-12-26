import sqlite3, pandas as pd

ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}

def run_sql(df, sql):
    """Query a throwaway in-memory copy; SQLite itself denies anything but reads."""
    con = sqlite3.connect(":memory:")
    try:
        df.to_sql("data", con, index=False)
        con.set_authorizer(lambda a, *_: sqlite3.SQLITE_OK if a in ALLOWED else sqlite3.SQLITE_DENY)
        cur = con.execute(sql)  # rejects multiple statements
        if not cur.description: raise ValueError("Only SELECT queries are allowed.")
        return pd.DataFrame(cur.fetchmany(1000), columns=[c[0] for c in cur.description])
    except (sqlite3.Error, sqlite3.Warning) as e: raise ValueError(f"Query rejected: {e}")
    finally: con.close()

def ask(df, question):
    """Rule-based fallback: no LLM or API key needed."""
    q = question.lower()
    metric = "profit" if "profit" in q else "sales"
    if any(w in q for w in ("why", "trend", "decrease", "improve")):
        from insightiq import report
        sec = report.sections(df, "current data")
        keys = ["Recommendations"] if "improve" in q else ["Trends", "Predictions"]
        note = " The data shows what changed, not why." if "why" in q else ""
        return "  \n".join(x for k in keys for x in sec.get(k, [])) + note, None
    dim = next((d for d in ("product", "region") if d in q), None)
    if not dim or metric not in df or dim not in df:
        return "I can't answer that yet. Try: which product or region has the highest sales or profit?", None
    order = "ASC" if any(w in q for w in ("lowest", "worst", "least")) else "DESC"
    t = run_sql(df, f"SELECT {dim}, SUM({metric}) AS total FROM data WHERE {dim} IS NOT NULL GROUP BY {dim} ORDER BY total {order}")
    if t.empty: return "There is not enough data.", None
    return f"{t.iloc[0, 0]} ranks first with total {metric} of {t.iloc[0, 1]:,.2f}.", t
