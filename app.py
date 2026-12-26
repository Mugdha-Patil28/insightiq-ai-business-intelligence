import time, pandas as pd, plotly.express as px, streamlit as st
from insightiq import data, eda, explain, llm, ml, models, query, report, sources

st.set_page_config("InsightIQ", "📊", layout="wide")
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = ["#4F46E5"]
st.markdown("""<style>
.stApp {background:#F6F7FB}
.block-container {max-width:1200px;padding-top:3.5rem}
[data-testid=stSidebar] {background:#fff;border-right:1px solid #E5E7EB}
.hero {background:linear-gradient(120deg,#312E81,#4F46E5 60%,#0EA5E9);border-radius:18px;padding:28px 32px;margin-bottom:20px}
.hero h1 {color:#fff;margin:0;padding:0;font-size:2rem}
.hero p {color:#E0E7FF;margin:6px 0 0}
[data-testid=stMetric] {background:#fff;border:1px solid #E5E7EB;border-top:4px solid #4F46E5;border-radius:14px;padding:18px;box-shadow:0 6px 18px #1E1B4B0F}
[data-testid=stMetric] * {color:#111827}
[data-testid=stPlotlyChart] {background:#fff;border:1px solid #E5E7EB;border-radius:14px;overflow:hidden}
.stButton button,.stDownloadButton button {border-radius:10px;font-weight:600}
</style>
<div class="hero"><h1>InsightIQ</h1><p>Transform business data into intelligent decisions.</p></div>""", unsafe_allow_html=True)
st.sidebar.markdown("## 📊 InsightIQ")
ICONS = dict(zip(["Dashboard", "Data", "Analytics", "Prediction", "Models", "Assistant", "Reports", "Settings"],
                 ["🏠", "🗂️", "📈", "🔮", "🧠", "💬", "📄", "⚙️"]))
page = st.sidebar.radio("Navigate", ["Dashboard", "Data", "Analytics", "Prediction", "Models", "Assistant", "Reports", "Settings"], format_func=lambda p: f"{ICONS[p]}  {p}")
source = st.sidebar.radio("Data source", ["Live Data", "Demo Data", "Upload My Own Dataset"])
live = st.cache_data(ttl=6*3600, show_spinner="Fetching live data...")(sources.live)
if st.sidebar.button("Refresh"): st.cache_data.clear()
error, fetched, status = None, time.time(), ""
try:
    if source == "Live Data":
        try:
            df, fetched, error = live()
            status = "Cached copy (stale)" if error else "Fetched"
            if error: st.cache_data.clear(); st.warning(f"Refresh failed ({error}). Showing saved live data.")
        except ValueError as e:
            error, source, status = str(e), "Demo Data", "Simulated"
            st.warning(f"{e}. Switched to SYNTHETIC demo data.")
            df = data.sample()
    elif source == "Demo Data":
        df, status = data.sample(), "Simulated"
        st.info("Synthetic demo data, not a real company.")
    else:
        up = st.sidebar.file_uploader("CSV or Excel", ["csv", "xlsx"])
        if not up: st.info("Upload a file to begin."); st.stop()
        df, status = data.load(up, up.name), "Uploaded file"
    df = data.clean(df)
except ValueError as e: st.error(str(e)); st.stop()
is_live = source == "Live Data"
st.sidebar.caption(f"Source: {source}  \nStatus: {status}  \nLast update: "
    f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(fetched))}  \nRecords: {len(df):,}  \nError: {error or 'none'}")
if is_live: st.caption(f"U.S. Census Bureau via FRED, RSXFS. Monthly, seasonally adjusted, USD millions, revisable. "
    f"Latest month: {df.order_date.max():%b %Y}.")

st.subheader(f"{ICONS[page]} {page}")
try:
    if page == "Dashboard":
        if is_live:
            k = {"Latest month (USD m)": df.sales.iloc[-1],
                 "Change on year ago (%)": (df.sales.iloc[-1] / df.sales.iloc[-13] - 1) * 100}
        else: k = data.kpis(df)
        for col, (n, v) in zip(st.columns(len(k)), k.items()): col.metric(n, f"{v:,.1f}" if "%" in n else f"{v:,.0f}")
        if {"order_date", "sales"} <= set(df):
            st.plotly_chart(px.area(ml.monthly(df), title="Monthly sales").update_layout(showlegend=False))
        dims = [d for d in ("region", "product") if {d, "sales"} <= set(df)]
        if dims:
            for col, dim in zip(st.columns(len(dims)), dims):
                t = df.groupby(dim, as_index=False).sales.sum().nlargest(10, "sales")
                col.plotly_chart(px.bar(t, x=dim, y="sales", title=f"Sales by {dim}"))
    elif page == "Data":
        st.dataframe(df.head(100)); st.write("Missing values", df.isna().sum())
        st.dataframe(df.describe())
        st.download_button("Download cleaned CSV", df.to_csv(index=False), "cleaned.csv")
    elif page == "Analytics":
        k = eda.summary(df)
        for col, (n, v) in zip(st.columns(3), k.items()): col.metric(n.title(), f"{v:,}")
        num = eda.numeric(df)
        if num.shape[1] == 0: st.warning("No numeric columns to analyse.")
        else:
            c = st.selectbox("Column", num.columns)
            st.plotly_chart(px.histogram(df, x=c, title="Distribution"))
            st.write("Outliers (IQR rule)", eda.outliers(df))
            if num.shape[1] > 1: st.plotly_chart(px.imshow(num.corr(), text_auto=".2f", title="Correlation"))
            cats = [x for x in ("region", "product") if x in df]
            if cats:
                g = st.selectbox("Compare by", cats)
                st.plotly_chart(px.box(df, x=g, y=c))
    elif page == "Prediction":
        fc, scores, best = ml.forecast(df)
        st.plotly_chart(px.line(fc, title=f"6-month forecast ({best})"))
        st.write("Holdout error (MAE, lower is better)", scores)
        st.caption("Model chosen on the last 6 months, so this error is optimistic.")
        if is_live:
            st.subheader("Unusual month-on-month changes (%)")
            odd = ml.anomalies(df.assign(sales=df.sales.pct_change() * 100))
            st.dataframe(odd.rename(columns={"sales": "change_pct"}))
        else: st.subheader("Unusual transactions"); st.dataframe(ml.anomalies(df))
    elif page == "Models":
        task = st.selectbox("Task", ["Sales", "Profit", "Churn", "Customer segments"])
        if task == "Customer segments":
            seg, score = models.segment(df)
            st.write(f"Silhouette score: {score:.2f} (closer to 1 means clearer groups)")
            st.dataframe(seg.groupby("segment").mean().round(1))
        else:
            d = df
            if task == "Churn" and source == "Demo Data":
                d = data.sample_churn(); st.info("Using synthetic labelled customers.")
            key = f"{task}-{source}-{int(pd.util.hash_pandas_object(d).sum())}"
            if st.button("Train model"):
                with st.spinner("Training..."):
                    res = models.train_churn(d) if task == "Churn" else models.train_value(d, task.lower())
                models.save(res, task.lower()); st.session_state[key] = res
            res = st.session_state.get(key)
            if res:
                st.write(f"Best in cross-validation: {res['name']}", res["metrics"])
                st.caption("Metrics are from held-out rows. A weak R2 means these features explain little.")
                X = res["X"]
                row = {c: (st.number_input(c, value=float(X[c].median())) if X[c].dtype.kind in "if"
                           else st.selectbox(c, sorted(X[c].dropna().unique()))) for c in X}
                one = pd.DataFrame([row])
                if task == "Churn": st.metric("Churn probability", f"{res['model'].predict_proba(one)[0, 1]:.0%}")
                else: st.metric(f"Predicted {task.lower()} per order", f"{res['model'].predict(one)[0]:,.2f}")
                st.subheader("Why this prediction")
                overall, local = explain.explain(res, one)
                st.plotly_chart(px.bar(overall[::-1], orientation="h", title="What matters overall"))
                st.plotly_chart(px.bar(local[::-1], orientation="h", title="What pushed this one up (+) or down (-)"))
                st.caption("Positive bars raise the prediction (for churn, the risk). This explains the model, not cause and effect.")
    elif page == "Reports":
        sec = report.sections(df, source)
        for h, lines in sec.items():
            st.subheader(h)
            for x in lines: st.text(x)
        st.download_button("Download PDF", report.pdf(sec), "report.pdf")
        st.download_button("Download CSV", report.csv(sec), "report.csv")
    elif page == "Settings":
        st.write("LLM assistant:", "configured" if llm.available() else "not configured (rule-based mode)")
        st.write("Set LLM_URL, LLM_API_KEY and LLM_MODEL as environment variables. See .env.example.")
        if st.button("Clear cached data"): st.cache_data.clear(); st.success("Cache cleared.")
    else:
        use = llm.available() and st.toggle("Use LLM (sends column names and your question)")
        q = st.text_input("Ask about your data", "Which region has the highest sales?")
        if use and st.button("Ask LLM"):
            sql = llm.to_sql(q, df.columns); st.code(sql, "sql")
            text, table = "Query result:", query.run_sql(df, sql)
        else: text, table = query.ask(df, q)
        st.write(text)
        if table is not None: st.dataframe(table)
except ValueError as e: st.warning(str(e))
