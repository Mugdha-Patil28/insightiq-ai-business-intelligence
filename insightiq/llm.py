"""Optional, any OpenAI-compatible endpoint. Only column names and the question are sent."""
import os, re, requests

def available(): return all(os.getenv(k) for k in ("LLM_URL", "LLM_API_KEY", "LLM_MODEL"))

def to_sql(question, columns, post=requests.post):
    prompt = (f"SQLite table data has columns {list(columns)}. Reply with one SELECT statement only "
              f"that answers: {question}. If impossible, reply NONE.")
    try:
        r = post(os.environ["LLM_URL"], timeout=20, headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
                 json={"model": os.environ["LLM_MODEL"], "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        sql = re.sub(r"```(sql)?", "", r.json()["choices"][0]["message"]["content"]).strip()
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
        raise ValueError(f"LLM unavailable ({type(e).__name__}).")
    if sql.upper() == "NONE": raise ValueError("The data cannot answer this.")
    return sql
