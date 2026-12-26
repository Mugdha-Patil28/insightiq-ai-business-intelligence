"""Usage: python scripts/prepare_uci.py online_retail_II.xlsx  -> data/uci_retail.csv"""
import sys, pandas as pd

def prepare(df):
    df = df.dropna(subset=["InvoiceDate", "Quantity", "Price"]).drop_duplicates()
    cancelled = df.Invoice.astype(str).str.startswith("C")
    df = df[~cancelled & (df.Quantity > 0) & (df.Price > 0)]
    return pd.DataFrame({"order_id": df.Invoice, "order_date": df.InvoiceDate, "customer_id": df["Customer ID"],
        "region": df.Country, "product": df.Description, "sales": (df.Quantity * df.Price).round(2)})

if __name__ == "__main__":
    sheets = pd.read_excel(sys.argv[1], sheet_name=None)
    out = prepare(pd.concat(sheets.values()))
    # Keep the newest rows so the file stays under the 20 MB upload limit.
    out.sort_values("order_date").tail(150_000).to_csv("data/uci_retail.csv", index=False)
