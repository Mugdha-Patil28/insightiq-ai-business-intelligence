# Data
## Sample: data/sample_sales.csv
Synthetic (seed 42), not from any company.

| Column | Meaning |
|---|---|
| order_id | Transaction ID |
| order_date | Order date |
| customer_id | Customer ID |
| region | Sales region (country in the UCI data) |
| product | Product name |
| sales | Sale value |
| profit | Profit (synthetic only; UCI has none) |

## Public historical dataset: UCI Online Retail II
Chen, D. (2019). DOI 10.24432/C5CG6D. Licence CC BY 4.0. A UK online retailer, 2009 to 2011.
1. Download from https://archive.ics.uci.edu/dataset/502/online+retail+ii
2. `python scripts/prepare_uci.py online_retail_II.xlsx`
3. Upload `data/uci_retail.csv` in the app.

Preprocessing removes duplicates, cancellations and non-positive quantity or price, then keeps the newest 150,000 rows.
