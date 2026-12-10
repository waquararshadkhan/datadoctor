"""Builds sample_data/messy_orders.csv: a deliberately messy sales export for the demo.

The mess mirrors what real exports look like: ₹ signs and commas in numbers, three date
formats, 'NA' / '-' placeholders, city names in different cases, stray spaces, duplicates.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 600
cities = ["Delhi", "Mumbai", "Bengaluru", "Hyderabad", "Pune", "Jaipur"]
cats = ["Electronics", "Home", "Fashion", "Grocery", "Beauty"]

dates = pd.Timestamp("2026-07-01") + pd.to_timedelta(rng.integers(0, 120, n), unit="D")
fmt = rng.choice(["%d-%m-%Y", "%Y/%m/%d", "%d %b %Y"], n)
qty = rng.integers(1, 6, n)
price = rng.choice([199, 349, 499, 899, 1299, 2499, 4999], n)
rev = qty * price

df = pd.DataFrame({
    "order_id": [f"ORD{10000 + i}" for i in range(n)],
    "order_date": [d.strftime(f) for d, f in zip(dates, fmt)],
    "city": rng.choice(cities, n),
    "category": rng.choice(cats, n),
    "quantity": qty.astype(object),
    "unit_price": [f"₹{p:,}" for p in price],
    "revenue": [f"₹{r:,}" for r in rev],
    "customer_rating": rng.choice(["1", "2", "3", "4", "5"], n, p=[.05, .08, .2, .37, .3]),
})

# inconsistent labels + stray spaces
idx = rng.choice(n, 90, replace=False)
df.loc[idx[:30], "city"] = df.loc[idx[:30], "city"].str.lower()
df.loc[idx[30:55], "city"] = df.loc[idx[30:55], "city"].str.upper()
df.loc[idx[55:90], "category"] = "  " + df.loc[idx[55:90], "category"] + " "
# hidden nulls
for col, k in [("customer_rating", 70), ("city", 18), ("quantity", 12)]:
    j = rng.choice(n, k, replace=False)
    df.loc[j, col] = rng.choice(["NA", "-", "", "null"], k)
# an entry error
df.loc[rng.choice(n, 3, replace=False), "revenue"] = "₹9,99,999"
# duplicates (system exported some rows twice)
df = pd.concat([df, df.sample(25, random_state=1)]).sample(frac=1, random_state=2)

out = Path(__file__).parent / "sample_data"
out.mkdir(exist_ok=True)
df.to_csv(out / "messy_orders.csv", index=False)
print(len(df), "rows ->", out / "messy_orders.csv")
