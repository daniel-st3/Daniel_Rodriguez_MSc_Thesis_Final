import pandas as pd
import numpy as np

df = pd.read_csv("data/3_final_modeling_dataset.csv")
col = "retail_sentiment"

if col not in df.columns:
    print("retail_sentiment column MISSING")
    print("columns:", df.columns.tolist())
    raise SystemExit

s = pd.to_numeric(df[col], errors="coerce")

print("rows:", len(df))
print("missing_pct:", float(s.isna().mean()))
print("nunique:", int(s.nunique(dropna=True)))
print("mean:", float(s.mean(skipna=True)))
print("std:", float(s.std(skipna=True)))
print("min/max:", float(s.min(skipna=True)), float(s.max(skipna=True)))
print("pct_zero:", float((s == 0).mean()))
