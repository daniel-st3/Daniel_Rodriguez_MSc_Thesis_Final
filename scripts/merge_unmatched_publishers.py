# scripts/merge_unmatched_publishers.py

import pandas as pd
from pathlib import Path

# paths
article_counts_path = Path("data") / "publisher_article_counts.csv"
bias_lookup_path = Path("data") / "publisher_biases_mbfc.csv"
output_path = Path("data") / "publisher_biases_complete.csv"

# load both CSVs
df_counts = pd.read_csv(article_counts_path, dtype=str)
df_bias = pd.read_csv(bias_lookup_path, dtype=str)

# compare publisher names
counts_publishers = set(df_counts["Publisher"].str.strip())
bias_publishers = set(df_bias["Publisher"].str.strip())

# find those present in counts but missing from bias lookup
unmatched = sorted(counts_publishers - bias_publishers)
print(
    f"ℹ️  Found {len(unmatched)} publishers in article_counts.csv that are missing from publisher_biases_mbfc.csv\n"
)
for name in unmatched:
    print("  -", name)
print()

# build a dataframe for the missing rows so we can append blanks
df_unmatched = pd.DataFrame(
    {
        "Publisher": unmatched,
        "MBFC_Bias": "",  # leave blank so you can fill by hand later
    }
)

# keep any extra columns so the concat lines up
for col in df_bias.columns:
    if col not in df_unmatched.columns:
        df_unmatched[col] = ""

# match the column order
df_unmatched = df_unmatched[df_bias.columns]

# glue them together
df_complete = pd.concat([df_bias, df_unmatched], ignore_index=True)

# save the updated lookup
df_complete.to_csv(output_path, index=False)
print(f"✅  Combined bias lookup saved to:\n   {output_path.resolve()}\n")
print("▶️  Now open that CSV and fill in each blank MBFC_Bias by hand.")
