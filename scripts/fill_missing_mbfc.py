# scripts/fill_missing_mbfc.py

import pandas as pd
from pathlib import Path

# load the CSV we already matched
ROOT_DIR = Path(__file__).parent.parent
input_csv = ROOT_DIR / "data" / "publisher_biases_mbfc.csv"

print(f"📂 Loading publishers from: {input_csv.resolve()}")
df = pd.read_csv(input_csv, dtype=str)

# sanity check for the column
if "MBFC_Bias" not in df.columns:
    raise KeyError("CSV does not have an 'MBFC_Bias' column.")

# find the rows missing a label
is_blank = df["MBFC_Bias"].isna() | (df["MBFC_Bias"].str.strip() == "")
missing_df = df[is_blank].copy()

if missing_df.empty:
    print("✅ No missing MBFC_Bias entries—nothing to fill.")
    exit(0)

print(f"⚠️  Found {len(missing_df)} publishers with missing MBFC_Bias.\n")

# allowed labels:
allowed_labels = {
    "Left",
    "Left-Center",
    "Least Biased",
    "Right-Center",
    "Right",
    "Questionable",
    "Pro-Science",
}

# prompt the user for each blank entry
for idx, row in missing_df.iterrows():
    pub = row["Publisher"]
    cat = row["Category"]
    while True:
        raw = input(
            f"Enter MBFC_Bias for “{pub}” (Category: {cat})\n"
            f"  Options: {', '.join(sorted(allowed_labels))}\n"
            f"  → "
        ).strip()
        if raw == "":
            print("   ✖️  You must type one of the allowed labels (cannot be blank).")
            continue
        if raw not in allowed_labels:
            print(
                f"   ✖️  “{raw}” is not in the allowed list. Please choose exactly one of:"
            )
            print("      ", ", ".join(sorted(allowed_labels)))
            continue

        # got a valid answer
        df.at[idx, "MBFC_Bias"] = raw
        break

# show any leftovers (hopefully none)
still_blank = (df["MBFC_Bias"].isna()) | (df["MBFC_Bias"].str.strip() == "")
if still_blank.any():
    print("\n⚠️  WARNING: Some MBFC_Bias entries are still blank:")
    print(df.loc[still_blank, ["Publisher", "Category"]])
    print("\nPlease re-run the script to fill the remaining blanks.")
else:
    print("\n✅ All missing MBFC_Bias entries have been filled by the user.")

# overwrite the file with the manual fills
df.to_csv(input_csv, index=False, encoding="utf-8")
print(f"\n✅  Updated CSV saved to:\n   {input_csv.resolve()}")
