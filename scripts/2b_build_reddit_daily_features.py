from pathlib import Path
import pandas as pd


def main():
    ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = ROOT / "data"

    in_path = DATA_DIR / "2a_reddit_enriched_with_sentiment.csv"
    out_path = DATA_DIR / "2b_reddit_daily_features.csv"

    print(f"Project root: {ROOT}")
    print(f"Loading enriched reddit: {in_path}")

    if not in_path.exists():
        raise FileNotFoundError(f"Missing {in_path}. Run 2a first.")

    df = pd.read_csv(in_path)
    print(f"Rows loaded: {len(df)}")

    if len(df) == 0:
        print("ERROR: 2a file is empty. Fix 2a first.")
        df_out = pd.DataFrame(
            columns=["date", "ticker", "retail_sentiment", "n_retail_posts"]
        )
    else:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
        df["vader_compound"] = pd.to_numeric(df["vader_compound"], errors="coerce")

        # Daily aggregation
        df_out = df.groupby(["date", "ticker"], as_index=False).agg(
            retail_sentiment=("vader_compound", "mean"),
            n_retail_posts=(
                "vader_compound",
                "size",
            ),  # count posts, even if sentiment NaN
        )

    df_out.to_csv(out_path, index=False)
    print(f"Saved reddit daily features -> {out_path}")
    print(f"Rows: {len(df_out)}")

    if len(df_out):
        print("n_retail_posts nunique:", df_out["n_retail_posts"].nunique())
        print("retail_sentiment nunique:", df_out["retail_sentiment"].nunique())
        print("\nTop tickers by posts:")
        print(
            df_out.groupby("ticker")["n_retail_posts"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .to_string()
        )


if __name__ == "__main__":
    main()
