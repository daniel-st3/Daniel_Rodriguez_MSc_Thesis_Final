from pathlib import Path
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def parse_created_utc(series: pd.Series) -> pd.Series:
    """
    Robust parser:
    - If mostly numeric -> infer unit (s/ms/ns)
    - Else -> parse as datetime string
    Returns timezone-naive datetime.
    """
    s_num = pd.to_numeric(series, errors="coerce")
    frac_num = float(s_num.notna().mean())

    if frac_num >= 0.8:
        med = float(s_num.dropna().median()) if s_num.notna().any() else 0.0
        if med > 1e14:
            unit = "ns"
        elif med > 1e11:
            unit = "ms"
        else:
            unit = "s"
        dt = pd.to_datetime(s_num, unit=unit, utc=True, errors="coerce")
    else:
        dt = pd.to_datetime(series, utc=True, errors="coerce")

    return dt.dt.tz_convert(None)


def main():
    ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = ROOT / "data"

    in_path = DATA_DIR / "raw_reddit_data.csv"
    out_path = DATA_DIR / "2a_reddit_enriched_with_sentiment.csv"

    print(f"Project root: {ROOT}")
    print(f"Loading raw reddit: {in_path}")

    if not in_path.exists():
        raise FileNotFoundError(f"Missing: {in_path}")

    df = pd.read_csv(in_path)
    print(f"Rows loaded: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print("created_utc sample:", df["created_utc"].head(5).tolist() if "created_utc" in df.columns else "MISSING")

    required = ["ticker_mentioned", "title", "selftext", "created_utc"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"raw_reddit_data.csv missing columns: {missing}")

    # Normalize ticker
    df["ticker"] = df["ticker_mentioned"].astype(str).str.upper().str.strip()

    # Parse datetime safely
    df["datetime"] = parse_created_utc(df["created_utc"])
    df["date"] = df["datetime"].dt.normalize()

    # Build full text
    title = df["title"].fillna("").astype(str)
    body = df["selftext"].fillna("").astype(str)
    df["full_text"] = (title + " " + body).str.strip()

    # VADER sentiment
    analyzer = SentimentIntensityAnalyzer()

    def score_text(t: str) -> float:
        if not t:
            return 0.0
        return float(analyzer.polarity_scores(t)["compound"])

    df["vader_compound"] = df["full_text"].apply(score_text)

    # Keep only what we need
    for col in ["subreddit", "score", "num_comments"]:
        if col not in df.columns:
            df[col] = np.nan

    out = df[[
        "date", "ticker", "subreddit", "score", "num_comments",
        "vader_compound", "title", "selftext"
    ]].copy()

    # Drop rows that truly can’t be used
    before = len(out)
    out = out.dropna(subset=["date", "ticker"])
    out = out[out["ticker"].astype(str).str.len() > 0]
    after = len(out)

    print(f"Dropped rows (missing date/ticker): {before - after}")
    print(f"Date non-null pct: {out['date'].notna().mean():.3f}")
    print(f"Sentiment nunique: {out['vader_compound'].nunique(dropna=True)}")
    print("Date sample:", out["date"].head(3).tolist())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Saved enriched reddit -> {out_path}")
    print(f"Rows: {len(out)}")


if __name__ == "__main__":
    main()
