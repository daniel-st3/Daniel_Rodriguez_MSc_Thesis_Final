from pathlib import Path
import pandas as pd
import numpy as np


# ----------------------------
# Helpers
# ----------------------------
def _to_date(s):
    """Parse anything into a normalized datetime (00:00:00)."""
    return pd.to_datetime(s, errors="coerce").dt.normalize()


def _clean_ticker(s):
    return s.astype(str).str.upper().str.strip()


def _safe_numeric(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _compute_rsi(prices: pd.DataFrame, window: int = 14) -> pd.Series:
    """Classic RSI (simple rolling mean)."""
    delta = prices.groupby("ticker")["adj_close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.groupby(prices["ticker"]).transform(
        lambda x: x.rolling(window, min_periods=window).mean()
    )
    avg_loss = loss.groupby(prices["ticker"]).transform(
        lambda x: x.rolling(window, min_periods=window).mean()
    )

    rs = avg_gain / (avg_loss + 1e-12)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _compute_macd(prices: pd.DataFrame, span_fast=12, span_slow=26, span_signal=9):
    """MACD + signal line (EMA-based)."""
    exp1 = prices.groupby("ticker")["adj_close"].transform(
        lambda x: x.ewm(span=span_fast, adjust=False).mean()
    )
    exp2 = prices.groupby("ticker")["adj_close"].transform(
        lambda x: x.ewm(span=span_slow, adjust=False).mean()
    )
    macd = exp1 - exp2
    macd_signal = macd.groupby(prices["ticker"]).transform(
        lambda x: x.ewm(span=span_signal, adjust=False).mean()
    )
    return macd, macd_signal


def _print_feature_sanity(df, label):
    print(f"\nRetail feature sanity check ({label}):")
    for c in ["retail_sentiment", "n_retail_posts"]:
        if c not in df.columns:
            print(f"  {c}: MISSING")
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        nun = int(s.nunique(dropna=True))
        mean = float(s.mean(skipna=True)) if len(s) else np.nan
        pct0 = float((s == 0).mean()) if len(s) else np.nan
        print(f"  {c}: nunique={nun} mean={mean:.6f} pct_zero={pct0:.3f}")


# ----------------------------
# Main
# ----------------------------
def main():
    ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = ROOT / "data"

    PRICE_PATH = DATA_DIR / "daily_prices.csv"
    NEWS_PATH = DATA_DIR / "2_daily_features_corrected.csv"
    REDDIT_DAILY_PATH = DATA_DIR / "2b_reddit_daily_features.csv"
    OUT_PATH = DATA_DIR / "3_final_modeling_dataset.csv"

    print("--- Step 3: Creating Final Modeling Dataset (prices + news + reddit) ---")
    print(f"Project root: {ROOT}")

    # ----------------------------
    # Load prices
    # ----------------------------
    if not PRICE_PATH.exists():
        raise FileNotFoundError(f"Missing: {PRICE_PATH}")

    prices = pd.read_csv(PRICE_PATH)

    if "date" not in prices.columns or "ticker" not in prices.columns:
        raise ValueError(
            f"daily_prices.csv must have date + ticker. Found: {list(prices.columns)}"
        )

    # support different close names
    if "adj_close" not in prices.columns:
        for cand in ["Adj Close", "close", "Close", "adjclose"]:
            if cand in prices.columns:
                prices = prices.rename(columns={cand: "adj_close"})
                break

    if "adj_close" not in prices.columns:
        raise ValueError(
            f"daily_prices.csv missing adj_close. Found: {list(prices.columns)}"
        )

    prices["date"] = _to_date(prices["date"])
    prices["ticker"] = _clean_ticker(prices["ticker"])
    prices["adj_close"] = pd.to_numeric(prices["adj_close"], errors="coerce")

    bad = (
        prices["date"].isna()
        | prices["ticker"].isna()
        | (prices["ticker"] == "")
        | prices["adj_close"].isna()
    )
    n_bad = int(bad.sum())
    if n_bad:
        print(f"WARNING: price file has invalid rows={n_bad}. Dropping them.")
        prices = prices[~bad].copy()

    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)

    print(
        f"Loaded prices: rows={len(prices)} tickers={prices['ticker'].nunique()} "
        f"range={prices['date'].min()}->{prices['date'].max()}"
    )

    # ----------------------------
    # Compute technicals + target
    # ----------------------------
    print("Computing RSI/MACD + target...")
    prices["rsi"] = _compute_rsi(prices, window=14)
    prices["macd"], prices["macd_signal"] = _compute_macd(prices)

    prices["target_up"] = (
        prices.groupby("ticker")["adj_close"].shift(-1) > prices["adj_close"]
    ).astype(float)

    # drop last row per ticker (no next-day target)
    prices = prices.dropna(subset=["target_up"]).copy()
    prices["target_up"] = prices["target_up"].astype(int)

    # drop early rows without RSI history
    prices = prices.dropna(subset=["rsi"]).copy()

    # base dataset starts from trading days
    base = prices[
        ["date", "ticker", "adj_close", "rsi", "macd", "macd_signal", "target_up"]
    ].copy()

    # ----------------------------
    # Load news (optional)
    # ----------------------------
    if not NEWS_PATH.exists():
        print(f"WARNING: missing news file: {NEWS_PATH}. Filling news features with 0.")
        base["avg_bias"] = 0.0
        base["disp_bias"] = 0.0
        base["avg_sentiment"] = 0.0
        base["n_articles"] = 0.0
    else:
        news = pd.read_csv(NEWS_PATH)

        if "date" not in news.columns or "ticker" not in news.columns:
            raise ValueError(
                f"News file must have date+ticker. Found: {list(news.columns)}"
            )

        news["date"] = _to_date(news["date"])
        news["ticker"] = _clean_ticker(news["ticker"])

        for c in ["avg_bias", "disp_bias", "avg_sentiment", "n_articles"]:
            if c not in news.columns:
                news[c] = 0.0

        news = _safe_numeric(
            news, ["avg_bias", "disp_bias", "avg_sentiment", "n_articles"]
        )
        news = news[
            ["date", "ticker", "avg_bias", "disp_bias", "avg_sentiment", "n_articles"]
        ].copy()

        base = base.merge(news, on=["date", "ticker"], how="left")
        base[["avg_bias", "disp_bias", "avg_sentiment", "n_articles"]] = base[
            ["avg_bias", "disp_bias", "avg_sentiment", "n_articles"]
        ].fillna(0.0)

        print(f"Loaded news: rows={len(news)} cols={len(news.columns)}")

    # ----------------------------
    # Load reddit daily + map to trading day
    # ----------------------------
    base["retail_sentiment"] = 0.0
    base["n_retail_posts"] = 0.0

    if not REDDIT_DAILY_PATH.exists():
        print(
            f"WARNING: missing reddit daily file: {REDDIT_DAILY_PATH}. Retail features remain 0."
        )
    else:
        reddit = pd.read_csv(REDDIT_DAILY_PATH)

        required = {"date", "ticker", "retail_sentiment", "n_retail_posts"}
        missing = required - set(reddit.columns)
        if missing:
            raise ValueError(
                f"Reddit daily file missing columns: {missing}. Found: {list(reddit.columns)}"
            )

        reddit["date"] = _to_date(reddit["date"])
        reddit["ticker"] = _clean_ticker(reddit["ticker"])
        reddit = _safe_numeric(reddit, ["retail_sentiment", "n_retail_posts"])
        reddit = reddit.dropna(subset=["date", "ticker"]).copy()

        print(
            f"Loaded reddit daily: rows={len(reddit)} tickers={reddit['ticker'].nunique()} "
            f"range={reddit['date'].min()}->{reddit['date'].max()}"
        )

        # trading calendar (from base)
        calendar = base[["date", "ticker"]].copy()
        calendar = calendar.rename(columns={"date": "trade_date"})
        calendar["trade_date"] = pd.to_datetime(calendar["trade_date"]).dt.normalize()
        calendar["ticker"] = _clean_ticker(calendar["ticker"])

        # ---------------------------------------------------------
        # CRITICAL FIX:
        # merge_asof requires the 'on' key to be globally sorted.
        # So we sort by [on_key, by_key], NOT [by_key, on_key].
        # ---------------------------------------------------------
        left = reddit[["date", "ticker", "retail_sentiment", "n_retail_posts"]].copy()
        right = calendar[["trade_date", "ticker"]].copy()

        left = left.sort_values(["date", "ticker"], kind="mergesort").reset_index(
            drop=True
        )
        right = right.sort_values(
            ["trade_date", "ticker"], kind="mergesort"
        ).reset_index(drop=True)

        # small debug checks (helps if anything weird happens)
        if not left["date"].is_monotonic_increasing:
            print(
                "WARNING: left['date'] is not globally sorted (should not happen after sort)."
            )
        if not right["trade_date"].is_monotonic_increasing:
            print(
                "WARNING: right['trade_date'] is not globally sorted (should not happen after sort)."
            )

        mapped = pd.merge_asof(
            left,
            right,
            left_on="date",
            right_on="trade_date",
            by="ticker",
            direction="forward",  # map reddit day -> next trading day
            tolerance=pd.Timedelta("7D"),
            allow_exact_matches=True,
        )

        n_mapped = int(mapped["trade_date"].notna().sum())
        print(f"Reddit rows mapped to trading days: {n_mapped}")

        if n_mapped == 0:
            print(
                "WARNING: Reddit exists, but NONE mapped to trading days within tolerance."
            )
        else:
            mapped = mapped.dropna(subset=["trade_date"]).copy()

            mapped_agg = (
                mapped.groupby(["trade_date", "ticker"], as_index=False)
                .agg(
                    retail_sentiment=("retail_sentiment", "mean"),
                    n_retail_posts=("n_retail_posts", "sum"),
                )
                .rename(columns={"trade_date": "date"})
            )

            mapped_agg["date"] = pd.to_datetime(mapped_agg["date"]).dt.normalize()
            mapped_agg["ticker"] = _clean_ticker(mapped_agg["ticker"])

            base = base.merge(
                mapped_agg, on=["date", "ticker"], how="left", suffixes=("", "_r")
            )

            base["retail_sentiment"] = base.get("retail_sentiment_r", 0.0).fillna(0.0)
            base["n_retail_posts"] = base.get("n_retail_posts_r", 0.0).fillna(0.0)

            if "retail_sentiment_r" in base.columns:
                base.drop(columns=["retail_sentiment_r"], inplace=True)
            if "n_retail_posts_r" in base.columns:
                base.drop(columns=["n_retail_posts_r"], inplace=True)

            nz = base[base["n_retail_posts"] > 0].copy()
            print(f"Trading days with reddit posts mapped: {len(nz)}")
            if len(nz):
                print("Sample mapped retail rows:")
                print(
                    nz[["date", "ticker", "n_retail_posts", "retail_sentiment"]]
                    .head(10)
                    .to_string(index=False)
                )

    _print_feature_sanity(base, "FINAL DATASET")

    # ----------------------------
    # Final cleanup + save
    # ----------------------------
    base = _safe_numeric(
        base,
        [
            "avg_bias",
            "disp_bias",
            "avg_sentiment",
            "n_articles",
            "retail_sentiment",
            "n_retail_posts",
            "rsi",
            "macd",
            "macd_signal",
            "adj_close",
        ],
    )

    cols = [
        "date",
        "ticker",
        "adj_close",
        "rsi",
        "macd",
        "macd_signal",
        "target_up",
        "avg_bias",
        "disp_bias",
        "avg_sentiment",
        "n_articles",
        "retail_sentiment",
        "n_retail_posts",
    ]
    base = base[[c for c in cols if c in base.columns]].copy()
    base = base.sort_values(["date", "ticker"]).reset_index(drop=True)

    base.to_csv(OUT_PATH, index=False, encoding="utf-8")

    print("\n--- Success ---")
    print(f"Saved: {OUT_PATH}")
    print(f"Rows: {len(base)} | Cols: {len(base.columns)}")
    print(base.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
