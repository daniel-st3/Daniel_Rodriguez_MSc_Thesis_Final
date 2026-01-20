from pathlib import Path
import pandas as pd


def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    yfinance sometimes returns MultiIndex columns (even for 1 ticker).
    This flattens them into simple strings.
    """
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df


def _extract_price_series(df: pd.DataFrame, ticker: str) -> pd.Series:
    """
    Return a 1D price series from yfinance output.
    Handles cases where 'Adj Close' returns a DataFrame instead of a Series.
    """
    # prefer Adj Close then Close
    if "Adj Close" in df.columns:
        col = "Adj Close"
    elif "Close" in df.columns:
        col = "Close"
    else:
        raise ValueError(
            f"{ticker}: yfinance output missing Adj Close/Close columns: {list(df.columns)}"
        )

    s = df[col]

    # If s is a DataFrame (happens with MultiIndex / weird return shapes), pick ticker column if present, else first col
    if isinstance(s, pd.DataFrame):
        if ticker in s.columns:
            s = s[ticker]
        else:
            s = s.iloc[:, 0]

    return pd.to_numeric(s, errors="coerce")


def main():
    """
    Extends data/daily_prices.csv forward in time using yfinance.

    Extends prices to cover the Reddit feature window.
    - Reddit daily features: 2025-05-31 -> 2025-06-19
    - Prices currently end: 2025-05-30
    Prevents zero-overlap between prices and Reddit features.

    Output:
    - Creates backup of existing prices
    - Overwrites data/daily_prices.csv with extended data
    """

    ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = ROOT / "data"
    PRICE_PATH = DATA_DIR / "daily_prices.csv"

    if not PRICE_PATH.exists():
        raise FileNotFoundError(f"Missing: {PRICE_PATH}")

    TARGET_END_EXCLUSIVE = "2025-07-01"  # must cover your reddit window

    print("--- Extending daily_prices.csv with yfinance ---")
    print(f"File: {PRICE_PATH}")

    try:
        import yfinance as yf
    except Exception as e:
        print("ERROR: yfinance is not installed in this environment.")
        print("Run:")
        print("  /opt/anaconda3/envs/thesis_env/bin/pip install yfinance")
        raise e

    df = pd.read_csv(PRICE_PATH)

    # tolerate different historical naming
    date_col = "date" if "date" in df.columns else None
    ticker_col = "ticker" if "ticker" in df.columns else None
    close_col = None
    for c in ["adj_close", "Adj Close", "adjclose", "close", "Close"]:
        if c in df.columns:
            close_col = c
            break

    if not date_col or not ticker_col or not close_col:
        raise ValueError(
            "daily_prices.csv must contain date/ticker/adj_close-like columns.\n"
            f"Found columns: {list(df.columns)}"
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    df[ticker_col] = df[ticker_col].astype(str).str.upper().str.strip()
    df[close_col] = pd.to_numeric(df[close_col], errors="coerce")

    bad = (
        df[date_col].isna()
        | df[ticker_col].isna()
        | (df[ticker_col] == "")
        | df[close_col].isna()
    )
    n_bad = int(bad.sum())
    if n_bad:
        print(f"WARNING: dropping invalid rows in existing prices file: {n_bad}")
        df = df[~bad].copy()

    # normalize columns
    df = df.rename(
        columns={date_col: "date", ticker_col: "ticker", close_col: "adj_close"}
    )
    df = df[["date", "ticker", "adj_close"]].copy()

    tickers = sorted(df["ticker"].unique().tolist())
    max_date = df["date"].max()
    start_date = (max_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"Tickers: {tickers}")
    print(f"Existing max date: {max_date}")
    print(f"Downloading from: {start_date} -> {TARGET_END_EXCLUSIVE} (exclusive)")

    new_rows = []
    for t in tickers:
        try:
            data = yf.download(
                t,
                start=start_date,
                end=TARGET_END_EXCLUSIVE,
                interval="1d",
                progress=False,
                auto_adjust=False,
            )
        except Exception as e:
            print(f"WARNING: failed download for {t}: {e}")
            continue

        if data is None or len(data) == 0:
            print(f"{t}: no new rows returned.")
            continue

        data = data.reset_index()
        data = _flatten_yf_columns(data)

        # date column can be 'Date' or sometimes 'Datetime' depending on yfinance/pandas versions
        if "Date" in data.columns:
            date_series = pd.to_datetime(data["Date"], errors="coerce").dt.normalize()
        elif "Datetime" in data.columns:
            date_series = pd.to_datetime(
                data["Datetime"], errors="coerce"
            ).dt.normalize()
        else:
            # fallback: first column after reset_index
            date_series = pd.to_datetime(
                data.iloc[:, 0], errors="coerce"
            ).dt.normalize()

        price_series = _extract_price_series(data, t)

        out = pd.DataFrame(
            {
                "date": date_series,
                "ticker": t,
                "adj_close": price_series,
            }
        ).dropna(subset=["date", "adj_close"])

        if len(out) == 0:
            print(f"{t}: downloaded rows but all invalid after cleaning.")
            continue

        new_rows.append(out)
        print(
            f"{t}: added {len(out)} rows (min={out['date'].min()} max={out['date'].max()})"
        )

    if not new_rows:
        print("No new price rows were added. daily_prices.csv unchanged.")
        return

    new_df = pd.concat(new_rows, ignore_index=True)
    combined = pd.concat([df, new_df], ignore_index=True)

    # de-dup (date,ticker) keep last
    combined = combined.sort_values(["ticker", "date"]).drop_duplicates(
        ["date", "ticker"], keep="last"
    )

    # backup then overwrite
    backup_path = PRICE_PATH.with_name(
        f"daily_prices_BACKUP_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    df.to_csv(backup_path, index=False, encoding="utf-8")
    print(f"Backup saved -> {backup_path}")

    combined.to_csv(PRICE_PATH, index=False, encoding="utf-8")
    print(f"Updated prices saved -> {PRICE_PATH}")
    print(f"New range: {combined['date'].min()} -> {combined['date'].max()}")
    print("--- Done ---")


if __name__ == "__main__":
    main()
