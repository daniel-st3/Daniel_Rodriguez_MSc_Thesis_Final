from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

try:
    import praw
    from prawcore.exceptions import PrawcoreException
except Exception:
    raise SystemExit(
        "Missing dependency: praw\n"
        "Install with:\n"
        "/opt/anaconda3/envs/thesis_env/bin/python -m pip install praw\n"
    )

# -----------------------------
# SAFE RATE LIMITING SETTINGS
# -----------------------------
# Pause between each (subreddit, ticker) query
MIN_SECONDS_BETWEEN_QUERIES = 2.0

# Extra pause every N collected posts (small “breathing room”)
SLEEP_EVERY_N_COLLECTED = 50
SLEEP_SECONDS = 1.0

# Hard cap per (subreddit, ticker) to avoid infinite runs
MAX_RESULTS_PER_TICKER_SUB = 400

# Subreddits to query (edit if you want more/less)
SUBREDDITS = [
    "stocks",
    "investing",
    "stockmarket",
    "wallstreetbets",
    "options",
]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def require_env(name: str) -> str:
    v = os.getenv(name, "").strip()
    if not v:
        raise SystemExit(
            f"Missing env var: {name}\n\n" "Set it like:\n" f'export {name}="..."\n'
        )
    return v


def load_prices(prices_path: Path) -> pd.DataFrame:
    df = pd.read_csv(prices_path)
    if "date" not in df.columns or "ticker" not in df.columns:
        raise SystemExit(
            f"daily_prices.csv must contain columns: date, ticker. Found: {list(df.columns)}"
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df = df.dropna(subset=["date", "ticker"])
    return df


def to_utc_ts(dt: pd.Timestamp) -> int:
    return int(pd.Timestamp(dt, tz="UTC").timestamp())


def created_utc_to_str(created_utc: float) -> str:
    return pd.to_datetime(created_utc, unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S")


def safe_text(x) -> str:
    if x is None:
        return ""
    return str(x)


def main():
    ROOT = project_root()
    DATA_DIR = ROOT / "data"

    prices_path = DATA_DIR / "daily_prices.csv"
    out_path = DATA_DIR / "raw_reddit_data.csv"
    backup_path = (
        DATA_DIR
        / f"raw_reddit_data_BACKUP_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    print("\n--- Fetching Historical Reddit Data (OFFICIAL API, paced) ---")
    print(f"Project root: {ROOT}")
    print(f"Prices file:  {prices_path}")

    if not prices_path.exists():
        raise SystemExit(f"Missing {prices_path}. Run your prices pipeline first.")

    prices = load_prices(prices_path)
    tickers = sorted(prices["ticker"].unique().tolist())
    start_date = prices["date"].min().normalize()
    end_date = prices["date"].max().normalize()

    start_ts = to_utc_ts(start_date)
    end_ts = to_utc_ts(end_date + pd.Timedelta(days=1)) - 1  # end of end_date

    print(f"Target date range from prices: {start_date} -> {end_date}")
    print(f"Tickers ({len(tickers)}): {tickers}")
    print(f"Subreddits: {SUBREDDITS}")
    print(f"Caps: MAX_RESULTS_PER_TICKER_SUB={MAX_RESULTS_PER_TICKER_SUB}")
    print(f"Pacing: MIN_SECONDS_BETWEEN_QUERIES={MIN_SECONDS_BETWEEN_QUERIES}s")

    # Credentials
    client_id = require_env("REDDIT_CLIENT_ID")
    client_secret = require_env("REDDIT_CLIENT_SECRET")
    user_agent = require_env("REDDIT_USER_AGENT")

    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )
    reddit.read_only = True

    # Load existing + dedupe sets
    existing_ids: Set[str] = set()
    existing_rows = None

    if out_path.exists():
        existing_rows = pd.read_csv(out_path)
        print(f"Existing raw_reddit_data.csv found: rows={len(existing_rows)}")
        # backup
        existing_rows.to_csv(backup_path, index=False, encoding="utf-8")
        print(f"Backup saved -> {backup_path}")

        if "id" in existing_rows.columns:
            existing_ids = set(existing_rows["id"].astype(str).tolist())

    new_rows: List[Dict] = []
    total_collected = 0

    for sub in SUBREDDITS:
        print(f"\n=== Subreddit: r/{sub} ===")
        subreddit = reddit.subreddit(sub)

        for t in tickers:
            # Query patterns. Keep it simple + ticker-specific.
            query = f"({t} OR ${t})"
            collected_pair = 0
            seen_pair: Set[str] = set()

            print(f"Fetching ticker: {t} | query={query}")

            try:
                # sort="new" lets us stop once we go older than start_date
                for item in subreddit.search(
                    query=query, sort="new", time_filter="all", limit=None
                ):
                    sid = str(getattr(item, "id", "")).strip()
                    if not sid:
                        continue
                    if sid in existing_ids or sid in seen_pair:
                        continue

                    created = float(getattr(item, "created_utc", 0.0))
                    if created <= 0:
                        continue

                    # keep only within your thesis window
                    if created > end_ts:
                        continue

                    if created < start_ts:
                        # because we're going from newest->oldest, once below start we can stop
                        break

                    title = safe_text(getattr(item, "title", ""))
                    selftext = safe_text(getattr(item, "selftext", ""))

                    new_rows.append(
                        {
                            "id": sid,
                            "ticker_mentioned": t,
                            "subreddit": sub,
                            "title": title,
                            "selftext": selftext,
                            "score": int(getattr(item, "score", 0) or 0),
                            "num_comments": int(getattr(item, "num_comments", 0) or 0),
                            "created_utc": created_utc_to_str(created),
                        }
                    )

                    seen_pair.add(sid)
                    collected_pair += 1
                    total_collected += 1

                    if total_collected % SLEEP_EVERY_N_COLLECTED == 0:
                        time.sleep(SLEEP_SECONDS)

                    if collected_pair >= MAX_RESULTS_PER_TICKER_SUB:
                        break

            except PrawcoreException as e:
                print(f"[WARN] PRAW error for {t} in r/{sub}: {repr(e)}")
            except Exception as e:
                print(f"[WARN] Unexpected error for {t} in r/{sub}: {repr(e)}")

            print(f"  -> collected {collected_pair} new rows")
            time.sleep(MIN_SECONDS_BETWEEN_QUERIES)

    if not new_rows:
        print(
            "\n[RESULT] Collected 0 new rows. (Search can be limited depending on subreddit/query.)"
        )
        return

    new_df = pd.DataFrame(new_rows)

    # Merge with existing
    if existing_rows is not None and len(existing_rows) > 0:
        combined = pd.concat([existing_rows, new_df], ignore_index=True)
    else:
        combined = new_df

    # Deduplicate by id
    if "id" in combined.columns:
        combined["id"] = combined["id"].astype(str)
        combined = combined.drop_duplicates(subset=["id"], keep="first")

    # Sort by created_utc
    combined["created_utc"] = pd.to_datetime(
        combined["created_utc"], errors="coerce", utc=True
    )
    combined = (
        combined.dropna(subset=["created_utc"])
        .sort_values("created_utc")
        .reset_index(drop=True)
    )
    combined["created_utc"] = combined["created_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False, encoding="utf-8")

    print("\n--- Done ---")
    print(f"New rows added: {len(new_df)}")
    print(f"Total rows now: {len(combined)}")
    print(
        f"Date min/max: {combined['created_utc'].min()} -> {combined['created_utc'].max()}"
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
