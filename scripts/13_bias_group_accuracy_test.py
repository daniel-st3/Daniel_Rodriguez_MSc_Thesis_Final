# scripts/13_bias_group_accuracy_test.py
# ------------------------------------------------------------
# Exploratory test: are some political-bias groups "more accurate"
# at matching next-day stock direction?
#
# IMPORTANT (thesis-safe framing):
# - This is NOT causal evidence.
# - This does NOT prove media "predicts" the market.
# - It only tests whether a simple sentiment→direction heuristic
#   aligns differently with next-day direction across bias groups.
#
# Outputs:
#   data/bias_group_accuracy_daily.csv
#   data/bias_group_accuracy_summary.csv
#   data/bias_group_accuracy_pairwise.csv
#   plots/final_thesis_plots/13_bias_group_accuracy_summary.png
# ------------------------------------------------------------

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
)


# -----------------------------
# Small utilities
# -----------------------------
def _infer_col(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"Could not infer '{label}' column. Tried: {candidates}\n"
        f"Available columns (first 60): {df.columns.tolist()[:60]}"
    )


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        # roc_auc requires both classes present
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def safe_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")


def bootstrap_ci_mean(
    values: np.ndarray, n_boot: int = 5000, seed: int = 42, alpha: float = 0.05
):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")

    boots = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        boots.append(np.mean(sample))
    boots = np.asarray(boots, dtype=float)

    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return float(np.mean(values)), lo, hi


def bootstrap_ci_diff(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
):
    """
    Bootstrap CI for mean(a - b) (paired by resampling indices).
    Requires a and b aligned by row index.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    mask = (~np.isnan(a)) & (~np.isnan(b))
    a = a[mask]
    b = b[mask]
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")

    deltas = a - b
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(deltas), size=len(deltas))
        boots.append(np.mean(deltas[idx]))
    boots = np.asarray(boots, dtype=float)

    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    mean_delta = float(np.mean(deltas))

    # Two-sided bootstrap p-ish: how often bootstrap mean crosses 0
    p = 2 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))
    return mean_delta, lo, hi, p


# -----------------------------
# Bias mapping
# -----------------------------
def bias_to_spectrum3(label: str) -> str:
    """
    Map granular MBFC-like labels to a 3-bin spectrum for stability:
      Left  = Left + Left-Center
      Center = Least Biased + Pro-Science
      Right = Right + Right-Center
    Everything else -> Other/Questionable
    """
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return "Unknown"

    s = str(label).strip()

    left_set = {"Left", "Left-Center", "Left Center", "LeftCenter"}
    right_set = {"Right", "Right-Center", "Right Center", "RightCenter"}
    center_set = {"Least Biased", "Pro-Science", "Pro Science", "Center"}

    if s in left_set:
        return "Left"
    if s in right_set:
        return "Right"
    if s in center_set:
        return "Center"
    if s == "Questionable":
        return "Questionable"
    return "Other"


# -----------------------------
# Main
# -----------------------------
def main():
    ROOT = Path(__file__).resolve().parents[1]  # .../thesis_project_dsrs
    DATA_DIR = ROOT / "data"
    PLOTS_DIR = ROOT / "plots" / "final_thesis_plots"

    modeling_path = DATA_DIR / "3_final_modeling_dataset.csv"

    # Try to locate your enriched article-level file (names vary across pipelines)
    article_candidates = [
        DATA_DIR / "1_articles_filtered_and_enriched.csv",
        DATA_DIR / "1_master_articles.csv",
        DATA_DIR / "master_articles.csv",
        DATA_DIR / "articles_enriched.csv",
        DATA_DIR / "articles.csv",
    ]
    articles_path = None
    for p in article_candidates:
        if p.exists():
            articles_path = p
            break

    if not modeling_path.exists():
        raise FileNotFoundError(f"Missing: {modeling_path}")

    if articles_path is None:
        raise FileNotFoundError(
            "Could not find an article-level enriched CSV in data/. "
            "Expected one of:\n" + "\n".join([str(x) for x in article_candidates])
        )

    print(
        "\n--- Bias-group 'accuracy' test (sentiment → next-day direction heuristic) ---"
    )
    print(f"Modeling dataset: {modeling_path}")
    print(f"Articles dataset : {articles_path}")

    # -----------------------------
    # Load modeling dataset (daily, ticker-level target)
    # -----------------------------
    df = pd.read_csv(modeling_path)

    date_col = _infer_col(df, ["date", "Date", "day", "timestamp"], "date")
    ticker_col = _infer_col(df, ["ticker", "Ticker", "symbol", "Symbol"], "ticker")
    target_col = _infer_col(
        df, ["target_up", "target", "label", "y", "next_day_up", "direction"], "target"
    )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    if df[date_col].isna().any():
        raise ValueError(
            "Some dates in modeling dataset could not be parsed. Fix date parsing upstream."
        )

    df[ticker_col] = df[ticker_col].astype(str)
    df[target_col] = pd.to_numeric(df[target_col], errors="raise").astype(int)

    # Keep only what's needed
    targets = df[[date_col, ticker_col, target_col]].rename(
        columns={date_col: "date", ticker_col: "ticker", target_col: "target_up"}
    )
    targets = (
        targets.dropna()
        .drop_duplicates(["date", "ticker"])
        .sort_values(["ticker", "date"])
    )

    print(
        f"Targets loaded: {len(targets):,} rows | Tickers: {targets['ticker'].nunique()}"
    )

    # -----------------------------
    # Load articles dataset (article-level)
    # -----------------------------
    art = pd.read_csv(articles_path)

    # Infer key columns in articles file
    art_ticker_col = _infer_col(
        art, ["ticker", "Ticker", "symbol", "Symbol"], "article ticker"
    )

    # date-like column in article file (we’ll floor to day)
    art_date_col = _infer_col(
        art,
        [
            "date",
            "published_date",
            "publishedAt",
            "published_at",
            "pub_date",
            "time",
            "timestamp",
        ],
        "article date",
    )

    # sentiment column in article file (VADER compound or whatever you used)
    art_sent_col = _infer_col(
        art,
        [
            "sentiment",
            "vader_compound",
            "compound",
            "article_sentiment",
            "sentiment_score",
            "vader",
        ],
        "article sentiment",
    )

    # political bias label column
    art_bias_col = _infer_col(
        art,
        [
            "bias_label",
            "bias",
            "mbfc_bias",
            "mbfc_bias_label",
            "publisher_bias",
            "political_bias",
        ],
        "bias label",
    )

    art[art_ticker_col] = art[art_ticker_col].astype(str)
    art[art_date_col] = pd.to_datetime(art[art_date_col], errors="coerce")
    art = art.dropna(subset=[art_date_col])

    art["date"] = art[art_date_col].dt.floor("D")
    art["ticker"] = art[art_ticker_col]
    art["sentiment"] = pd.to_numeric(art[art_sent_col], errors="coerce")
    art["bias_label"] = art[art_bias_col].astype(str)

    # Drop rows with missing sentiment (can’t use for heuristic)
    art = art.dropna(subset=["sentiment"])

    # Bias spectrum mapping
    art["bias_group_3"] = art["bias_label"].apply(bias_to_spectrum3)

    # Keep only tickers + dates present in targets (avoid leakage / mismatched sets)
    art = art.merge(
        targets[["date", "ticker"]].drop_duplicates(),
        on=["date", "ticker"],
        how="inner",
    )

    print(f"Articles kept after alignment: {len(art):,}")
    print("Bias-group counts (articles):")
    print(art["bias_group_3"].value_counts().to_string())

    # -----------------------------
    # Aggregate articles -> daily signal by bias group
    # -----------------------------
    daily = art.groupby(["date", "ticker", "bias_group_3"], as_index=False).agg(
        mean_sentiment=("sentiment", "mean"),
        n_articles=("sentiment", "size"),
    )

    # Merge actual next-day direction
    daily = daily.merge(targets, on=["date", "ticker"], how="left")

    # Heuristic prediction:
    # predicted_up = 1 if mean_sentiment > 0 else 0
    daily["pred_up"] = (daily["mean_sentiment"] > 0).astype(int)

    # For AUC/PR-AUC use mean_sentiment as score (higher => more likely UP)
    daily["score_up"] = daily["mean_sentiment"].astype(float)

    # Save daily file
    out_daily = DATA_DIR / "bias_group_accuracy_daily.csv"
    daily.to_csv(out_daily, index=False)
    print(f"\nSaved daily bias-group predictions -> {out_daily}")

    # -----------------------------
    # Metrics per bias group
    # -----------------------------
    rows = []
    for g in sorted(daily["bias_group_3"].unique()):
        sub = daily[daily["bias_group_3"] == g].copy()
        if len(sub) < 20:
            # still compute, but mark low support
            pass

        y_true = sub["target_up"].astype(int).values
        y_pred = sub["pred_up"].astype(int).values
        y_score = sub["score_up"].astype(float).values

        acc = float(accuracy_score(y_true, y_pred))
        bal = float(balanced_accuracy_score(y_true, y_pred))
        auc = safe_auc(y_true, y_score)
        prauc = safe_pr_auc(y_true, y_score)

        # Bootstrap CI on accuracy (resample days/rows within this group)
        # (This treats each (date,ticker,group) as an observation.)
        rng = np.random.default_rng(42)
        acc_boot = []
        idx = np.arange(len(sub))
        for _ in range(5000):
            samp = rng.choice(idx, size=len(idx), replace=True)
            acc_boot.append(accuracy_score(y_true[samp], y_pred[samp]))
        acc_boot = np.asarray(acc_boot, dtype=float)
        acc_lo = float(np.quantile(acc_boot, 0.025))
        acc_hi = float(np.quantile(acc_boot, 0.975))

        rows.append(
            {
                "bias_group_3": g,
                "n_obs": int(len(sub)),
                "avg_articles_per_obs": float(sub["n_articles"].mean()),
                "accuracy": acc,
                "acc_ci_low": acc_lo,
                "acc_ci_high": acc_hi,
                "balanced_accuracy": bal,
                "auc": auc,
                "pr_auc": prauc,
                "target_up_rate": float(np.mean(y_true)),
            }
        )

    summary = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    out_summary = DATA_DIR / "bias_group_accuracy_summary.csv"
    summary.to_csv(out_summary, index=False)
    print(f"Saved summary metrics -> {out_summary}")
    print("\nSummary (sorted by accuracy):")
    print(summary.to_string(index=False))

    # -----------------------------
    # Pairwise comparisons (accuracy differences)
    # -----------------------------
    # Align by *shared* (date,ticker) observations across groups is not guaranteed,
    # so we do an unpaired bootstrap on accuracy deltas by resampling within each group.
    # This is conservative and thesis-safe.
    pair_rows = []
    groups = summary["bias_group_3"].tolist()
    rng = np.random.default_rng(123)

    # Pre-store arrays for speed
    group_data = {}
    for g in groups:
        sub = daily[daily["bias_group_3"] == g]
        y_true = sub["target_up"].astype(int).values
        y_pred = sub["pred_up"].astype(int).values
        group_data[g] = (y_true, y_pred)

    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            g1, g2 = groups[i], groups[j]
            y1, p1 = group_data[g1]
            y2, p2 = group_data[g2]
            if len(y1) < 30 or len(y2) < 30:
                continue

            # bootstrap delta = acc(g1) - acc(g2)
            boots = []
            idx1 = np.arange(len(y1))
            idx2 = np.arange(len(y2))
            for _ in range(5000):
                s1 = rng.choice(idx1, size=len(idx1), replace=True)
                s2 = rng.choice(idx2, size=len(idx2), replace=True)
                a1 = accuracy_score(y1[s1], p1[s1])
                a2 = accuracy_score(y2[s2], p2[s2])
                boots.append(a1 - a2)

            boots = np.asarray(boots, dtype=float)
            mean_delta = float(np.mean(boots))
            lo = float(np.quantile(boots, 0.025))
            hi = float(np.quantile(boots, 0.975))
            p_boot = 2 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))

            pair_rows.append(
                {
                    "group_a": g1,
                    "group_b": g2,
                    "mean_delta_accuracy": mean_delta,
                    "ci_low": lo,
                    "ci_high": hi,
                    "bootstrap_p": p_boot,
                    "n_a": int(len(y1)),
                    "n_b": int(len(y2)),
                }
            )

    pairwise = pd.DataFrame(pair_rows).sort_values("bootstrap_p", ascending=True)
    out_pair = DATA_DIR / "bias_group_accuracy_pairwise.csv"
    pairwise.to_csv(out_pair, index=False)
    print(f"\nSaved pairwise comparisons -> {out_pair}")
    if len(pairwise) > 0:
        print("\nTop pairwise differences (smallest bootstrap_p):")
        print(pairwise.head(10).to_string(index=False))
    else:
        print(
            "\nPairwise table empty (likely too few groups with enough observations)."
        )

    # -----------------------------
    # Plot: accuracy with CI
    # -----------------------------
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = PLOTS_DIR / "13_bias_group_accuracy_summary.png"

    # Order by accuracy
    plot_df = summary.sort_values("accuracy", ascending=True).copy()
    labels = plot_df["bias_group_3"].tolist()
    accs = plot_df["accuracy"].values
    lo = plot_df["acc_ci_low"].values
    hi = plot_df["acc_ci_high"].values

    # Convert CI to error bars
    yerr = np.vstack([accs - lo, hi - accs])

    plt.figure(figsize=(10, 5))
    plt.barh(labels, accs, xerr=yerr, capsize=4)
    plt.axvline(0.5, linestyle="--", linewidth=1)
    plt.title(
        "Bias-group heuristic alignment with next-day direction\n(mean_sentiment > 0 ⇒ predict UP)"
    )
    plt.xlabel("Accuracy (with 95% bootstrap CI)")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()

    print(f"\nSaved plot -> {fig_path}")
    print("\n--- Done ---\n")


if __name__ == "__main__":
    main()
