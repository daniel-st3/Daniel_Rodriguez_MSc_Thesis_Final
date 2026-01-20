from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
)


# -----------------------------
# Metrics helpers
# -----------------------------
def safe_roc_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")


def safe_pr_auc(y_true, y_prob):
    if np.sum(y_true) == 0:
        return float("nan")
    try:
        return float(average_precision_score(y_true, y_prob))
    except Exception:
        return float("nan")


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),  # UP-class F1 (legacy)
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auc": safe_roc_auc(y_true, y_prob),
        "pr_auc": safe_pr_auc(y_true, y_prob),
    }


# -----------------------------
# Main
# -----------------------------
def main():
    ROOT = Path(__file__).resolve().parents[1]
    DATASET_PATH = ROOT / "data" / "3_final_modeling_dataset.csv"
    OUT_FOLDS = ROOT / "data" / "naive_baselines_results_folds.csv"
    OUT_AGG = ROOT / "data" / "naive_baselines_results.csv"

    print("\n--- Running Naive Baselines (DATE-based CV + thesis-safe metrics) ---")
    print(f"Loading: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH, parse_dates=["date"])
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    required = {"date", "ticker", "target_up"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    # Date-based splits
    dates = (
        pd.Series(df["date"].dt.normalize().unique())
        .sort_values()
        .reset_index(drop=True)
    )
    tscv = TimeSeriesSplit(n_splits=5)

    fold_rows = []

    for fold_idx, (train_date_idx, test_date_idx) in enumerate(
        tscv.split(dates), start=1
    ):
        train_dates = set(dates.iloc[train_date_idx].tolist())
        test_dates = set(dates.iloc[test_date_idx].tolist())

        train_mask = df["date"].dt.normalize().isin(train_dates)
        test_mask = df["date"].dt.normalize().isin(test_dates)

        train = df.loc[train_mask].copy()
        test = df.loc[test_mask].copy()

        y_train = train["target_up"].astype(int).values
        y_test = test["target_up"].astype(int).values

        # Probabilities for "constant-prob" baselines
        p_train_global = float(np.mean(y_train))

        # ------------------------------------------------------------
        # Baseline 1: always DOWN
        # ------------------------------------------------------------
        y_pred = np.zeros_like(y_test)
        y_prob = np.full_like(y_test, p_train_global, dtype=float)
        m = compute_metrics(y_test, y_pred, y_prob)
        fold_rows.append({"baseline": "always_down", "fold": fold_idx, **m})

        # ------------------------------------------------------------
        # Baseline 2: always UP
        # ------------------------------------------------------------
        y_pred = np.ones_like(y_test)
        y_prob = np.full_like(y_test, p_train_global, dtype=float)
        m = compute_metrics(y_test, y_pred, y_prob)
        fold_rows.append({"baseline": "always_up", "fold": fold_idx, **m})

        # ------------------------------------------------------------
        # Baseline 3: majority class from TRAIN (global)
        # ------------------------------------------------------------
        maj_global = 1 if p_train_global >= 0.5 else 0
        y_pred = np.full_like(y_test, maj_global)
        y_prob = np.full_like(y_test, p_train_global, dtype=float)
        m = compute_metrics(y_test, y_pred, y_prob)
        fold_rows.append(
            {"baseline": "majority_class_train_global", "fold": fold_idx, **m}
        )

        # ------------------------------------------------------------
        # Baseline 4: majority class from TRAIN (per ticker)
        # ------------------------------------------------------------
        train_rates = train.groupby("ticker")["target_up"].mean().to_dict()

        preds = []
        probs = []
        for _, row in test.iterrows():
            t = row["ticker"]
            p_t = float(train_rates.get(t, p_train_global))
            pred = 1 if p_t >= 0.5 else 0
            preds.append(pred)
            probs.append(p_t)

        y_pred = np.array(preds, dtype=int)
        y_prob = np.array(probs, dtype=float)
        m = compute_metrics(y_test, y_pred, y_prob)
        fold_rows.append(
            {"baseline": "majority_class_train_per_ticker", "fold": fold_idx, **m}
        )

        # ------------------------------------------------------------
        # Baseline 5: persistence (previous day same ticker)
        # Uses yesterday's realized direction (allowed sequential baseline)
        # ------------------------------------------------------------
        df_shift = df[["date", "ticker", "target_up"]].copy()
        df_shift["prev_up"] = df_shift.groupby("ticker")["target_up"].shift(1)

        # Take only the current fold's test rows
        test_key = test[["date", "ticker"]].copy()
        merged = pd.merge(test_key, df_shift, on=["date", "ticker"], how="left")

        # If first obs per ticker, fallback to global majority
        prev = merged["prev_up"].fillna(maj_global).astype(int).values

        y_pred = prev
        y_prob = np.full_like(y_test, 0.5, dtype=float)  # neutral probability baseline
        m = compute_metrics(y_test, y_pred, y_prob)
        fold_rows.append(
            {"baseline": "persistence_prev_day_same_ticker", "fold": fold_idx, **m}
        )

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUT_FOLDS, index=False)
    agg = (
        folds.groupby("baseline")[
            [
                "accuracy",
                "precision",
                "recall",
                "f1",
                "f1_macro",
                "balanced_accuracy",
                "auc",
                "pr_auc",
            ]
        ]
        .mean()
        .reset_index()
    )
    agg.to_csv(OUT_AGG, index=False)

    print(f"\nSaved fold baselines -> {OUT_FOLDS}")
    print(f"Saved aggregated baselines -> {OUT_AGG}")

    print("\nNaive baseline summary (mean across folds):")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
