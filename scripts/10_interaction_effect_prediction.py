# scripts/10_interaction_effect_prediction.py

import warnings

warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
)


# -----------------------------
# Helpers
# -----------------------------
def infer_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Could not find any of these columns: {candidates}")


def safe_auc(y_true, y_prob):
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")


def safe_pr_auc(y_true, y_prob):
    try:
        return float(average_precision_score(y_true, y_prob))
    except Exception:
        return float("nan")


def f1_macro(y_true, y_pred):
    # binary macro-F1: average F1 across classes
    f1_pos = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_neg = f1_score(1 - y_true, 1 - y_pred, pos_label=1, zero_division=0)
    return float((f1_pos + f1_neg) / 2.0)


def bootstrap_ci(deltas, n_boot=5000, seed=42, alpha=0.05):
    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas, dtype=float)
    deltas = deltas[~np.isnan(deltas)]
    if len(deltas) == 0:
        return np.nan, np.nan, np.nan

    boots = []
    for _ in range(n_boot):
        sample = rng.choice(deltas, size=len(deltas), replace=True)
        boots.append(np.mean(sample))
    boots = np.array(boots)

    lo = np.quantile(boots, alpha / 2)
    hi = np.quantile(boots, 1 - alpha / 2)
    p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
    return float(lo), float(hi), float(p)


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_macro(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auc": safe_auc(y_true, y_prob),
        "pr_auc": safe_pr_auc(y_true, y_prob),
    }


# -----------------------------
# Main
# -----------------------------
def main():
    ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = ROOT / "data"
    PLOTS_DIR = ROOT / "plots" / "final_thesis_plots"
    OUT_DIR = DATA_DIR

    dataset_path = DATA_DIR / "3_final_modeling_dataset.csv"

    out_folds = OUT_DIR / "interaction_model_comparison_folds.csv"
    out_agg = OUT_DIR / "interaction_model_comparison.csv"
    out_sig = OUT_DIR / "interaction_significance_tests.csv"
    out_coef = OUT_DIR / "logreg_coefficients_interactions.csv"

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print(
        "\n--- Interaction test: Does bias moderate retail sentiment’s predictive effect? ---"
    )
    print(f"Loading: {dataset_path}")
    df = pd.read_csv(dataset_path)

    date_col = infer_col(df, ["date", "Date", "day", "timestamp"])
    target_col = infer_col(
        df, ["target_up", "target", "label", "y", "next_day_up", "direction"]
    )

    # Required feature columns (matches what your LR coefficients already showed)
    required = [
        "rsi",
        "macd",
        "macd_signal",
        "avg_sentiment",
        "avg_bias",
        "disp_bias",
        "n_articles",
        "retail_sentiment",
        "n_retail_posts",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for interaction test: {missing}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)

    # Interaction terms (keep it tight + interpretable)
    df["retail_x_avg_bias"] = df["retail_sentiment"] * df["avg_bias"]
    df["retail_x_disp_bias"] = df["retail_sentiment"] * df["disp_bias"]

    base_cols = required.copy()
    inter_cols = base_cols + ["retail_x_avg_bias", "retail_x_disp_bias"]

    # Fail fast on NaNs
    if df[base_cols + [target_col]].isna().any().any():
        nan_cols = (
            df[base_cols + [target_col]]
            .columns[df[base_cols + [target_col]].isna().any()]
            .tolist()
        )
        raise ValueError(
            f"NaNs detected in required cols: {nan_cols}. Fix upstream merge/imputation."
        )

    y = df[target_col].astype(int).values

    # Logistic regression (interpretable + stable)
    def make_lr():
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        )

    tscv = TimeSeriesSplit(n_splits=5)

    fold_rows = []
    metrics_list = ["f1", "f1_macro", "balanced_accuracy", "auc", "pr_auc"]

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
        X_train_base = df.loc[train_idx, base_cols]
        X_test_base = df.loc[test_idx, base_cols]

        X_train_int = df.loc[train_idx, inter_cols]
        X_test_int = df.loc[test_idx, inter_cols]

        y_train, y_test = y[train_idx], y[test_idx]

        # Base enhanced
        lr_base = make_lr()
        lr_base.fit(X_train_base, y_train)
        prob_base = lr_base.predict_proba(X_test_base)[:, 1]
        pred_base = (prob_base >= 0.5).astype(int)
        m_base = compute_metrics(y_test, pred_base, prob_base)

        fold_rows.append(
            {"fold": fold_idx, "spec": "enhanced_no_interactions", **m_base}
        )

        # Enhanced + interactions
        lr_int = make_lr()
        lr_int.fit(X_train_int, y_train)
        prob_int = lr_int.predict_proba(X_test_int)[:, 1]
        pred_int = (prob_int >= 0.5).astype(int)
        m_int = compute_metrics(y_test, pred_int, prob_int)

        fold_rows.append(
            {"fold": fold_idx, "spec": "enhanced_with_interactions", **m_int}
        )

        print(
            f"Fold {fold_idx}: AUC base={m_base['auc']:.4f} vs inter={m_int['auc']:.4f} | PR-AUC base={m_base['pr_auc']:.4f} vs inter={m_int['pr_auc']:.4f}"
        )

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(out_folds, index=False)
    print(f"\nSaved fold results -> {out_folds}")

    agg = folds.groupby("spec")[metrics_list].mean().reset_index()
    agg.to_csv(out_agg, index=False)
    print(f"Saved aggregated comparison -> {out_agg}")
    print("\nAggregated (mean across folds):")
    print(agg.to_string(index=False))

    # Significance via fold deltas (inter - base) + bootstrap CI/p
    sig_rows = []
    pivot = folds.pivot_table(
        index="fold", columns="spec", values=metrics_list, aggfunc="mean"
    )

    for metric in metrics_list:
        if ("enhanced_with_interactions" not in pivot[metric].columns) or (
            "enhanced_no_interactions" not in pivot[metric].columns
        ):
            continue
        deltas = (
            pivot[metric]["enhanced_with_interactions"]
            - pivot[metric]["enhanced_no_interactions"]
        ).values
        mean_delta = float(np.nanmean(deltas))
        ci_lo, ci_hi, p = bootstrap_ci(deltas)

        sig_rows.append(
            {
                "metric": metric,
                "mean_delta": mean_delta,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "bootstrap_p": p,
                "n_folds": int(np.sum(~np.isnan(deltas))),
            }
        )

    sig = pd.DataFrame(sig_rows)
    sig.to_csv(out_sig, index=False)
    print(f"\nSaved interaction significance tests -> {out_sig}")
    print(sig.to_string(index=False))

    # Fit final model on full data for interpretability (coefficients)
    lr_full = make_lr()
    lr_full.fit(df[inter_cols], y)
    coefs = lr_full.named_steps["clf"].coef_.flatten()
    coef_df = pd.DataFrame({"feature": inter_cols, "coefficient": coefs})
    coef_df["abs_coef"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False)
    coef_df.to_csv(out_coef, index=False)
    print(f"\nSaved final LR coefficients (with interactions) -> {out_coef}")
    print(coef_df.head(12).to_string(index=False))

    # Simple coefficient plot
    import matplotlib.pyplot as plt

    top = coef_df.head(12).iloc[::-1]  # reverse for nicer plot
    plt.figure(figsize=(10, 6))
    plt.barh(top["feature"], top["coefficient"])
    plt.axvline(0, linewidth=1)
    plt.title(
        "Top Logistic Regression Coefficients (Enhanced + Bias×Retail interactions)"
    )
    plt.xlabel("Coefficient")
    plt.tight_layout()
    out_png = PLOTS_DIR / "12_interaction_coefficients.png"
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"Saved plot -> {out_png}")

    print("\n--- Done ---")


if __name__ == "__main__":
    main()
