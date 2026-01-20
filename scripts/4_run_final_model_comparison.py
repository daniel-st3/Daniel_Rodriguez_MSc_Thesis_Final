from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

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
    # ROC AUC fails if only one class exists in y_true
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")


def safe_pr_auc(y_true, y_prob):
    # Average precision requires at least one positive label
    if np.sum(y_true) == 0:
        return float("nan")
    try:
        return float(average_precision_score(y_true, y_prob))
    except Exception:
        return float("nan")


def compute_metrics(y_true, y_pred, y_prob):
    return {
        # Legacy metrics retained for prior plots.
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),  # F1 for class=1 ("UP")
        # Thesis-safe
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_down": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_up": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc": safe_roc_auc(y_true, y_prob),
        "pr_auc": safe_pr_auc(y_true, y_prob),
    }


# -----------------------------
# Main
# -----------------------------
def main():
    ROOT = Path(__file__).resolve().parents[1]
    DATASET_PATH = ROOT / "data" / "3_final_modeling_dataset.csv"

    OUT_RESULTS = ROOT / "data" / "model_comparison_results.csv"
    OUT_FOLDS = ROOT / "data" / "model_comparison_results_folds.csv"
    OUT_OOF = ROOT / "data" / "model_oof_predictions.csv"
    OUT_COEF = ROOT / "data" / "4_logreg_coefficients_enhanced.csv"

    print(
        "\n--- Running Final Model Comparison (DATE-based CV + thesis-safe metrics) ---"
    )
    print(f"Loading dataset: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH, parse_dates=["date"])
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()

    required = {"date", "ticker", "target_up"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    # Quick dataset sanity
    dates = (
        pd.Series(df["date"].dt.normalize().unique())
        .sort_values()
        .reset_index(drop=True)
    )
    print(
        f"Rows: {len(df)} | Tickers: {df['ticker'].nunique()} | Date range: {dates.min()} -> {dates.max()}"
    )
    print(f"Overall UP rate: {df['target_up'].mean():.4f}")

    # Feature sets (keep your thesis logic)
    technical = ["rsi", "macd", "macd_signal"]
    baseline_extra = ["avg_sentiment", "n_articles"]

    bias = ["avg_bias", "disp_bias"]
    retail = ["retail_sentiment", "n_retail_posts"]

    FEATURE_SETS = {
        "baseline": technical + baseline_extra,
        "bias_only": technical + baseline_extra + bias,
        "retail_only": technical + baseline_extra + retail,
        "enhanced": technical + baseline_extra + bias + retail,
    }

    # Validate feature columns exist
    for fs_name, cols in FEATURE_SETS.items():
        miss = [c for c in cols if c not in df.columns]
        if miss:
            raise ValueError(f"[FEATURE SET ERROR] {fs_name} missing columns: {miss}")

    # Models
    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=3000, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=600,
            random_state=42,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    # Date-based CV
    tscv = TimeSeriesSplit(n_splits=5)

    fold_rows = []
    agg_rows = []
    oof_rows = []

    for model_name, model in models.items():
        print(f"\n===== Evaluating Model: {model_name} =====")

        for fs_name, cols in FEATURE_SETS.items():
            print(f"--- Running {model_name} ({fs_name}) ---")

            fold_metrics = []

            for fold_idx, (train_date_idx, test_date_idx) in enumerate(
                tscv.split(dates), start=1
            ):
                train_dates = set(dates.iloc[train_date_idx].tolist())
                test_dates = set(dates.iloc[test_date_idx].tolist())

                train_mask = df["date"].dt.normalize().isin(train_dates)
                test_mask = df["date"].dt.normalize().isin(test_dates)

                train = df.loc[train_mask].copy()
                test = df.loc[test_mask].copy()

                X_train = train[cols].copy()
                y_train = train["target_up"].astype(int).values

                X_test = test[cols].copy()
                y_test = test["target_up"].astype(int).values

                # Fail fast if NaNs exist
                if X_train.isna().any().any() or X_test.isna().any().any():
                    nan_cols = sorted(
                        set(
                            X_train.columns[X_train.isna().any()].tolist()
                            + X_test.columns[X_test.isna().any()].tolist()
                        )
                    )
                    raise ValueError(
                        f"NaNs found in features for {fs_name}: {nan_cols}. Fix upstream merging/filling."
                    )

                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)

                # predict_proba available for these models/pipeline
                y_prob = model.predict_proba(X_test)[:, 1]

                m = compute_metrics(y_test, y_pred, y_prob)
                m.update(
                    {
                        "model": model_name,
                        "feature_set": fs_name,
                        "fold": fold_idx,
                        "n_train": int(len(train)),
                        "n_test": int(len(test)),
                        "pos_rate_test": float(np.mean(y_test)),
                    }
                )

                fold_rows.append(m)
                fold_metrics.append(m)

                # Save OOF predictions (for backtests / confusion matrices later)
                tmp = test[["date", "ticker"]].copy()
                tmp["model"] = model_name
                tmp["feature_set"] = fs_name
                tmp["fold"] = fold_idx
                tmp["y_true"] = y_test
                tmp["y_pred"] = y_pred
                tmp["y_prob_up"] = y_prob
                oof_rows.append(tmp)

            fold_df = pd.DataFrame(fold_metrics)

            # Aggregate
            agg = {
                "model": model_name,
                "feature_set": fs_name,
                "accuracy": float(np.nanmean(fold_df["accuracy"])),
                "precision": float(np.nanmean(fold_df["precision"])),
                "recall": float(np.nanmean(fold_df["recall"])),
                "f1": float(np.nanmean(fold_df["f1"])),
                "auc": float(np.nanmean(fold_df["auc"])),
                "balanced_accuracy": float(np.nanmean(fold_df["balanced_accuracy"])),
                "f1_macro": float(np.nanmean(fold_df["f1_macro"])),
                "pr_auc": float(np.nanmean(fold_df["pr_auc"])),
                "f1_std": float(np.nanstd(fold_df["f1"])),
                "f1_macro_std": float(np.nanstd(fold_df["f1_macro"])),
            }
            agg_rows.append(agg)

            print(
                f"   {fs_name}: "
                f"F1={agg['f1']:.4f} | MacroF1={agg['f1_macro']:.4f} | "
                f"BalAcc={agg['balanced_accuracy']:.4f} | AUC={agg['auc']:.4f}"
            )

    # Save outputs
    pd.DataFrame(agg_rows).to_csv(OUT_RESULTS, index=False)
    pd.DataFrame(fold_rows).to_csv(OUT_FOLDS, index=False)

    oof = pd.concat(oof_rows, ignore_index=True)
    oof.to_csv(OUT_OOF, index=False)

    print("\n--- Saved outputs ---")
    print(f"Aggregated results -> {OUT_RESULTS}")
    print(f"Fold results       -> {OUT_FOLDS}")
    print(f"OOF predictions    -> {OUT_OOF}")

    # Fit interpretable LR on FULL DATA (enhanced) for coefficients
    print(
        "\nFitting interpretable Logistic Regression on FULL DATA (enhanced) for coefficients..."
    )
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000, class_weight="balanced", random_state=42
                ),
            ),
        ]
    )
    X_full = df[FEATURE_SETS["enhanced"]].copy()
    y_full = df["target_up"].astype(int).values
    lr.fit(X_full, y_full)

    coef = lr.named_steps["clf"].coef_[0]
    features = FEATURE_SETS["enhanced"]

    coef_df = pd.DataFrame(
        {
            "feature": features,
            "coefficient": coef,
            "abs_coefficient": np.abs(coef),
            "odds_ratio_exp_coef": np.exp(
                coef
            ),  # odds ratio per 1 std (because we scale)
        }
    ).sort_values("abs_coefficient", ascending=False)

    coef_df.to_csv(OUT_COEF, index=False)
    print(f"Saved LR coefficients -> {OUT_COEF}")
    print("\nTop coefficients:")
    print(coef_df.head(12).to_string(index=False))

    print("\n--- Done ---")


if __name__ == "__main__":
    main()
