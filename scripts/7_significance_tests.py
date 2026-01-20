from pathlib import Path
import numpy as np
import pandas as pd


def bootstrap_ci(deltas, n_boot=5000, seed=42, alpha=0.05):
    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas, dtype=float)
    deltas = deltas[~np.isnan(deltas)]

    if len(deltas) == 0:
        return np.nan, np.nan, np.nan

    if np.allclose(deltas, 0.0):
        return 0.0, 0.0, 1.0

    boots = []
    for _ in range(n_boot):
        sample = rng.choice(deltas, size=len(deltas), replace=True)
        boots.append(np.mean(sample))
    boots = np.array(boots)

    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))

    p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
    p = float(min(max(p, 0.0), 1.0))
    return lo, hi, p


def main():
    ROOT = Path(__file__).resolve().parents[1]
    folds_path = ROOT / "data" / "model_comparison_results_folds.csv"
    out_path = ROOT / "data" / "significance_tests_metrics.csv"

    print("Loading fold-level model results...")
    df = pd.read_csv(folds_path)

    required = {"model", "feature_set", "fold"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in folds file: {missing}")

    # Choose which metrics to test (only those that exist)
    candidate_metrics = ["f1_macro", "balanced_accuracy", "auc", "pr_auc", "f1"]
    metrics_to_test = [m for m in candidate_metrics if m in df.columns]
    print("Testing metrics:", metrics_to_test)

    comparisons = [
        ("bias_only", "baseline"),
        ("retail_only", "baseline"),
        ("enhanced", "baseline"),
        ("enhanced", "bias_only"),
        ("enhanced", "retail_only"),
    ]

    rows = []
    for model_name in sorted(df["model"].unique()):
        sub = df[df["model"] == model_name]

        for metric in metrics_to_test:
            pivot = sub.pivot_table(
                index="fold", columns="feature_set", values=metric, aggfunc="mean"
            )

            for a, b in comparisons:
                if a not in pivot.columns or b not in pivot.columns:
                    continue

                deltas = (pivot[a] - pivot[b]).values
                mean_delta = float(np.nanmean(deltas))
                ci_lo, ci_hi, p_boot = bootstrap_ci(deltas)

                rows.append(
                    {
                        "model": model_name,
                        "metric": metric,
                        "comparison": f"{a} - {b}",
                        "mean_delta": mean_delta,
                        "ci_low": ci_lo,
                        "ci_high": ci_hi,
                        "bootstrap_p": p_boot,
                        "n_folds": int(np.sum(~np.isnan(deltas))),
                    }
                )

    out = pd.DataFrame(rows).sort_values(["metric", "model", "comparison"])
    out.to_csv(out_path, index=False)

    print(f"Saved significance tests -> {out_path}")
    print("\nPreview (top 30 rows):")
    print(out.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
