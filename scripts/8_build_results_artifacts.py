from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Helpers
# -----------------------------
def _require_cols(df, cols, label):
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"[{label}] missing required columns: {sorted(missing)}")


def _latex_escape(x: str) -> str:
    if x is None:
        return ""
    s = str(x)
    s = s.replace("\\", r"\textbackslash ")
    s = s.replace("&", r"\&")
    s = s.replace("%", r"\%")
    s = s.replace("$", r"\$")
    s = s.replace("#", r"\#")
    s = s.replace("_", r"\_")
    s = s.replace("{", r"\{")
    s = s.replace("}", r"\}")
    s = s.replace("~", r"\textasciitilde ")
    s = s.replace("^", r"\textasciicircum ")
    return s


def df_to_latex_simple(df: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    cols = list(df.columns)

    aligns = []
    for c in cols:
        aligns.append("r" if pd.api.types.is_numeric_dtype(df[c]) else "l")
    align_str = "".join(aligns)

    lines = []
    lines.append(r"\begin{tabular}{" + align_str + r"}")
    lines.append(r"\hline")
    lines.append(" & ".join([_latex_escape(c) for c in cols]) + r" \\")
    lines.append(r"\hline")

    for _, row in df.iterrows():
        out_cells = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                out_cells.append("")
            elif pd.api.types.is_numeric_dtype(df[c]):
                out_cells.append(float_format.format(float(v)))
            else:
                out_cells.append(_latex_escape(v))
        lines.append(" & ".join(out_cells) + r" \\")

    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


# -----------------------------
# Main
# -----------------------------
def main():
    ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = ROOT / "data"
    PLOTS_DIR = ROOT / "plots" / "final_thesis_plots"
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    models_path = DATA_DIR / "model_comparison_results.csv"
    baselines_path = DATA_DIR / "naive_baselines_results.csv"

    out_vs_base = DATA_DIR / "results_vs_baselines.csv"
    out_vs_persist = DATA_DIR / "results_vs_persistence.csv"
    out_latex = DATA_DIR / "results_table_latex.txt"
    out_plot = PLOTS_DIR / "10_models_vs_baselines.png"

    print("\n--- Building Results Artifacts (models vs baselines) ---")
    print(f"Project root: {ROOT}")
    print(f"Loading models: {models_path}")
    print(f"Loading baselines: {baselines_path}")

    df_m = pd.read_csv(models_path)
    df_b = pd.read_csv(baselines_path)

    needed_m = [
        "model",
        "feature_set",
        "f1_macro",
        "balanced_accuracy",
        "auc",
        "pr_auc",
        "f1",
    ]
    needed_b = ["baseline", "f1_macro", "balanced_accuracy", "auc", "pr_auc", "f1"]
    _require_cols(df_m, needed_m, "MODEL_RESULTS")
    _require_cols(df_b, needed_b, "BASELINE_RESULTS")

    baseline_main = "always_up"
    baseline_persist = "persistence_prev_day_same_ticker"

    if baseline_main not in set(df_b["baseline"]):
        raise ValueError(
            f"Baseline '{baseline_main}' not found in naive_baselines_results.csv"
        )
    if baseline_persist not in set(df_b["baseline"]):
        raise ValueError(
            f"Baseline '{baseline_persist}' not found in naive_baselines_results.csv"
        )

    b_main = df_b[df_b["baseline"] == baseline_main].iloc[0]
    b_persist = df_b[df_b["baseline"] == baseline_persist].iloc[0]

    metrics = ["f1", "f1_macro", "balanced_accuracy", "auc", "pr_auc"]

    # Best overall (AUC then MacroF1)
    df_m_rank = df_m.copy()
    df_m_rank["rank_key"] = df_m_rank["auc"] + 0.01 * df_m_rank["f1_macro"]
    best_row = df_m_rank.sort_values("rank_key", ascending=False).iloc[0]

    print("\nBest overall (ranked by AUC, tie-break MacroF1):")
    print(
        f"  -> {best_row['model']} | {best_row['feature_set']} | AUC={best_row['auc']:.4f} | MacroF1={best_row['f1_macro']:.4f}"
    )

    rows_vs_main = []
    rows_vs_persist = []

    for _, r in df_m.iterrows():
        row1 = {"model": r["model"], "feature_set": r["feature_set"]}
        row2 = {"model": r["model"], "feature_set": r["feature_set"]}

        for m in metrics:
            row1[m] = float(r[m])
            row1[f"delta_vs_{baseline_main}_{m}"] = float(r[m] - float(b_main[m]))

            row2[m] = float(r[m])
            row2[f"delta_vs_{baseline_persist}_{m}"] = float(r[m] - float(b_persist[m]))

        rows_vs_main.append(row1)
        rows_vs_persist.append(row2)

    out1 = pd.DataFrame(rows_vs_main).sort_values(["auc", "f1_macro"], ascending=False)
    out2 = pd.DataFrame(rows_vs_persist).sort_values(
        ["auc", "f1_macro"], ascending=False
    )

    out1.to_csv(out_vs_base, index=False)
    out2.to_csv(out_vs_persist, index=False)
    print(f"\nSaved -> {out_vs_base}")
    print(f"Saved -> {out_vs_persist}")

    # Thesis compact table (baselines + top 6 models vs persistence)
    compact_cols = [
        "model",
        "feature_set",
        "f1_macro",
        "balanced_accuracy",
        "auc",
        "pr_auc",
    ]
    top6 = out2[compact_cols].head(6).copy()

    base_rows = pd.DataFrame(
        [
            {
                "model": "BASELINE",
                "feature_set": baseline_main,
                "f1_macro": float(b_main["f1_macro"]),
                "balanced_accuracy": float(b_main["balanced_accuracy"]),
                "auc": float(b_main["auc"]),
                "pr_auc": float(b_main["pr_auc"]),
            },
            {
                "model": "BASELINE",
                "feature_set": baseline_persist,
                "f1_macro": float(b_persist["f1_macro"]),
                "balanced_accuracy": float(b_persist["balanced_accuracy"]),
                "auc": float(b_persist["auc"]),
                "pr_auc": float(b_persist["pr_auc"]),
            },
        ]
    )

    table = pd.concat([base_rows, top6], ignore_index=True)
    latex = df_to_latex_simple(table, float_format="{:.4f}")
    out_latex.write_text(latex, encoding="utf-8")
    print(f"Saved LaTeX table -> {out_latex}")

    # Plot: best model vs baselines
    labels = ["F1 (UP)", "MacroF1", "BalAcc", "AUC", "PR-AUC"]
    x = np.arange(len(labels))
    width = 0.28

    best_vals = [
        float(best_row["f1"]),
        float(best_row["f1_macro"]),
        float(best_row["balanced_accuracy"]),
        float(best_row["auc"]),
        float(best_row["pr_auc"]),
    ]
    up_vals = [
        float(b_main["f1"]),
        float(b_main["f1_macro"]),
        float(b_main["balanced_accuracy"]),
        float(b_main["auc"]),
        float(b_main["pr_auc"]),
    ]
    persist_vals = [
        float(b_persist["f1"]),
        float(b_persist["f1_macro"]),
        float(b_persist["balanced_accuracy"]),
        float(b_persist["auc"]),
        float(b_persist["pr_auc"]),
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, up_vals, width, label=f"Baseline: {baseline_main}")
    ax.bar(x, persist_vals, width, label=f"Baseline: {baseline_persist}")
    ax.bar(
        x + width,
        best_vals,
        width,
        label=f"Best model: {best_row['model']} ({best_row['feature_set']})",
    )

    ax.set_title(
        "Models vs Naive Baselines (Thesis-safe metrics)", fontsize=14, weight="bold"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(out_plot, dpi=300)
    plt.close()

    print(f"Saved plot -> {out_plot}")
    print("\n--- Done ---")


if __name__ == "__main__":
    main()
