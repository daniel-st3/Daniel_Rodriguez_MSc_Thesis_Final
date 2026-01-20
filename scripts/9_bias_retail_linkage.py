# scripts/9_bias_retail_linkage.py

import warnings

warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd

# Use statsmodels for fixed-effects regression with clustered SEs.
import statsmodels.formula.api as smf


# -----------------------------
# Helpers
# -----------------------------
def infer_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Could not find any of these columns: {candidates}")


def add_group_lags(df: pd.DataFrame, group_col: str, cols: list, lags=(1, 2)):
    df = df.copy()
    g = df.groupby(group_col, sort=False)
    for col in cols:
        for L in lags:
            df[f"{col}_lag{L}"] = g[col].shift(L)
    return df


def fit_fe_ols(formula: str, data: pd.DataFrame, cluster_col: str):
    """
    Fixed effects via C(ticker) and clustered SE by ticker.
    """
    m = smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data[cluster_col]}
    )
    return m


def tidy_result(model, model_name: str, depvar: str):
    params = model.params
    bse = model.bse
    pvals = model.pvalues
    ci = model.conf_int()
    out = pd.DataFrame(
        {
            "term": params.index,
            "coef": params.values,
            "se": bse.values,
            "p_value": pvals.values,
            "ci_low": ci[0].values,
            "ci_high": ci[1].values,
        }
    )
    out["model_name"] = model_name
    out["depvar"] = depvar
    out["nobs"] = int(model.nobs)
    out["r2"] = float(model.rsquared)
    return out


def save_latex_like_table(df_terms: pd.DataFrame, out_path: Path, title: str):
    """
    Minimal LaTeX-friendly table string (no external deps).
    """
    keep = df_terms.copy()
    keep = keep[
        [
            "model_name",
            "depvar",
            "term",
            "coef",
            "se",
            "p_value",
            "ci_low",
            "ci_high",
            "nobs",
            "r2",
        ]
    ]

    lines = []
    lines.append(title)
    lines.append("=" * len(title))
    lines.append("")
    for (mn, dv), sub in keep.groupby(["model_name", "depvar"], sort=False):
        lines.append(f"[{mn}] Depvar: {dv}")
        lines.append(sub.to_string(index=False))
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------
# Main
# -----------------------------
def main():
    ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = ROOT / "data"
    PLOTS_DIR = ROOT / "plots" / "final_thesis_plots"
    OUT_DIR = DATA_DIR

    dataset_path = DATA_DIR / "3_final_modeling_dataset.csv"

    out_csv = OUT_DIR / "bias_retail_linkage_models.csv"
    out_txt = OUT_DIR / "bias_retail_linkage_models_latex.txt"

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- Bias → Retail Sentiment Linkage (FE + lags + AR + reverse check) ---")
    print(f"Loading dataset: {dataset_path}")

    df = pd.read_csv(dataset_path)

    date_col = infer_col(df, ["date", "Date", "day", "timestamp"])
    ticker_col = infer_col(df, ["ticker", "Ticker", "symbol", "Symbol"])

    # Core columns we need
    retail_sent_col = infer_col(
        df, ["retail_sentiment", "reddit_sentiment", "sentiment_retail"]
    )
    retail_posts_col = infer_col(df, ["n_retail_posts", "reddit_posts", "retail_posts"])
    avg_bias_col = infer_col(df, ["avg_bias"])
    disp_bias_col = infer_col(df, ["disp_bias"])
    avg_news_sent_col = infer_col(df, ["avg_sentiment"])
    n_articles_col = infer_col(df, ["n_articles"])

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = (
        df.dropna(subset=[date_col])
        .sort_values([ticker_col, date_col])
        .reset_index(drop=True)
    )

    # Basic transforms
    df["log_articles"] = np.log1p(
        pd.to_numeric(df[n_articles_col], errors="coerce").fillna(0)
    )
    df["log_posts"] = np.log1p(
        pd.to_numeric(df[retail_posts_col], errors="coerce").fillna(0)
    )
    df["dow"] = df[date_col].dt.dayofweek

    # Retail sentiment is only meaningful when there are posts.
    # Create an "active" version (NaN on zero-post days) for cleaner linkage tests.
    df["retail_sent_active"] = pd.to_numeric(df[retail_sent_col], errors="coerce")
    df.loc[df[retail_posts_col].fillna(0) <= 0, "retail_sent_active"] = np.nan

    # Coverage diagnostics
    print(
        f"Rows: {len(df):,} | Tickers: {df[ticker_col].nunique()} | Date range: {df[date_col].min().date()} -> {df[date_col].max().date()}"
    )
    miss_active = df["retail_sent_active"].isna().mean()
    print(
        f"Retail sentiment active missing% (includes zero-post days): {miss_active:.2%}"
    )
    print(
        f"Days with >=1 retail post: {(df[retail_posts_col].fillna(0) > 0).mean():.2%}"
    )

    # Build lag features (within ticker)
    lag_cols = [
        "retail_sent_active",
        "log_posts",
        avg_bias_col,
        disp_bias_col,
        avg_news_sent_col,
        "log_articles",
    ]
    df = add_group_lags(df, ticker_col, lag_cols, lags=(1, 2))

    # Optional: winsorize extreme sentiment noise a bit (thesis-safe robustness)
    # Comment out if you prefer raw.
    df["retail_sent_active_w"] = df["retail_sent_active"].clip(lower=-1, upper=1)

    # -----------------------------
    # Model set
    # -----------------------------
    results = []

    # A) SAME-DAY association (active days only)
    # retail_sent ~ bias + disp + news_sent + volume + FE(ticker) + FE(dow)
    A = df.dropna(
        subset=[
            "retail_sent_active_w",
            avg_bias_col,
            disp_bias_col,
            avg_news_sent_col,
            "log_articles",
        ]
    )
    formula_A = f"retail_sent_active_w ~ {avg_bias_col} + {disp_bias_col} + {avg_news_sent_col} + log_articles + C({ticker_col}) + C(dow)"
    mA = fit_fe_ols(formula_A, A, ticker_col)
    print("\n[A] Same-day association (active days) fitted.")
    results.append(tidy_result(mA, "A_same_day_active", "retail_sent_active"))

    # B) LAG-1 temporal precedence (active days only)
    # retail_sent_t ~ bias_{t-1} + disp_{t-1} + news_sent_{t-1} + volume_{t-1} + FE
    B = df.dropna(
        subset=[
            "retail_sent_active_w",
            f"{avg_bias_col}_lag1",
            f"{disp_bias_col}_lag1",
            f"{avg_news_sent_col}_lag1",
            "log_articles_lag1",
        ]
    )
    formula_B = f"retail_sent_active_w ~ {avg_bias_col}_lag1 + {disp_bias_col}_lag1 + {avg_news_sent_col}_lag1 + log_articles_lag1 + C({ticker_col}) + C(dow)"
    mB = fit_fe_ols(formula_B, B, ticker_col)
    print("[B] Lag-1 association (active days) fitted.")
    results.append(tidy_result(mB, "B_lag1_active", "retail_sent_active"))

    # AR(1) specification with lagged bias (active days only).
    # retail_sent_t ~ retail_sent_{t-1} + bias_{t-1} + disp_{t-1} + controls + FE
    C = df.dropna(
        subset=[
            "retail_sent_active_w",
            "retail_sent_active_lag1",
            f"{avg_bias_col}_lag1",
            f"{disp_bias_col}_lag1",
            f"{avg_news_sent_col}_lag1",
            "log_articles_lag1",
        ]
    )
    formula_C = f"retail_sent_active_w ~ retail_sent_active_lag1 + {avg_bias_col}_lag1 + {disp_bias_col}_lag1 + {avg_news_sent_col}_lag1 + log_articles_lag1 + C({ticker_col}) + C(dow)"
    mC = fit_fe_ols(formula_C, C, ticker_col)
    print("[C] AR(1) + lag-1 bias (active days) fitted.")
    results.append(tidy_result(mC, "C_AR1_plus_lag1_bias", "retail_sent_active"))

    # D) Activity linkage: do bias features predict retail posting volume?
    # log_posts_t ~ bias_{t-1} + disp_{t-1} + controls + FE (all days)
    D = df.dropna(
        subset=[
            "log_posts",
            f"{avg_bias_col}_lag1",
            f"{disp_bias_col}_lag1",
            f"{avg_news_sent_col}_lag1",
            "log_articles_lag1",
        ]
    )
    formula_D = f"log_posts ~ {avg_bias_col}_lag1 + {disp_bias_col}_lag1 + {avg_news_sent_col}_lag1 + log_articles_lag1 + C({ticker_col}) + C(dow)"
    mD = fit_fe_ols(formula_D, D, ticker_col)
    print("[D] Bias → retail activity (log posts) fitted.")
    results.append(tidy_result(mD, "D_bias_to_activity_log_posts", "log_posts"))

    # E) Reverse-direction check:
    # disp_bias_t ~ disp_bias_{t-1} + retail_sent_{t-1} + controls + FE
    # If retail_sent_lag1 is NOT significant while bias_lag1 is, that supports (but does not prove) directionality.
    E = df.dropna(
        subset=[
            disp_bias_col,
            f"{disp_bias_col}_lag1",
            "retail_sent_active_lag1",
            f"{avg_news_sent_col}_lag1",
            "log_articles_lag1",
        ]
    )
    formula_E = f"{disp_bias_col} ~ {disp_bias_col}_lag1 + retail_sent_active_lag1 + {avg_news_sent_col}_lag1 + log_articles_lag1 + C({ticker_col}) + C(dow)"
    mE = fit_fe_ols(formula_E, E, ticker_col)
    print("[E] Reverse check (sentiment→bias?) fitted.")
    results.append(tidy_result(mE, "E_reverse_sent_to_bias_disp", "disp_bias"))

    # Save all regression outputs
    out = pd.concat(results, ignore_index=True)
    out.to_csv(out_csv, index=False)
    print(f"\nSaved regression outputs -> {out_csv}")

    save_latex_like_table(
        out, out_txt, title="Bias ↔ Retail Sentiment Linkage Models (FE + clustered SE)"
    )
    print(f"Saved LaTeX-friendly text table -> {out_txt}")

    # -----------------------------
    # Thesis-ready plot: coefficient forest for key terms (Model C + Model D)
    # -----------------------------
    import matplotlib.pyplot as plt

    key_models = ["C_AR1_plus_lag1_bias", "D_bias_to_activity_log_posts"]
    key_terms = [
        f"{avg_bias_col}_lag1",
        f"{disp_bias_col}_lag1",
        f"{avg_news_sent_col}_lag1",
        "log_articles_lag1",
        "retail_sent_active_lag1",
    ]

    plot_df = out[
        (out["model_name"].isin(key_models)) & (out["term"].isin(key_terms))
    ].copy()
    plot_df["label"] = plot_df["model_name"] + " :: " + plot_df["term"]

    if len(plot_df) > 0:
        plot_df = plot_df.sort_values("coef").reset_index(drop=True)
        y = np.arange(len(plot_df))

        plt.figure(figsize=(11, max(4, 0.45 * len(plot_df))))
        plt.errorbar(
            plot_df["coef"],
            y,
            xerr=[
                plot_df["coef"] - plot_df["ci_low"],
                plot_df["ci_high"] - plot_df["coef"],
            ],
            fmt="o",
            capsize=3,
        )
        plt.axvline(0, linewidth=1)
        plt.yticks(y, plot_df["label"])
        plt.title(
            "Linkage Evidence: Lagged Bias Predicting Retail Sentiment / Activity (FE, clustered SE)"
        )
        plt.xlabel("Coefficient (95% CI)")
        plt.tight_layout()

        out_png = PLOTS_DIR / "11_bias_retail_linkage_coeffs.png"
        plt.savefig(out_png, dpi=200)
        plt.close()
        print(f"Saved plot -> {out_png}")
    else:
        print("Skipping plot: key terms not found in regression output.")

    # Console summary for quick inspection.
    print("\n--- QUICK READ (focus on Model C terms) ---")
    c_terms = out[
        (out["model_name"] == "C_AR1_plus_lag1_bias")
        & (
            out["term"].isin(
                [
                    f"{avg_bias_col}_lag1",
                    f"{disp_bias_col}_lag1",
                    "retail_sent_active_lag1",
                ]
            )
        )
    ].sort_values("term")
    if len(c_terms) > 0:
        print(
            c_terms[["term", "coef", "ci_low", "ci_high", "p_value"]].to_string(
                index=False
            )
        )
    else:
        print("Model C key terms not found. Check column names in dataset.")

    print("\n--- Done ---")


if __name__ == "__main__":
    main()
