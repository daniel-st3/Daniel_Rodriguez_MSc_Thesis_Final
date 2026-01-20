import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

# ------------------------------------------------------------
# Final thesis plots (EDA + model radar).
# ------------------------------------------------------------


def _project_root() -> Path:
    """
    Resolve project root reliably even if you run the script from another folder.
    Assumes this file is in: <root>/scripts/final_eda.py
    """
    return Path(__file__).resolve().parents[1]


def _normalize_label(x):
    """
    Fix the duplicated-label bug you saw in the 'full distribution' plot.
    Root cause: strings like 'Least Biased' vs ' Least Biased' (leading space),
    or weird multiple spaces inside the label.
    """
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    x = " ".join(x.split())  # collapses repeated whitespace
    return x


def create_all_thesis_plots():
    # Generate all thesis plots in one run.
    print("--- Generating All Final Thesis Plots ---")

    # project paths (robust)
    ROOT = _project_root()
    data_dir = ROOT / "data"
    plots_dir = ROOT / "plots" / "final_thesis_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"Project root detected as: {ROOT}")
    print(f"All plots will be saved to: {plots_dir}")

    # Plot styling configuration.
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.edgecolor": ".8",
            "axes.labelcolor": ".3",
            "xtick.color": ".3",
            "ytick.color": ".3",
            "text.color": ".3",
            "font.family": "sans-serif",
        },
    )

    # palette for 5-label spectrum
    PALETTE = {
        "Right": "#d62828",
        "Right-Center": "#f77f00",
        "Center": "#adb5bd",
        "Left-Center": "#48cae4",
        "Left": "#0077b6",
    }
    FALLBACK_COLOR = "#808080"
    bias_order = ["Right", "Right-Center", "Center", "Left-Center", "Left"]

    # load data from earlier steps
    try:
        df_articles = pd.read_csv(data_dir / "1_articles_filtered_and_enriched.csv")
        df_daily = pd.read_csv(data_dir / "2_daily_features_corrected.csv")
        df_model = pd.read_csv(data_dir / "3_final_modeling_dataset.csv")
    except FileNotFoundError as e:
        print(f"Error: Missing data file -> {e}")
        print("Please run the earlier scripts first.")
        return

    # -----------------------------
    # Standardize dates + labels
    # -----------------------------
    # pick the correct datetime column for articles
    if "published_date" in df_articles.columns:
        date_col = "published_date"
    elif "published_at" in df_articles.columns:
        date_col = "published_at"
    else:
        raise ValueError(
            "Could not find an article date column. Expected 'published_date' or 'published_at'."
        )

    df_articles["date"] = pd.to_datetime(df_articles[date_col], errors="coerce").dt.date
    df_articles.dropna(subset=["date"], inplace=True)
    df_articles["date"] = pd.to_datetime(df_articles["date"])

    # clean bias labels to prevent duplicates in plots
    if "bias_label" not in df_articles.columns:
        raise ValueError("Missing column: df_articles['bias_label']")

    df_articles["bias_label"] = df_articles["bias_label"].apply(_normalize_label)

    # daily + model dates
    if "date" not in df_daily.columns:
        raise ValueError("Missing column: df_daily['date']")
    if "date" not in df_model.columns:
        raise ValueError("Missing column: df_model['date']")

    df_daily["date"] = pd.to_datetime(df_daily["date"])
    df_model["date"] = pd.to_datetime(df_model["date"])
    df_model.set_index("date", inplace=True)

    # Save cleaned label counts for appendix or validation.
    (
        df_articles["bias_label"]
        .value_counts()
        .rename_axis("bias_label")
        .reset_index(name="n_articles")
        .to_csv(plots_dir / "0_bias_label_counts_cleaned.csv", index=False)
    )

    # -----------------------------
    # 1) Bias distribution (spectrum only)
    # -----------------------------
    print("1. Generating Political Bias Distribution (spectrum only, cleaned)...")

    spectrum = df_articles[df_articles["bias_label"].isin(bias_order)].copy()
    counts = spectrum["bias_label"].value_counts().reindex(bias_order, fill_value=0)

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = [PALETTE.get(k, FALLBACK_COLOR) for k in counts.index]
    bars = ax.barh(counts.index, counts.values, color=colors, height=0.6)

    ax.set_title(
        "Distribution of News Articles by Political Bias (Spectrum Only)",
        fontsize=18,
        pad=15,
        weight="bold",
    )
    ax.set_xlabel("Number of Articles", fontsize=12)
    ax.set_ylabel("Political Bias Category", fontsize=12)

    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    # bar labels (safe across matplotlib versions)
    if hasattr(ax, "bar_label"):
        ax.bar_label(bars, fmt="{:,.0f}", padding=5, fontsize=11, color=".2")

    # clean spines
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

    plt.tight_layout()
    plt.savefig(plots_dir / "1_bias_distribution.png", dpi=300)
    plt.close(fig)

    # -----------------------------
    # 1b) Bias distribution (full labels)
    # -----------------------------
    print("1b. Generating Full Distribution by Bias Label (cleaned)...")

    full_counts = df_articles["bias_label"].value_counts()
    full_counts = full_counts.sort_values(
        ascending=True
    )  # for a nicer horizontal bar chart

    fig, ax = plt.subplots(figsize=(16, 9))
    full_colors = []
    for label in full_counts.index:
        # color spectrum labels with palette, everything else fallback
        full_colors.append(PALETTE.get(label, FALLBACK_COLOR))

    bars = ax.barh(full_counts.index, full_counts.values, color=full_colors, height=0.6)

    ax.set_title(
        "Full Distribution of News Articles by Bias Label",
        fontsize=20,
        pad=18,
        weight="bold",
    )
    ax.set_xlabel("Number of Articles", fontsize=12)
    ax.set_ylabel("Bias Label", fontsize=12)

    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    if hasattr(ax, "bar_label"):
        ax.bar_label(bars, fmt="{:,.0f}", padding=5, fontsize=11, color=".2")

    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

    plt.tight_layout()
    plt.savefig(plots_dir / "1_full_bias_distribution.png", dpi=300)
    plt.close(fig)

    # -----------------------------
    # 2) Sentiment by bias spectrum
    # -----------------------------
    print("2. Generating Sentiment by Bias Spectrum...")

    df_plot_s = df_articles[df_articles["bias_label"].isin(bias_order)].copy()

    # Restrict to categories present in the data.
    present_order = [b for b in bias_order if b in set(df_plot_s["bias_label"])]

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.boxplot(
        x="sentiment",
        y="bias_label",
        data=df_plot_s,
        order=present_order,
        hue="bias_label",
        palette=PALETTE,
        dodge=False,
        width=0.7,
        fliersize=2,
        ax=ax,
    )
    if ax.get_legend() is not None:
        ax.get_legend().remove()

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title(
        "Article Sentiment Score Distribution by Political Bias",
        fontsize=18,
        pad=15,
        weight="bold",
    )
    ax.set_xlabel("Article Sentiment Score (VADER)", fontsize=12)
    ax.set_ylabel("Political Bias Category", fontsize=12)

    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)

    plt.tight_layout()
    plt.savefig(plots_dir / "2_sentiment_by_bias.png", dpi=300)
    plt.close(fig)

    # -----------------------------
    # 3) Weekly news volume by bias
    # -----------------------------
    print("3. Generating Weekly News Volume by Bias...")

    df_weekly_counts = (
        df_articles.set_index("date")
        .groupby([pd.Grouper(freq="W-MON"), "bias_label"])
        .size()
        .unstack(fill_value=0)
    )

    # force consistent spectrum columns (missing => 0)
    df_weekly_counts = df_weekly_counts.reindex(columns=bias_order, fill_value=0)

    fig, ax = plt.subplots(figsize=(16, 8))
    df_weekly_counts.plot(
        kind="area",
        stacked=True,
        ax=ax,
        color=[PALETTE.get(k, FALLBACK_COLOR) for k in bias_order],
        alpha=0.8,
    )

    ax.set_title(
        "Weekly Volume of News Articles by Political Bias Category",
        fontsize=18,
        pad=15,
        weight="bold",
    )
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Number of Articles per Week", fontsize=12)

    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    ax.legend(title="Bias Category", loc="upper left")
    plt.tight_layout()
    plt.savefig(plots_dir / "3_weekly_volume_by_bias.png", dpi=300)
    plt.close(fig)

    # -----------------------------
    # 4) Feature correlation heatmap (robust)
    # -----------------------------
    print(
        "4. Generating Feature Correlation Heatmap (auto-dropping constant/empty features)..."
    )

    candidate_features = [
        "avg_sentiment",
        "avg_bias",
        "disp_bias",
        "n_articles",
        "retail_sentiment",
        "n_retail_posts",
        "rsi",
        "macd",
        "macd_signal",
        "target_up",
    ]

    available = [c for c in candidate_features if c in df_model.columns]
    corr_input = df_model[available].copy()

    dropped = []
    for c in corr_input.columns:
        # drop columns that are all NaN or constant
        if corr_input[c].isna().all() or corr_input[c].nunique(dropna=True) <= 1:
            dropped.append(c)

    corr_input = corr_input.drop(columns=dropped, errors="ignore")
    corr_df = corr_input.corr()

    title_suffix = ""
    if dropped:
        title_suffix = f"\n(removed constant/empty: {', '.join(dropped)})"

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        corr_df,
        annot=True,
        cmap="vlag",
        center=0,
        fmt=".2f",
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 11},
    )
    ax.set_title(
        "Correlation Matrix of Key Daily Features" + title_suffix,
        fontsize=18,
        pad=20,
        weight="bold",
    )

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(plots_dir / "4_feature_correlation_heatmap.png", dpi=300)
    plt.close(fig)

    # -----------------------------
    # 5) Daily bias vs sentiment (keep your file name as 6_*)
    # -----------------------------
    print("5. Generating Daily Bias vs. Sentiment Time Series (14D rolling mean)...")

    need_cols = {"avg_bias", "avg_sentiment", "date"}
    missing = need_cols - set(df_daily.columns)
    if missing:
        print(
            f"Skipping daily bias vs sentiment (missing columns in df_daily): {missing}"
        )
    else:
        df_daily_agg = (
            df_daily.groupby("date", as_index=False)[["avg_bias", "avg_sentiment"]]
            .mean()
            .sort_values("date")
            .set_index("date")
        )

        # rolling mean to reduce noise
        df_daily_roll = df_daily_agg.rolling(window=14, min_periods=7).mean()

        fig, ax1 = plt.subplots(figsize=(16, 8))
        ax1.set_title(
            "14-Day Rolling Average of News Bias and Sentiment",
            fontsize=18,
            pad=15,
            weight="bold",
        )

        ax1.plot(
            df_daily_roll.index,
            df_daily_roll["avg_bias"],
            color=PALETTE["Right"],
            label="Average Bias",
        )
        ax1.set_xlabel("Date", fontsize=12)
        ax1.set_ylabel(
            "Average Political Bias (Right > 0)", fontsize=12, color=PALETTE["Right"]
        )
        ax1.tick_params(axis="y", labelcolor=PALETTE["Right"])
        ax1.spines["top"].set_visible(False)

        ax2 = ax1.twinx()
        ax2.plot(
            df_daily_roll.index,
            df_daily_roll["avg_sentiment"],
            color=PALETTE["Left"],
            linestyle="--",
            label="Average Sentiment",
        )
        ax2.set_ylabel("Average Article Sentiment", fontsize=12, color=PALETTE["Left"])
        ax2.tick_params(axis="y", labelcolor=PALETTE["Left"])
        ax2.spines["top"].set_visible(False)

        fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
        plt.tight_layout()
        plt.savefig(plots_dir / "6_daily_bias_vs_sentiment.png", dpi=300)
        plt.close(fig)

    # -----------------------------
    # 6) Dispersion vs volume
    # -----------------------------
    print("6. Generating Bias Dispersion vs. News Volume...")

    if {"n_articles", "disp_bias"} - set(df_daily.columns):
        print(
            "Skipping dispersion vs volume (missing n_articles or disp_bias in df_daily)."
        )
    else:
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.regplot(
            x="n_articles",
            y="disp_bias",
            data=df_daily,
            ax=ax,
            scatter_kws={"alpha": 0.3},
            line_kws={"linestyle": "--"},
        )
        ax.set_title(
            "Political Bias Dispersion Increases with News Volume",
            fontsize=18,
            pad=15,
            weight="bold",
        )
        ax.set_xlabel("Number of Articles in a Day", fontsize=12)
        ax.set_ylabel("Dispersion of Political Bias (Polarization)", fontsize=12)

        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)

        plt.tight_layout()
        plt.savefig(plots_dir / "7_dispersion_vs_volume.png", dpi=300)
        plt.close(fig)

    # -----------------------------
    # 7) Model radar (baseline vs enhanced) - FIXED FOR YOUR CSV
    # -----------------------------
    print("7. Generating Definitive Model Performance Radar Chart...")

    radar_path = data_dir / "model_comparison_results.csv"
    if not radar_path.exists():
        print("Skipping radar plot: missing data/model_comparison_results.csv")
    else:
        df_radar = pd.read_csv(radar_path)

        # your file uses feature_set, but the plotting code wants variant
        if "feature_set" in df_radar.columns and "variant" not in df_radar.columns:
            df_radar = df_radar.rename(columns={"feature_set": "variant"})

        required = {"model", "variant", "accuracy", "f1", "auc"}
        missing = required - set(df_radar.columns)
        if missing:
            print(f"Skipping radar plot: missing columns {missing}")
        else:
            # keep only baseline vs enhanced for the thesis radar
            df_radar = df_radar[
                df_radar["variant"].isin(["baseline", "enhanced"])
            ].copy()

            metrics = ["accuracy", "f1", "auc"]
            palette_radar = {"baseline": "#B0B0B0", "enhanced": "#007ACC"}

            models = df_radar["model"].unique().tolist()
            angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
            angles += angles[:1]

            # common y-axis range across subplots (so comparisons are fair)
            global_min = float(df_radar[metrics].min().min())
            global_max = float(df_radar[metrics].max().max())
            pad = 0.02
            y_min = max(0.0, global_min - pad)
            y_max = min(1.0, global_max + pad)

            fig, axs = plt.subplots(
                1, len(models), subplot_kw={"polar": True}, figsize=(18, 5)
            )
            if len(models) == 1:
                axs = [axs]

            for ax, model in zip(axs, models):
                sub = df_radar[df_radar["model"] == model]

                base_row = sub[sub["variant"] == "baseline"]
                enh_row = sub[sub["variant"] == "enhanced"]

                if base_row.empty or enh_row.empty:
                    print(
                        f"Skipping model in radar (missing baseline/enhanced): {model}"
                    )
                    continue

                base = base_row[metrics].iloc[0].tolist()
                enh = enh_row[metrics].iloc[0].tolist()

                base += base[:1]
                enh += enh[:1]

                ax.plot(
                    angles,
                    base,
                    color=palette_radar["baseline"],
                    lw=2,
                    label="Baseline",
                )
                ax.fill(angles, base, color=palette_radar["baseline"], alpha=0.2)

                ax.plot(
                    angles, enh, color=palette_radar["enhanced"], lw=2, label="Enhanced"
                )
                ax.fill(angles, enh, color=palette_radar["enhanced"], alpha=0.2)

                ax.set_title(model, size=16, pad=25, weight="bold")
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels([m.upper() for m in metrics], size=12)

                ax.set_ylim(y_min, y_max)
                yticks = np.linspace(y_min, y_max, 4)
                ax.set_yticks(yticks)
                ax.set_yticklabels([f"{t:.2f}" for t in yticks], color="grey", size=10)

            axs[0].legend(
                loc="upper right", bbox_to_anchor=(1.3, 1.1), frameon=True, fontsize=12
            )

            fig.suptitle(
                "Model Performance: Baseline vs. Enhanced Features",
                fontsize=22,
                y=1.15,
                weight="bold",
            )

            plt.tight_layout(pad=3.0)
            plt.savefig(
                plots_dir / "8_final_model_performance_radar.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)

    # -----------------------------
    # 8) Feature importance (optional, from coefficients file)
    # -----------------------------
    print("8. Generating Feature Importance Plot (optional)...")

    coef_path = data_dir / "4_logreg_coefficients_enhanced.csv"
    if not coef_path.exists():
        print(f"Skipping 9_feature_importance.png (missing {coef_path.name}).")
        print("We will generate this CSV in the next modeling step.")
    else:
        coef_df = pd.read_csv(coef_path)

        # flexible column handling
        if "feature" not in coef_df.columns:
            raise ValueError("Coefficient file must contain a 'feature' column.")
        if "coefficient" not in coef_df.columns:
            # allow alternative names
            if "coef" in coef_df.columns:
                coef_df = coef_df.rename(columns={"coef": "coefficient"})
            else:
                raise ValueError(
                    "Coefficient file must contain 'coefficient' (or 'coef')."
                )

        coef_df = coef_df.dropna(subset=["feature", "coefficient"]).copy()
        coef_df["abs"] = coef_df["coefficient"].abs()
        coef_df = coef_df.sort_values("abs", ascending=True)

        fig, ax = plt.subplots(figsize=(12, 7))
        ax.barh(coef_df["feature"], coef_df["coefficient"])
        ax.axvline(0, color="black", linewidth=1)

        ax.set_title(
            "Feature Importance (Logistic Regression)",
            fontsize=18,
            pad=15,
            weight="bold",
        )
        ax.set_xlabel("Coefficient", fontsize=12)
        ax.set_ylabel("Feature", fontsize=12)

        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)

        plt.tight_layout()
        plt.savefig(plots_dir / "9_feature_importance.png", dpi=300)
        plt.close(fig)

    print("\n--- All definitive plots have been generated successfully. ---")
    print(f"--- Please check the '{plots_dir}' directory. ---")


if __name__ == "__main__":
    create_all_thesis_plots()
