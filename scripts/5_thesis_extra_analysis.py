import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


def load_data():
    # Fallback paths for the modeling dataset.
    paths = [
        "thesis_project_dsrs/data/3_final_modeling_dataset.csv",
        "data/3_final_modeling_dataset.csv",
    ]
    df = None
    for p in paths:
        if os.path.exists(p):
            print(f"Loading modeling data from {p}...")
            df = pd.read_csv(p, parse_dates=["date"])
            break

    if df is None:
        raise FileNotFoundError("Could not find 3_final_modeling_dataset.csv")

    df = df.sort_values("date").dropna()
    return df


def load_headlines():
    # Resolve news path based on working directory.
    paths = [
        "thesis_project_dsrs/data/1_articles_filtered_and_enriched.csv",
        "data/1_articles_filtered_and_enriched.csv",
    ]
    df_news = None
    for p in paths:
        if os.path.exists(p):
            print(f"Loading articles from {p}...")
            df_news = pd.read_csv(p, parse_dates=["published_date"])
            # normalize the timestamp down to daily level
            df_news["date"] = df_news["published_date"].dt.normalize()
            break
    return df_news


def analyze_interaction_feature(df):
    print("\n--- Part 1: Interaction Feature Analysis (Bias * Sentiment) ---")

    # Interaction term for bias and sentiment alignment.
    df["interaction_term"] = df["avg_bias"] * df["avg_sentiment"]

    features = [
        "rsi",
        "macd",
        "macd_signal",
        "retail_sentiment",
        "avg_sentiment",
        "avg_bias",
        "disp_bias",
        "interaction_term",
    ]
    X = df[features]
    y = df["target_up"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    model.fit(X_scaled, y)

    coef_df = pd.DataFrame({"Feature": features, "Coefficient": model.coef_[0]})
    coef_df = coef_df.sort_values(by="Coefficient", key=abs, ascending=False)

    print("Coefficients with Interaction Term:")
    print(coef_df)

    # Save for reference
    out_path = "thesis_project_dsrs/data/interaction_coefficients.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    coef_df.to_csv(out_path, index=False)
    print(f"Saved coefficients to {out_path}")


def find_qualitative_case_study(df, df_news):
    print("\n--- Part 2: Finding a Qualitative Case Study ---")

    # Define Feature Sets
    baseline_feats = ["rsi", "macd", "macd_signal", "avg_sentiment"]
    enhanced_feats = [
        "rsi",
        "macd",
        "macd_signal",
        "avg_sentiment",
        "avg_bias",
        "disp_bias",
    ]

    # Exploratory fit on full data for case-study selection (not for performance).
    scaler_base = StandardScaler()
    scaler_enh = StandardScaler()

    X_base = scaler_base.fit_transform(df[baseline_feats])
    X_enh = scaler_enh.fit_transform(df[enhanced_feats])
    y = df["target_up"]

    model_base = LogisticRegression(random_state=42, class_weight="balanced").fit(
        X_base, y
    )
    model_enh = LogisticRegression(random_state=42, class_weight="balanced").fit(
        X_enh, y
    )

    # Get Probabilities
    probs_base = model_base.predict_proba(X_base)[:, 1]
    probs_enh = model_enh.predict_proba(X_enh)[:, 1]

    # Identify cases where enhanced model corrects baseline errors.
    mask = (y == 1) & (probs_base < 0.45) & (probs_enh > 0.55)
    candidates = df[mask].copy()
    candidates["prob_baseline"] = probs_base[mask]
    candidates["prob_enhanced"] = probs_enh[mask]
    candidates["confidence_gain"] = (
        candidates["prob_enhanced"] - candidates["prob_baseline"]
    )

    if candidates.empty:
        print("No perfect divergent case found with strict thresholds. Relaxing...")
        mask = (y == 1) & (probs_base < 0.5) & (probs_enh > 0.5)
        candidates = df[mask].copy()
        candidates["prob_baseline"] = probs_base[mask]
        candidates["prob_enhanced"] = probs_enh[mask]
        candidates["confidence_gain"] = (
            candidates["prob_enhanced"] - candidates["prob_baseline"]
        )

    # Sort by how much the Enhanced model "Added"
    top_candidates = candidates.sort_values("confidence_gain", ascending=False).head(3)

    print(
        f"\nFound {len(candidates)} candidate days where Bias Model correctly predicted UP while Baseline missed it."
    )

    for idx, row in top_candidates.iterrows():
        date_str = row["date"].strftime("%Y-%m-%d")
        ticker = row["ticker"] if "ticker" in df.columns else "Unknown"

        print(f"\n>>> CASE STUDY CANDIDATE: {date_str} (Ticker: {ticker})")
        print(
            f"    Actual: UP | Baseline Prob: {row['prob_baseline']:.2f} | Enhanced Prob: {row['prob_enhanced']:.2f}"
        )
        print(
            f"    Metrics: RSI={row['rsi']:.1f}, Avg Bias={row['avg_bias']:.3f} (Right>0), Disp Bias={row['disp_bias']:.3f}"
        )

        # Fetch Headlines
        if df_news is not None:
            # Filter news for that day and ticker (if possible)
            day_news = df_news[df_news["date"] == row["date"]]
            if ticker != "Unknown":
                # specific ticker filter if 'ticker' column exists in news
                if "related_tickers" in day_news.columns:
                    day_news = day_news[
                        day_news["related_tickers"]
                        .astype(str)
                        .str.contains(ticker, na=False)
                    ]
                elif "ticker" in day_news.columns:
                    day_news = day_news[day_news["ticker"] == ticker]

            if not day_news.empty:
                print("    --- TOP HEADLINES THAT DAY ---")
                # Show top 3 headlines, preferably with high bias if possible
                for i, article in day_news.head(3).iterrows():
                    title = article.get("title", "No Title")
                    bias = article.get("bias_label", "N/A")
                    print(f"    * [{bias}] {title}")
            else:
                print(
                    "    (No specific headlines found in database for this ticker/day)"
                )


if __name__ == "__main__":
    df = load_data()
    df_news = load_headlines()

    analyze_interaction_feature(df)
    find_qualitative_case_study(df, df_news)
