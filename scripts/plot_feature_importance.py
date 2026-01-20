import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import os


def plot_feature_importance():
    path = "thesis_project_dsrs/data/3_final_modeling_dataset.csv"
    if not os.path.exists(path):
        path = "data/3_final_modeling_dataset.csv"

    df = pd.read_csv(path, index_col="date", parse_dates=True).dropna()
    features = [
        "rsi",
        "macd",
        "macd_signal",
        "retail_sentiment",
        "avg_sentiment",
        "avg_bias",
        "disp_bias",
    ]
    X = df[features]
    y = df["target_up"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    model.fit(X_scaled, y)

    coef_df = pd.DataFrame({"Feature": features, "Coefficient": model.coef_[0]})
    coef_df = coef_df.sort_values(by="Coefficient", key=abs, ascending=False)

    save_path = "thesis_project_dsrs/plots/final_thesis_plots/9_feature_importance.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=coef_df, x="Coefficient", y="Feature", palette="vlag")
    plt.title("Feature Importance (Logistic Regression)")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Plot saved to {save_path}")
    print(coef_df)
    coef_df.to_csv(
        "thesis_project_dsrs/data/feature_importance_coefficients.csv", index=False
    )


if __name__ == "__main__":
    plot_feature_importance()
