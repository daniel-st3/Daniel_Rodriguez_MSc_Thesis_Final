# Thesis Project: Political Bias & Retail Sentiment in Short-Term Stock Forecasts

## Setup
- `conda env create -f environment.yml`
- `conda activate thesis_env`

## Folder Structure
- `data/` – raw & processed datasets  
- `notebooks/` – EDA notebooks  
- `src/` – Python scripts for ingestion, feature engineering, modeling  
- `reports/` – figures and exported results  

## Usage
- Tweak the tickers and paths in `config.yaml`.
- Run the numbered scripts in `scripts/` (1 → 5) to rebuild the datasets.
- Use `python scripts/4_run_final_model_comparison.py` for the final metrics and `scripts/plot_feature_importance.py` for the chart.

## Release Checklist
- Ensure required inputs exist under `data/` (`data/news_raw/*.json`, `data/daily_prices.csv`, `data/raw_reddit_data.csv`, `data/publisher_biases_complete.csv`). To rebuild from scratch, run `scripts/fetch_and_format_prices.py`, `scripts/fetch_reddit_data_official.py`, and `scripts/fetch_mbfc_biases.py` (API credentials required) and then `scripts/merge_unmatched_publishers.py` or `scripts/fill_missing_mbfc.py` as needed.
- Run the core pipeline in order:
```
python scripts/1_build_master_articles.py
python scripts/2_engineer_daily_features.py
python scripts/2a_enrich_reddit_with_sentiment.pY
python scripts/2b_build_reddit_daily_features.py
python scripts/3_create_final_modeling_dataset.py
python scripts/4_run_final_model_comparison.py
python scripts/6_run_naive_baselines.py
python scripts/7_significance_tests.py
python scripts/8_build_results_artifacts.py
python scripts/9_bias_retail_linkage.py
python scripts/10_interaction_effect_prediction.py
python scripts/13_bias_group_accuracy_test.py
python scripts/final_eda.py
python scripts/00_make_manifest.py
```
- Optional: run `python scripts/plot_feature_importance.py` to regenerate the feature-importance plot.
