import yaml
import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta


def fetch_and_format_prices():
    # Download daily prices per ticker and write a tidy CSV.
    try:
        with open("config.yaml", "r") as file:
            config = yaml.safe_load(file)
        tickers = config["tickers"]
        start_date = config["start_date"]
        # Use today as the default end date.
        end_date = datetime.now().strftime("%Y-%m-%d")
        output_path = config["paths"]["daily_prices"]

        print(f"Configuration loaded. Tickers: {tickers}")
        print(f"Fetching data from {start_date} to {end_date}")

    except FileNotFoundError:
        print("Error: config.yaml not found. Double-check the repo root.")
        return
    except KeyError as e:
        print(f"Error: Missing key in config.yaml: {e}")
        return

    # Ensure output directory exists.
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    # Fetch via yfinance and reshape to long format.
    try:
        # bulk download
        prices_df = yf.download(tickers, start=start_date, end=end_date)

        if prices_df.empty:
            print("No data downloaded. Please check tickers and date range.")
            return

        # only keep adjusted close
        adj_close_df = prices_df["Adj Close"]

        # convert wide to long so each row is ticker+date
        long_format_df = adj_close_df.stack().reset_index()

        # friendlier headings
        long_format_df.rename(
            columns={"level_0": "date", "level_1": "ticker", 0: "adj_close"},
            inplace=True,
        )

        # last cleanup
        long_format_df["date"] = pd.to_datetime(long_format_df["date"]).dt.strftime(
            "%Y-%m-%d"
        )

        # stash results
        long_format_df.to_csv(output_path, index=False)

        print(f"\nSuccessfully fetched and formatted price data.")
        print(f"Data saved to: {output_path}")
        print(f"Total rows created: {len(long_format_df)}")
        print("\nPreview of the first 5 rows:")
        print(long_format_df.head())

    except Exception as e:
        print(f"\nAn error occurred during the process: {e}")


if __name__ == "__main__":
    fetch_and_format_prices()
