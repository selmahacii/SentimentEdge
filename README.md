# SentimentEdge

Does the talk of today move the price three days later? A study with code.

<img src=".github/assets/poster.svg" width="100%" alt="SentimentEdge. Does the talk of today move the price three days later? A study with code. It collects Reddit posts, Google Trends and prices. It measures the tone of the posts with FinBERT and VADER. A model tries to say if the price will be higher three days later.">

## How it works

1. It collects Reddit posts, Google Trends and prices.
2. It measures the tone of the posts with FinBERT and VADER.
3. A model tries to say if the price will be higher three days later.

## What is inside

- Tone from one to three days before is given to the model
- Tests that never let the model see the future
- Backtest and Streamlit dashboard

## Good to know

A study, not investment advice.

## Run it

```bash
cd market_sentiment
pip install -r requirements.txt
python main.py --tickers AAPL TSLA NVDA --days 90
```

These commands come from the project files. They have not been tested again for this page.

## Built with

Python, XGBoost, FinBERT, VADER, pandas, Streamlit.

---

Made by [Selma Haci](https://github.com/selmahacii).
