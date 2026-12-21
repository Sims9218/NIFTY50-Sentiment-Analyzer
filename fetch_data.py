import os
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

SYMBOL = "^NSEI"
DATA_PATH = "market_data.csv"
IST = ZoneInfo("Asia/Kolkata")
QUERY = '"Nifty" OR "Nifty 50" OR "Sensex"'
COLUMNS = ["Date", "Close", "Sentiment_Score", "Price_Change"]


def fetch_prices(start, now):
    """Completed daily sessions only, indexed by YYYY-MM-DD."""
    hist = yf.Ticker(SYMBOL).history(start=start)
    if hist.empty:
        raise RuntimeError("Yahoo Finance returned no data")
    close = hist["Close"].dropna()
    close.index = close.index.strftime("%Y-%m-%d")
    # Today's bar is still changing until shortly after the 15:30 close.
    if now.time() < time(15, 45):
        close = close[close.index != now.strftime("%Y-%m-%d")]
    return pd.DataFrame({"Close": close, "Price_Change": close.pct_change()})


def merge_prices(old, prices):
    """Refresh stored prices and backfill missed days, keeping stored sentiment."""
    old = old.set_index("Date")
    merged = prices.combine_first(old[["Close", "Price_Change"]])
    merged["Sentiment_Score"] = old["Sentiment_Score"]
    merged.index.name = "Date"
    return merged.sort_index().reset_index()[COLUMNS]


def news_window(session_date, now):
    """News up to the next weekday's open, so later news can't leak backwards."""
    day = datetime.strptime(session_date, "%Y-%m-%d").date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    end = min(now, datetime.combine(day, time(9, 15), IST))
    return end - timedelta(days=3), end


def fetch_headlines(start, end):
    fmt = "%Y-%m-%dT%H:%M:%S"
    response = requests.get(
        "https://newsapi.org/v2/everything",
        params={
            "q": QUERY,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 100,
            "from": start.astimezone(timezone.utc).strftime(fmt),
            "to": end.astimezone(timezone.utc).strftime(fmt),
        },
        headers={"X-Api-Key": os.environ["NEWS_API_KEY"]},
        timeout=30,
    )
    response.raise_for_status()
    titles = (a.get("title") for a in response.json().get("articles", []))
    # Remove duplicates (syndicated stories), keep newest first.
    unique = dict.fromkeys(t.strip() for t in titles if t and t != "[Removed]")
    return list(unique)[:50]


def get_sentiment(headlines):
    """Mean of P(positive) - P(negative) across headlines."""
    # Imported here so runs with nothing to score skip loading torch.
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    model.eval()
    inputs = tokenizer(headlines, padding=True, truncation=True, max_length=128,
                       return_tensors="pt")
    with torch.inference_mode():
        probs = model(**inputs).logits.softmax(dim=-1).mean(dim=0)
    labels = {name.lower(): i for i, name in model.config.id2label.items()}
    return (probs[labels["positive"]] - probs[labels["negative"]]).item()


def main():
    now = datetime.now(IST)
    if os.path.exists(DATA_PATH):
        old = pd.read_csv(DATA_PATH)
    else:
        old = pd.DataFrame(columns=COLUMNS)
    start = old["Date"].min() if len(old) else (now - timedelta(days=365)).strftime("%Y-%m-%d")
    prices = fetch_prices(start, now)
    df = merge_prices(old, prices)

    latest = prices.index[-1]
    row = df["Date"] == latest
    if df.loc[row, "Sentiment_Score"].isna().all():
        try:
            headlines = fetch_headlines(*news_window(latest, now))
            if not headlines:
                raise RuntimeError("no headlines returned")
            df.loc[row, "Sentiment_Score"] = get_sentiment(headlines)
        except (KeyError, requests.RequestException, RuntimeError) as error:
            # Leave it empty: a fake 0.0 would pollute the training data.
            print(f"::warning::No sentiment for {latest}: {error!r}")

    df.to_csv(DATA_PATH, index=False)


if __name__ == "__main__":
    main()
