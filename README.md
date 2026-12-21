# Nifty50 Sentiment-Based Prediction Engine

An automated Machine Learning pipeline that predicts the next-day movement of the **Nifty 50 (NSE)** by analyzing financial news sentiment and historical price action. 

---

## Key Features
* **NLP Engine:** Uses **FinBERT** (Financial BERT), a pre-trained language model specifically tuned for financial sentiment analysis.
* **Automated Pipeline:** Powered by **GitHub Actions** to fetch news, analyze sentiment, and predict daily at 08:00 AM IST.
* **Daily Retraining:** A 2-state Gaussian HMM is refitted on the full history at each prediction.
* **Data Fusion:** Combines news sentiment with daily price change.

---

## Tech Stack
| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.12 |
| **NLP Model** | [FinBERT](https://huggingface.co/ProsusAI/finbert) (Hugging Face) |
| **Machine Learning** | Gaussian HMM (hmmlearn) |
| **Financial Data** | Yahoo Finance API (`yfinance`) |
| **News Source** | NewsAPI.org |
| **Automation** | GitHub Actions |

---

## Project Structure
* `fetch_data.py`: Scrapes financial news and calculates sentiment scores using FinBERT.
* `model.py`: The prediction engine that handles feature engineering and the retraining logic.
* `market_data.csv`: The evolving dataset containing historical prices and sentiment scores.
* `.github/workflows/daily_prediction.yml`: The automation script for daily execution.

---

## How It Works
1. **Sentiment:** FinBERT scores up to 50 recent headlines; the score is P(positive) minus P(negative), averaged.
2. **Prices:** Completed Nifty 50 sessions come from Yahoo Finance, and missed days are backfilled.
3. **Prediction:** The HMM estimates the probability that the next session closes up.
4. **Evaluation:** `python model.py --backtest` compares walk-forward accuracy with an always-UP baseline.

Accuracy is close to chance so far. This is not financial advice.

---

## 🛠️ Setup & Installation
1.  **Clone the Repo:**
    ```bash
    git clone
