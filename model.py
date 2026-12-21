import sys

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm

DATA_PATH = "market_data.csv"
LOG_PATH = "predictions_log.txt"
FEATURES = ["Price_Change", "Sentiment_Score"]
MIN_ROWS = 60


def prob_up(df, seeds=5):
    """P(next session's return > 0), using only the rows in df."""
    X = df[FEATURES].to_numpy(dtype=float)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1
    Z = (X - mean) / std  # otherwise sentiment's larger scale dominates

    # EM can get stuck in a poor local optimum: take the best of several starts.
    models = [GaussianHMM(n_components=2, covariance_type="diag", n_iter=200,
                          random_state=seed).fit(Z) for seed in range(seeds)]
    model = max(models, key=lambda m: m.score(Z))

    # State probabilities given the whole history, moved one step ahead.
    next_state = model.predict_proba(Z)[-1] @ model.transmat_
    mu = model.means_[:, 0] * std[0] + mean[0]
    sigma = np.sqrt(model.covars_[:, 0, 0]) * std[0]
    return float(next_state @ norm.cdf(mu / sigma))


def load_data():
    return pd.read_csv(DATA_PATH).dropna().sort_values("Date").reset_index(drop=True)


def backtest(df):
    """Walk forward: predict each day from earlier data only."""
    # Targets come from the full price series, so gaps in sentiment don't skew them.
    prices = pd.read_csv(DATA_PATH).sort_values("Date")
    following = dict(zip(prices["Date"], prices["Price_Change"].shift(-1)))
    hits, ups = [], []
    for end in range(MIN_ROWS, len(df) + 1):
        actual = following[df["Date"].iloc[end - 1]]
        if pd.isna(actual):
            continue
        hits.append((prob_up(df.iloc[:end]) > 0.5) == (actual > 0))
        ups.append(actual > 0)
    if not hits:
        print("Not enough data to backtest.")
        return
    print(f"Days: {len(hits)} | Model accuracy: {np.mean(hits):.3f} | "
          f"Always-UP baseline: {np.mean(ups):.3f}")


def main():
    df = load_data()
    if "--backtest" in sys.argv:
        backtest(df)
        return
    if len(df) < MIN_ROWS:
        print("Waiting for more data history...")
        return

    date = df["Date"].iloc[-1]
    try:
        with open(LOG_PATH) as f:
            logged = f.read()
    except FileNotFoundError:
        logged = ""
    if f"Date: {date} |" in logged:
        print(f"Already predicted from {date}.")
        return

    p = prob_up(df)
    line = (f"Date: {date} | Prediction: {'UP' if p > 0.5 else 'DOWN'} | "
            f"Confidence: {max(p, 1 - p):.2f}\n")
    with open(LOG_PATH, "a") as f:
        f.write(line)
    print(line, end="")


if __name__ == "__main__":
    main()
