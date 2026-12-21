import os

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Nifty50 HMM Dashboard", layout="wide")


@st.cache_data(ttl=3600)
def load_data():
    return pd.read_csv("market_data.csv", parse_dates=["Date"])


def get_latest():
    if os.path.exists("predictions_log.txt"):
        with open("predictions_log.txt") as f:
            lines = [line.strip() for line in f if line.strip()]
        if lines:
            return lines[-1]
    return None


st.title("📈 Nifty 50 Prediction (HMM Edition)")

latest = get_latest()
if latest is None:
    st.info("Initializing model...")
elif "Prediction: UP" in latest:
    st.success(f"### {latest}")
else:
    st.error(f"### {latest}")
st.caption("Experimental model, close to chance accuracy. Not financial advice.")

if os.path.exists("market_data.csv"):
    df = load_data()
    st.plotly_chart(px.line(df, x="Date", y="Close", title="Nifty 50 Price History"))
    st.plotly_chart(px.bar(df, x="Date", y="Sentiment_Score", title="FinBERT Sentiment Scores"))
else:
    st.info("Waiting for first automated run to generate charts.")
