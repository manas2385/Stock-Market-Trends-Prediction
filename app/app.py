import streamlit as st
import os
import sys
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

# imports from project
from src.data_cleaning import load_and_clean
from src.feature_engineering import add_features
from src.label_creation import create_target
from src.split import time_split
from src.models import train_model
from src.models_advanced import train_random_forest
from src.evaluation import evaluate_model
from src.backtesting import backtest_strategy, sharpe_ratio, max_drawdown

# page config
st.set_page_config(page_title="Stock Trend Prediction", layout="wide")

st.title("📈 Stock Market Trend Prediction (Major Project)")

# -------------------------
# LOAD DATA FILES
# -------------------------
DATA_DIR = os.path.join(BASE_DIR, "data")
data_folder = DATA_DIR
stock_files = [f for f in os.listdir(data_folder) if f.endswith(".csv")]

selected_stock = st.selectbox("Select Stock", stock_files)

model_choice = st.selectbox(
    "Select ML Model",
    ["Logistic Regression", "Random Forest"]
)

# -------------------------
# MAIN PIPELINE
# -------------------------
if selected_stock:
    csv_path = os.path.join(data_folder, selected_stock)

    # Step 1: Load & clean
    df = load_and_clean(csv_path)

    # Step 2: Feature engineering
    df = add_features(df)

    # Step 3: Create target
    df = create_target(df)

    # Step 4: Train-test split
    X_train, X_test, y_train, y_test = time_split(df)

    # Step 5: Train selected model
    if model_choice == "Logistic Regression":
        model = train_model(X_train, y_train)
    else:
        model = train_random_forest(X_train, y_train)

    # Step 6: Evaluation
    metrics = evaluate_model(model, X_test, y_test)

    st.subheader(f"Results for {selected_stock}")
    st.write(f"📊 Accuracy: **{metrics['accuracy']:.2f}**")
    st.write(f"🎯 Precision: **{metrics['precision']:.2f}**")
    st.write(f"🔁 Recall: **{metrics['recall']:.2f}**")

    # -------------------------
    # VISUALIZATION
    # -------------------------
    st.subheader("📉 Price & Moving Averages")
    fig, ax = plt.subplots()
    ax.plot(df["Date"], df["Close"], label="Close")
    ax.plot(df["Date"], df["SMA_10"], label="SMA 10")
    ax.plot(df["Date"], df["SMA_20"], label="SMA 20")
    ax.legend()
    st.pyplot(fig)

    st.subheader("📊 RSI Indicator")
    fig2, ax2 = plt.subplots()
    ax2.plot(df["Date"], df["RSI"], label="RSI")
    ax2.axhline(70, linestyle="--")
    ax2.axhline(30, linestyle="--")
    st.pyplot(fig2)

    # -------------------------
    # BACKTESTING
    # -------------------------
    predictions = model.predict(X_test)
    test_df = df.iloc[-len(X_test):].copy()

    backtest_df = backtest_strategy(test_df, predictions)

    st.subheader("💰 Backtesting: Strategy vs Market")
    fig3, ax3 = plt.subplots()
    ax3.plot(backtest_df["Market_Return"].cumsum(), label="Market")
    ax3.plot(backtest_df["Strategy_Return"].cumsum(), label="Strategy")
    ax3.legend()
    st.pyplot(fig3)

    # -------------------------
    # RISK METRICS (MAJOR PROJECT)
    # -------------------------
    strategy_cum_returns = backtest_df["Strategy_Return"].cumsum()

    sharpe = sharpe_ratio(backtest_df["Strategy_Return"])
    drawdown = max_drawdown(strategy_cum_returns)

    st.subheader("📉 Risk Metrics")
    st.write(f"Sharpe Ratio: **{sharpe:.2f}**")
    st.write(f"Max Drawdown: **{drawdown:.2f}**")

    # -------------------------
    # DATA PREVIEW
    # -------------------------
    st.subheader("Recent Data")
    st.dataframe(df.tail())
