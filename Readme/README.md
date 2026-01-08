📈 Stock Market Trend Prediction using Machine Learning
🔍 Overview

This project implements a machine learning pipeline to predict stock price direction (up/down) using historical market data and technical indicators.
The focus is on realistic evaluation, feature engineering, and backtesting rather than unrealistic price prediction.

🧠 Key Features

Time-series safe ML pipeline

Technical indicators (SMA, RSI, Volatility)

Logistic Regression for trend prediction

Interactive Streamlit dashboard

Backtesting: Strategy vs Market comparison

🛠 Tech Stack

Python

Pandas, NumPy

Scikit-learn

Matplotlib

Streamlit

⚙️ Workflow

Load and clean historical stock data

Generate technical indicators

Create directional target variable

Time-based train-test split

Train ML model

Evaluate performance

Backtest strategy

Visualize results

📊 Results

Displays stock price trends and indicators

Compares ML-based strategy returns with market returns

Demonstrates realistic ML performance in financial time series

🚀 How to Run
pip install -r requirements.txt
streamlit run app/app.py

📌 Future Improvements

Add more advanced models (Random Forest, XGBoost)

Include transaction costs in backtesting

Add more technical indicators

