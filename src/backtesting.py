import pandas as pd
import numpy as np

def backtest_strategy(df, predictions):
    df = df.copy()

    # convert predictions to pandas Series
    predictions = pd.Series(predictions, index=df.index)

    # daily market returns
    df["Market_Return"] = df["Close"].pct_change()

    # strategy returns (use previous day's prediction)
    df["Strategy_Return"] = predictions.shift(1) * df["Market_Return"]

    df = df.dropna()

    return df


def sharpe_ratio(returns):
    # avoid division by zero
    if returns.std() == 0:
        return 0
    return np.mean(returns) / np.std(returns)


def max_drawdown(cumulative_returns):
    running_max = cumulative_returns.cummax()
    drawdown = cumulative_returns - running_max
    return drawdown.min()
