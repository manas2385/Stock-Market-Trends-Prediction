def create_target(df):
    df = df.copy()

    # 1 = price goes up next day, 0 otherwise
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

    # remove last row (no future data)
    df = df.dropna()

    return df
