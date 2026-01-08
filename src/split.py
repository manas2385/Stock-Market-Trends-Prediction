def time_split(df, test_size=0.2):
    split_index = int(len(df) * (1 - test_size))

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    # Select ONLY numeric columns
    X_train = train.select_dtypes(include='number').drop('Target', axis=1)
    y_train = train['Target']

    X_test = test.select_dtypes(include='number').drop('Target', axis=1)
    y_test = test['Target']

    return X_train, X_test, y_train, y_test
