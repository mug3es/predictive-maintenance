import pandas as pd
from sklearn.preprocessing import LabelEncoder

def clean_data(X, y):
    """Cleans dataset: fills missing values and label-encodes target."""
    X = X.fillna(method='ffill')
    if y.dtype == 'object':
        le = LabelEncoder()
        y = le.fit_transform(y)
    return X, y