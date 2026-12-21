"""Metrics and the linear autoregressive baseline."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MAPE": float(np.mean(np.abs((actual - predicted) / actual)) * 100),
        "R2": float(r2_score(actual, predicted)),
    }


def ridge_residual(train_set, X_test):
    """Linear model on the same residual windows: is a neural net needed?"""
    X, y = train_set
    return Ridge(alpha=1.0).fit(X[..., 0], y.ravel()).predict(X_test[..., 0])
