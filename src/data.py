"""Loading, cleaning, splitting and windowing."""
import numpy as np
import pandas as pd

from .config import DATA_PATH, MIN_HOURS_OBSERVED, TARGET, TRAIN_FRAC, VAL_FRAC


def load_hourly(path=DATA_PATH):
    """Read the raw UCI file (';' separated, ',' decimals, -200 = missing)."""
    df = pd.read_csv(path, sep=";", decimal=",")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    stamp = df["Date"] + " " + df["Time"]
    df.index = pd.DatetimeIndex(pd.to_datetime(stamp, format="%d/%m/%Y %H.%M.%S"), name="datetime")
    return df.drop(columns=["Date", "Time"]).sort_index().replace(-200, np.nan)


def to_daily(hourly, target=TARGET):
    """Fill hourly gaps, average per day, and flag days with enough real readings."""
    filled = hourly[target].interpolate(method="time").ffill().bfill()
    daily = filled.resample("D").mean().interpolate()
    observed = hourly[target].resample("D").count() >= MIN_HOURS_OBSERVED
    return pd.DataFrame({"y": daily, "observed": observed})


def split_points(n):
    """Return (train_end, val_end) positions of the chronological split."""
    return int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))


def make_windows(values, lookback, horizon, start, end):
    """Windows whose TARGET position lies in [start, end).

    The window for target t is values[t-horizon-lookback+1 : t-horizon+1],
    so nothing newer than `horizon` days before the target is ever used.
    """
    X, y = [], []
    for t in range(max(start, lookback + horizon - 1), end):
        stop = t - horizon + 1
        X.append(values[stop - lookback:stop])
        y.append(values[t])
    X = np.asarray(X, dtype=np.float32)[..., None]
    return X, np.asarray(y, dtype=np.float32)[:, None]
