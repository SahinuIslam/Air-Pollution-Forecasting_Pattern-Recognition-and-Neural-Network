import numpy as np

from src.data import load_hourly, make_windows, split_points, to_daily


def test_raw_data_shape():
    hourly = load_hourly()
    assert hourly.shape == (9357, 13)
    assert hourly["NO2(GT)"].isna().sum() == 1642


def test_daily_series_complete():
    daily = to_daily(load_hourly())
    assert len(daily) == 391
    assert daily["y"].notna().all()


def test_windows_never_see_the_future():
    values = np.arange(100.0)
    for horizon in (1, 3, 14):
        X, y = make_windows(values, 14, horizon, 70, 85)
        assert len(y) == 15
        assert np.all(y[:, 0] - X[:, -1, 0] == horizon)


def test_split_is_chronological():
    assert split_points(391) == (273, 332)
