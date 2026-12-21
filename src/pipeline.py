"""End-to-end experiment: search on validation, report on test."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import load_hourly, make_windows, split_points, to_daily
from .evaluate import metrics, ridge_residual
from .models import fit_prophet
from .train import predict, set_seed, train_model

LABELS = {"plain": "Prophet + LSTM", "attention": "Prophet + Attention-LSTM"}


def prepare(path=C.DATA_PATH):
    set_seed(0)
    hourly = load_hourly(path)
    daily = to_daily(hourly)
    train_end, val_end = split_points(len(daily))
    prophet, forecast = fit_prophet(daily, train_end)
    base = forecast["yhat"].to_numpy()
    resid = daily["y"].to_numpy() - base
    scaler = StandardScaler().fit(resid[:train_end, None])
    return {
        "hourly": hourly, "daily": daily, "train_end": train_end, "val_end": val_end,
        "prophet": prophet, "forecast": forecast, "base": base, "resid": resid,
        "scaler": scaler, "scaled": scaler.transform(resid[:, None]).ravel(),
    }


def windows(d, lookback, horizon=1):
    """(train, val, test) window sets."""
    edges = [0, d["train_end"], d["val_end"], len(d["daily"])]
    return [make_windows(d["scaled"], lookback, horizon, a, b) for a, b in zip(edges, edges[1:])]


def hybrid(d, scaled_pred):
    """Prophet forecast + un-scaled residual forecast for the test days."""
    resid = d["scaler"].inverse_transform(np.asarray(scaled_pred)[:, None]).ravel()
    return d["base"][d["val_end"]:] + resid


def search(d, lookbacks, hiddens, seeds, max_epochs, log=print):
    """Grid search scored by validation MSE only. The test set is never read."""
    rows = []
    for name in C.MODEL_NAMES:
        for lookback in lookbacks:
            train, val, _ = windows(d, lookback)
            for hidden in hiddens:
                scores = [train_model(train, val, hidden, name == "attention", s, max_epochs)[2]
                          for s in seeds]
                rows.append({"model": name, "lookback": lookback, "hidden": hidden,
                             "val_mse": np.mean(scores), "val_mse_std": np.std(scores)})
                log(f"search {name:9s} lookback={lookback:2d} hidden={hidden:3d} "
                    f"val_mse={rows[-1]['val_mse']:.4f}")
    return pd.DataFrame(rows)


def run(path=C.DATA_PATH, quick=False, log=print):
    """Run everything and return a dict of results."""
    lookbacks = [14] if quick else C.LOOKBACKS
    hiddens = [32] if quick else C.HIDDEN_SIZES
    search_seeds = [0] if quick else C.SEARCH_SEEDS
    seeds = [0] if quick else C.FINAL_SEEDS
    horizons = [1, 3] if quick else C.HORIZONS
    epochs = 3 if quick else C.MAX_EPOCHS

    d = prepare(path)
    grid = search(d, lookbacks, hiddens, search_seeds, epochs, log)
    best = {n: g.loc[g["val_mse"].idxmin()] for n, g in grid.groupby("model")}

    v = d["val_end"]
    y = d["daily"]["y"].to_numpy()
    actual, seen = y[v:], d["daily"]["observed"].to_numpy()[v:]
    preds = {"Naive (yesterday)": y[v - 1:-1], "Seasonal naive (last week)": y[v - 7:-7],
             "Prophet only": d["base"][v:]}

    per_seed, histories, models = [], {}, {}
    lookback = int(best["plain"]["lookback"])
    train, _, test = windows(d, lookback)
    preds["Prophet + Ridge AR"] = hybrid(d, ridge_residual(train, test[0]))

    for name in C.MODEL_NAMES:
        lookback, hidden = int(best[name]["lookback"]), int(best[name]["hidden"])
        train, val, test = windows(d, lookback)
        runs = []
        for seed in seeds:
            model, history, _ = train_model(train, val, hidden, name == "attention", seed, epochs)
            runs.append(hybrid(d, predict(model, test[0])))
            per_seed.append({"model": LABELS[name], "seed": seed, **metrics(actual, runs[-1])})
            if seed == seeds[0]:
                histories[name], models[name] = history, (model, test[0])
        preds[LABELS[name]] = np.mean(runs, axis=0)
        log(f"final {LABELS[name]}: done")

    per_seed = pd.DataFrame(per_seed)
    table = pd.DataFrame([{"model": k, **metrics(actual, p)} for k, p in preds.items()])
    observed = pd.DataFrame([{"model": k, **metrics(actual[seen], p[seen])}
                             for k, p in preds.items()])

    # The configuration to deploy is chosen on validation, not on test.
    chosen = grid.loc[grid["val_mse"].idxmin()]
    name, lookback, hidden = chosen["model"], int(chosen["lookback"]), int(chosen["hidden"])
    rows = []
    for h in horizons:
        train, val, test = windows(d, lookback, h)
        runs = [hybrid(d, predict(train_model(train, val, hidden, name == "attention", s, epochs)[0],
                                  test[0])) for s in seeds]
        rows.append({
            "horizon": h,
            "hybrid_RMSE": metrics(actual, np.mean(runs, axis=0))["RMSE"],
            "prophet_RMSE": metrics(actual, d["base"][v:])["RMSE"],
            "naive_RMSE": metrics(actual, y[v - h:-h])["RMSE"],
        })
        log(f"horizon {h}: done")

    predictions = pd.DataFrame({"actual": actual, "observed": seen, **preds},
                               index=d["daily"].index[v:])
    return {
        "data": d, "grid": grid, "best": best, "chosen": name, "metrics": table,
        "metrics_observed": observed, "per_seed": per_seed,
        "horizons": pd.DataFrame(rows), "predictions": predictions,
        "histories": histories, "models": models,
    }


def save_metrics(results, out_dir=C.METRIC_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, file in [("grid", "validation_search"), ("metrics", "test_metrics"),
                      ("metrics_observed", "test_metrics_observed_days"),
                      ("per_seed", "test_metrics_per_seed"), ("horizons", "horizon_metrics")]:
        results[key].round(4).to_csv(out_dir / f"{file}.csv", index=False)
    results["predictions"].round(3).to_csv(out_dir / "test_predictions.csv")
