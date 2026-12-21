"""Every figure used in the README."""
import matplotlib.pyplot as plt
import numpy as np

from .config import FIG_DIR, TARGET

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def data_figures(d, out_dir):
    hourly, daily = d["hourly"], d["daily"]
    cols = list(hourly.columns)

    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 18), sharex=True)
    for ax, col in zip(axes, cols):
        ax.plot(hourly.index, hourly[col], lw=0.5)
        ax.set_ylabel(col, fontsize=8)
    axes[0].set_title("All 13 variables, hourly (gaps are missing readings)")
    _save(fig, out_dir, "01_all_variables")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    (hourly.isna().mean() * 100).sort_values().plot.barh(ax=ax, color="#c0504d")
    ax.set(title="Missing readings per variable", xlabel="% of hours missing")
    _save(fig, out_dir, "02_missing_values")

    fig, axes = plt.subplots(3, 5, figsize=(15, 8))
    for ax, col in zip(axes.flat, cols):
        ax.hist(hourly[col].dropna(), bins=40)
        ax.set_title(col, fontsize=9)
    for ax in axes.flat[len(cols):]:
        ax.axis("off")
    _save(fig, out_dir, "03_distributions")

    corr = hourly.corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.grid(False)
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90)
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iat[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image)
    ax.set_title("Correlation between variables")
    _save(fig, out_dir, "04_correlation")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    hourly[TARGET].groupby(hourly.index.hour).mean().plot(ax=a, marker="o")
    a.set(title="Average NO2 by hour of day", xlabel="Hour", ylabel="µg/m³")
    week = hourly[TARGET].groupby(hourly.index.dayofweek).mean()
    b.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], week)
    b.set(title="Average NO2 by day of week")
    _save(fig, out_dir, "05_daily_weekly_pattern")

    t, v = d["train_end"], d["val_end"]
    fig, ax = plt.subplots(figsize=(12, 4))
    for label, part in [("Train", daily.iloc[:t]), ("Validation", daily.iloc[t:v]),
                        ("Test", daily.iloc[v:])]:
        ax.plot(part.index, part["y"], label=label)
    gaps = daily[~daily["observed"]]
    ax.scatter(gaps.index, gaps["y"], s=12, c="black", label="Filled day", zorder=3)
    ax.set(title="Daily NO2 and the chronological 70/15/15 split", ylabel="µg/m³")
    ax.legend()
    _save(fig, out_dir, "06_split")


def result_figures(results, out_dir):
    d = results["data"]
    fig = d["prophet"].plot_components(d["forecast"])
    _save(fig, out_dir, "07_prophet_components")

    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(d["daily"].index, d["resid"], color="darkorange", lw=0.9)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(d["daily"].index[d["train_end"]], color="gray", ls="--")
    ax.set(title="Residual the LSTM learns (actual minus Prophet); dashed line = end of training")
    _save(fig, out_dir, "08_residuals")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (name, h) in zip(axes, results["histories"].items()):
        ax.plot(h["train"], label="Train")
        ax.plot(h["val"], label="Validation")
        ax.set(title=f"Training curve: {name}", xlabel="Epoch", ylabel="MSE")
        ax.legend()
    _save(fig, out_dir, "09_training_curves")

    p = results["predictions"]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(p.index, p["actual"], label="Actual", color="black", lw=1.8)
    for col in ["Prophet only", "Prophet + LSTM", "Prophet + Attention-LSTM"]:
        ax.plot(p.index, p[col], label=col, lw=1.2)
    ax.set(title="Test-set forecasts, 1 day ahead", ylabel="NO2 (µg/m³)")
    ax.legend()
    _save(fig, out_dir, "10_test_forecast")

    m = results["metrics"].sort_values("RMSE", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.barh(m["model"], m["RMSE"])
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(title="Test RMSE (lower is better)")
    ax.set_xlim(0, m["RMSE"].max() * 1.12)
    _save(fig, out_dir, "11_model_comparison")

    h = results["horizons"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for col, label in [("hybrid_RMSE", "Hybrid"), ("prophet_RMSE", "Prophet only"),
                       ("naive_RMSE", "Naive")]:
        ax.plot(h["horizon"], h[col], marker="o", label=label)
    ax.set(title="Error by forecast horizon", xlabel="Days ahead", ylabel="RMSE",
           xticks=h["horizon"])
    ax.legend()
    _save(fig, out_dir, "12_horizons")

    model, X = results["models"]["attention"]
    import torch
    with torch.no_grad():
        model(torch.from_numpy(X).to(next(model.parameters()).device))
    weights = model.last_weights[:, -1, :].mean(0).cpu().numpy()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(np.arange(len(weights), 0, -1), weights)
    ax.invert_xaxis()
    ax.set(title="Attention from the final step, averaged over test days",
           xlabel="Days before the forecast date", ylabel="Weight")
    _save(fig, out_dir, "13_attention")


def make_all(results, out_dir=FIG_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    data_figures(results["data"], out_dir)
    result_figures(results, out_dir)
