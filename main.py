"""Reproduce every number and figure.

    python main.py          # full experiment
    python main.py --quick  # 1-minute smoke run, written to results/quick/
"""
import argparse

from src import config, pipeline, plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=config.DATA_PATH, help="path to AirQualityUCI.csv")
    parser.add_argument("--quick", action="store_true", help="fast smoke run")
    args = parser.parse_args()

    out = config.RESULTS_DIR / "quick" if args.quick else config.RESULTS_DIR
    results = pipeline.run(args.data, quick=args.quick)
    pipeline.save_metrics(results, out / "metrics")
    plots.make_all(results, out / "figures")
    print("\nTest set, 1 day ahead")
    print(results["metrics"].round(3).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
