"""Extract hourly appliance consumption from the original UCI 374 CSV."""

import argparse
from pathlib import Path
import pandas as pd


def aggregate(source):
    raw = pd.read_csv(source, usecols=["date", "Appliances"], parse_dates=["date"])
    energy = raw.set_index("date")["Appliances"].astype(float)
    if energy.isna().any() or (energy < 0).any():
        raise ValueError("Expected valid, non-negative meter readings")
    if not energy.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=10)).all():
        raise ValueError("Missing, duplicate or out-of-order samples")
    periods = energy.resample("h")
    return periods.sum().where(periods.count() == 6).dropna().rename("Wh")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, default=Path("hourly.csv"))
    args = cli.parse_args()
    aggregate(args.source).to_csv(args.out, float_format="%.0f")
