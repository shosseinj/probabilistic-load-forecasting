"""Walk-forward calibration of hourly prediction intervals on UCI 374."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from figure import HERE, OUT, TEAL, INK, RUST, GRAY, plt, save

W = 168
ALPHA = 0.10


def features(y):
    df = pd.DataFrame(index=y.index)
    for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
        df[f"lag_{lag}"] = y.shift(lag)
    for hours in [6, 24, 168]:
        history = y.shift(1).rolling(hours)
        df[f"mean_{hours}"] = history.mean()
        df[f"sd_{hours}"] = history.std()
    df["hour"] = y.index.hour
    df["weekday"] = y.index.weekday
    return df.dropna()


def correction(scores, alpha):
    if not 0 < alpha < 1:
        raise ValueError("Invalid miscoverage rate")
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    if rank > len(scores):
        raise ValueError("Insufficient calibration observations")
    return max(0.0, np.sort(scores)[rank - 1])


def scores(y, lo, hi, alpha=ALPHA):
    if np.any(lo > hi):
        raise ValueError("Crossing endpoints")
    miss = np.maximum.reduce([lo - y, y - hi, np.zeros(len(y))])
    return dict(
        coverage=np.mean(miss == 0),
        width_Wh=np.mean(hi - lo),
        interval_score_Wh=np.mean(hi - lo + 2 * miss / alpha),
        upper_miss=np.mean(y > hi),
    )


def evaluate(y):
    x = features(y)
    parts = []
    for k in range(4):
        i = len(x) - (4 - k) * W
        # Keep calibration separate from fitting, and score strictly later observations.
        train, cal, test = x.iloc[: i - 2 * W], x.iloc[i - 2 * W : i], x.iloc[i : i + W]
        future = pd.concat([cal, test])
        pred = []
        for level in [ALPHA / 2, 1 - ALPHA / 2]:
            model = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=level,
                max_iter=70,
                early_stopping=False,
                max_leaf_nodes=8,
                min_samples_leaf=35,
                learning_rate=0.065,
                random_state=89,
            )
            model.fit(train, y.loc[train.index])
            pred.append(model.predict(future))
        lo, hi = np.sort(np.array(pred), axis=0)
        obs = y.loc[future.index].to_numpy()
        residual = np.maximum(lo - obs, obs - hi)
        fixed = correction(residual[: 2 * W], ALPHA)
        moving = np.array(
            [correction(residual[j - W : j], ALPHA) for j in range(2 * W, 3 * W)]
        )
        radius = correction(np.abs(cal.lag_1 - y.loc[cal.index]), ALPHA)
        obs = obs[-W:]
        ref = test.lag_1.to_numpy()
        lo, hi = lo[-W:], hi[-W:]
        for name, a, b in [
            ("persistence", ref - radius, ref + radius),
            ("raw", lo, hi),
            ("split", lo - fixed, hi + fixed),
            ("rolling", lo - moving, hi + moving),
        ]:
            frame = pd.DataFrame(
                dict(
                    observed=obs,
                    lower=np.maximum(0, a),
                    upper=b,
                    method=name,
                    week=k + 1,
                    peak=obs >= y.loc[train.index].quantile(0.90),
                ),
                index=test.index,
            )
            parts.append(frame)
    return pd.concat(parts)


def main():
    y = pd.read_csv(HERE / "hourly.csv", parse_dates=["date"], index_col="date").Wh
    if (
        len(y) != 3289
        or not y.index.to_series().diff().iloc[1:].eq(pd.Timedelta("1h")).all()
    ):
        raise ValueError("Missing hourly data")
    with threadpool_limits(limits=1):
        d = evaluate(y)
    d.to_csv(OUT / "intervals.csv", float_format="%.3f")
    rows = []
    for name, data in d.groupby("method"):
        for key, subset in [("all", data), ("high_load", data[data.peak])] + list(
            data.groupby("week")
        ):
            rows.append(
                dict(
                    method=name,
                    sample=key,
                    n=len(subset),
                    **scores(
                        subset.observed.to_numpy(),
                        subset.lower.to_numpy(),
                        subset.upper.to_numpy(),
                    ),
                )
            )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "performance.csv", index=False)
    print(
        report[report["sample"].isin(["all", "high_load"])]
        .round(3)
        .to_string(index=False)
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9.2, 3.2), gridspec_kw={"width_ratios": [1.55, 1]}
    )
    fig.subplots_adjust(wspace=0.39)
    sample = d[(d.method == "split") & (d.week == 4)]
    h = np.arange(W)
    a.fill_between(
        h, sample.lower, sample.upper, alpha=0.21, color=TEAL, label="Split interval"
    )
    a.plot(h, sample.observed, c=INK, lw=1, label="Observed")
    miss = (sample.observed < sample.lower) | (sample.observed > sample.upper)
    a.scatter(h[miss], sample.observed[miss], c=RUST, s=13, label="Miss")
    a.set(xlabel="Hour of last week", ylabel="Appliance energy (Wh)", xlim=(0, 167))
    a.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=3,
        columnspacing=0.7,
        handlelength=1.3,
    )
    d = report.pivot(index="method", columns="sample", values="coverage").sort_values(
        "all"
    )
    rows = np.arange(len(d))
    b.hlines(rows, d.high_load * 100, d["all"] * 100, color=GRAY, lw=1.5)
    b.scatter(d.high_load * 100, rows, color=RUST, s=32, label="High load", zorder=3)
    b.scatter(d["all"] * 100, rows, color=TEAL, s=32, label="All hours", zorder=3)
    b.axvline(90, color=INK, ls="--", lw=1)
    b.set(
        xlabel="Coverage (%)",
        xlim=(35, 100),
        ylim=(-0.45, 3.45),
        yticks=rows,
        yticklabels=d.index,
    )
    b.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=2,
        handlelength=0.9,
        columnspacing=0.9,
    )
    save(fig)


if __name__ == "__main__":
    main()
