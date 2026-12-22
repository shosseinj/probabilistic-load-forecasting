# Why load intervals miss the busiest hours

Rolling calibration covered 94.3% of 672 one-hour forecasts but only 68.9% of the 61 high-load hours. A controller using the upper limit as a reserve estimate would miss 19 of those peaks.

![The last test week with split-calibrated intervals, followed by coverage across all four weeks. The dashed line marks 90%.](results/figure.svg)

*The last test week with split-calibrated intervals, followed by coverage across all four weeks. The dashed line marks 90%.*

## Measured appliance energy  ·  Four weekly backtests

Two gradient-boosted models estimate the 5th and 95th percentiles from historical loads and calendar features. Each weekly refit reserves the preceding 336 hours for calibration. The rolling rule updates its correction using the latest 168 completed forecasts. The baseline centers a calibrated interval on the previous observation.

| Method | All hours | High load | Mean width |
|:---|---:|---:|---:|
| Persistence | 90.5% | 44.3% | 1,077 Wh |
| Raw quantiles | 92.9% | 67.2% | 752 Wh |
| Fixed calibration | 93.8% | 67.2% | 762 Wh |
| Rolling calibration | 94.3% | 68.9% | 761 Wh |

## Coverage and sharpness disagree

Raw quantiles give the lowest overall interval score at 1,024 Wh, against 1,026 Wh for rolling calibration. The latter covers one more high-load hour. These 61 observations come from one home, and selecting them by realized load makes this a retrospective diagnostic.

Each fold defines high load using its training period’s 90th percentile. Features use lags from 1 to 168 hours and shifted trailing means and standard deviations. As each target becomes known it can enter later forecasts. This protocol evaluates one-step predictions with weekly refits.

The conformal adjustment takes rank ceil(0.9 × (n + 1)) of the calibration residuals max(lower − y, y − upper), floored at zero. Endpoints are ordered and the lower endpoint is clipped at zero. Serial dependence precludes assuming an exchangeability guarantee. The interval score adds 20 times the distance outside the interval to its width, so lower is better.

[Forecasts by timestamp](results/intervals.csv) include peak flags. [Performance by week and subset](results/performance.csv) includes upper misses and scores. The target covers appliances only.

## Meter data and reuse

Luis Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), UCI Machine Learning Repository. The derived observations are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Hourly sums of the Appliances column in Wh. The timestamps mark the beginning of each clock hour. Only complete groups of six consecutive ten-minute readings are retained. The 3,289 hours span 11 January to 27 May 2016. To rebuild the included data, download the [original file](https://github.com/LuisM78/Appliances-energy-prediction-data/blob/master/energydata_complete.csv) and run `python prepare.py energydata_complete.csv` before the study.

## Reproduce the results

Run from the repository root in a fresh Python 3.12 environment. The bundled inputs and fixed random seeds allow offline execution after installation.

```bash
python -m pip install -r requirements.txt
python study.py
python -m unittest -v
```

The scripts overwrite the generated files in [results](results/). Set `PRINT_FIGURES` to an existing directory to export additional PDF and PNG copies.
