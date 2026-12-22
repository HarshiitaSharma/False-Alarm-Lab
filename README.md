# False Alarm Lab
**Can you trust the alarm?** Known faults (spike, shift, drift) are planted in real time series, and three detectors try to catch them.

## Result
Each alarm threshold was set to flag 1% of a calibration period. On later data, false alarms ranged from about 1 to 34 per 1000 points.

| Detector (average) | Spike caught | Shift caught | Drift caught | False alarm episodes per 1000 |
|---|---|---|---|---|
| STL baseline | 75% | 41% | 56% | ~12 |
| Isolation Forest | 92% | 86% | 82% | ~16 |
| Tiny Transformer | 100% | 100% | 77% | ~19 |

The detectors that catch more also raise more false alarms, so this is not a clean ranking.

## Run
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    jupyter lab notebooks/false_alarm_lab.ipynb

## Limits
- Series contain real anomalies too; alarms on those are counted as false.
- The Transformer is a one-layer, one-head forecaster written with NumPy and autograd.
- STL uses a seasonal profile from training data plus a trailing median, so it never looks ahead.
- Fault sizes are fixed, and only three series are tested.

## Data
From the Numenta Anomaly Benchmark: https://github.com/numenta/NAB
