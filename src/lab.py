"""False Alarm Lab: plant known faults in real series, see which detectors notice."""
import numpy as np, pandas as pd
import autograd.numpy as anp
from autograd import grad
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.seasonal import STL

SERIES = {"nyc_taxi": 48, "machine_temperature_system_failure": 288,
          "ambient_temperature_system_failure": 24}  # samples per day
W = 24  # window length

def load(name, data="data"):
    x = pd.read_csv(f"{data}/{name}.csv")["value"].to_numpy(float)
    cut = len(x) // 2
    return (x - x[:cut].mean()) / x[:cut].std()

def inject(x, kind, rng, n=10, length=24):
    """Add n faults, one per equal block, so they never overlap."""
    y, spans = x.copy(), []
    block = len(x) // n
    for i in range(n):
        s = i * block + rng.integers(W, block - length)
        sign = rng.choice([-1, 1])
        if kind == "spike":   y[s:s+3] += sign * 2.5; e = s + 3
        elif kind == "shift": y[s:s+length] += sign * 1.2; e = s + length
        elif kind == "drift": y[s:s+length] += sign * np.linspace(0, 2, length); e = s + length
        spans.append((s, e))
    return y, spans

def windows(x):
    return np.lib.stride_tricks.sliding_window_view(x, W)

def pad(score):  # first W-1 points have no full window
    return np.r_[np.zeros(W - 1), score]

# Each fit_* takes (train, period) and returns score(series) using only past values.
def fit_stl(train, period):
    season = np.asarray(STL(train, period=period, robust=True).fit().seasonal)
    profile = np.array([np.median(season[i::period]) for i in range(period)])
    def score(x, start):
        r = x - profile[(start + np.arange(len(x))) % period]
        base = pd.Series(r).shift(1).rolling(7 * period, min_periods=1).median()
        return np.nan_to_num(np.abs(r - base.to_numpy()))
    return score

def feats(x):
    w = windows(x)
    return np.c_[w[:, -1], w[:, -1] - w[:, -2], w[:, -1] - w.mean(1), w.std(1), w.mean(1)]

def fit_forest(train, period):
    m = IsolationForest(n_estimators=200, random_state=0).fit(feats(train))
    return lambda x, start: pad(-m.score_samples(feats(x)))

def forward(p, X):
    """One-layer, one-head Transformer that predicts the next value."""
    h = X[:, :, None] * p["emb"] + p["pos"]
    q, k, v = h @ p["q"], h @ p["k"], h @ p["v"]
    a = q @ anp.swapaxes(k, 1, 2) / anp.sqrt(q.shape[-1])
    a = anp.exp(a - anp.max(a, axis=-1, keepdims=True))
    h = h + (a / anp.sum(a, axis=-1, keepdims=True)) @ v
    h = h + anp.tanh(h @ p["f1"]) @ p["f2"]
    return X[:, -1] + h[:, -1] @ p["out"]

def fit_transformer(train, period, d=16, steps=600, lr=0.01):
    rng = np.random.default_rng(0)
    shapes = {"emb": (d,), "pos": (W, d), "q": (d, d), "k": (d, d), "v": (d, d),
              "f1": (d, d), "f2": (d, d), "out": (d,)}
    p = {n: rng.normal(0, 0.1, s) for n, s in shapes.items()}
    w = windows(train); X, y = w[:-1], train[W:]
    g = grad(lambda p, i: anp.mean((forward(p, X[i]) - y[i]) ** 2))
    m = {n: 0 for n in p}; s = {n: 0 for n in p}
    for t in range(1, steps + 1):  # Adam
        gr = g(p, rng.integers(0, len(X), 64))
        for n in p:
            m[n] = 0.9 * m[n] + 0.1 * gr[n]; s[n] = 0.999 * s[n] + 0.001 * gr[n] ** 2
            p[n] = p[n] - lr * (m[n] / (1 - 0.9 ** t)) / (np.sqrt(s[n] / (1 - 0.999 ** t)) + 1e-8)
    def score(x, start):
        err = np.abs(x[W:] - forward(p, windows(x)[:-1]))
        return np.r_[np.zeros(W), err]
    return score

DETECTORS = {"STL": fit_stl, "Isolation Forest": fit_forest, "Transformer": fit_transformer}

def evaluate(score, thr, y, spans, start):
    alarm = score(y, start) > thr
    delays, inside = [], np.zeros(len(y), bool)
    for s, e in spans:
        inside[s:e + W] = True  # grace period for echoes after a fault
        hit = np.flatnonzero(alarm[s:e])
        if len(hit): delays.append(hit[0])
    onsets = alarm & ~np.r_[False, alarm[:-1]]
    return (len(delays) / len(spans), np.median(delays) if delays else np.nan,
            1000 * (onsets & ~inside).sum() / (~inside).sum())

def run(data="data", seeds=range(5), budget=0.99):
    rows = []
    for name, period in SERIES.items():
        x = load(name, data)
        a, b = int(.35 * len(x)), int(.5 * len(x))  # train | calibrate | test
        for det, fit in DETECTORS.items():
            score = fit(x[:a], period)
            thr = np.quantile(score(x[:b], 0)[a:], budget)  # same alarm budget for all
            for kind in ["spike", "shift", "drift"]:
                for seed in seeds:
                    y, spans = inject(x[b:], kind, np.random.default_rng(seed))
                    r, d, f = evaluate(score, thr, y, spans, b)
                    rows.append((name, det, kind, seed, r, d, f))
    return pd.DataFrame(rows, columns=["series", "detector", "fault", "seed",
                                       "caught", "delay", "false_alarms_per_1000"])
