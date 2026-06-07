"""Generate README figures for mlcourse.ai curation."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

# Decision boundary
X, y = make_classification(n_samples=300, n_features=2, n_redundant=0, random_state=42)
clf = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X, y)
xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200),
                     np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200))
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
fig, ax = plt.subplots(figsize=(7, 5))
ax.contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu")
ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdYlBu", edgecolors="k", s=25)
ax.set_title("Decision tree — partições axis-aligned (max_depth=4)")
fig.tight_layout()
fig.savefig(OUT / "decision_boundary.png", dpi=150)
plt.close()

# Time series
data_path = Path(__file__).resolve().parents[1] / "time-series" / "data" / "ads.csv"
if data_path.exists():
    ads = pd.read_csv(data_path, index_col=0, parse_dates=True)
    series = ads["ads"] if "ads" in ads.columns else ads.iloc[:, 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    series.iloc[:200].plot(ax=ax, color="#2563eb", lw=1.5)
    ax.set_title("Série temporal — page views (ads.csv, primeiros 200 pontos)")
    ax.set_ylabel("Views")
    fig.tight_layout()
    fig.savefig(OUT / "time_series_ads.png", dpi=150)
    plt.close()

# SGD convergence
wh = Path(__file__).resolve().parents[1] / "sgd" / "data" / "weights_heights.csv"
if wh.exists():
    df = pd.read_csv(wh)
    x = df.iloc[:, 1].values if df.shape[1] > 1 else df.iloc[:, 0].values
    y = df.iloc[:, 0].values if df.shape[1] > 1 else df.iloc[:, 1].values
    x = (x - x.mean()) / x.std()
    losses = []
    w, b, eta = 0.0, 0.0, 0.01
    for _ in range(200):
        pred = w * x + b
        err = pred - y
        losses.append(np.mean(err ** 2))
        w -= eta * 2 * np.mean(err * x)
        b -= eta * 2 * np.mean(err)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(losses, color="#7c3aed", lw=2)
    ax.set_xlabel("Iteração")
    ax.set_ylabel("MSE")
    ax.set_title("SGD — convergência do loss (weights_heights.csv)")
    fig.tight_layout()
    fig.savefig(OUT / "sgd_convergence.png", dpi=150)
    plt.close()

print(f"Saved figures to {OUT}")
