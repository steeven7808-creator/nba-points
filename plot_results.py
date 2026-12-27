"""Draw the README charts from the saved result tables."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
BLUE, GRAY, INK, MUTED = "#257de0", "#b8b8b8", "#191919", "#666666"


def bar_chart(values, colors, labels, title, subtitle, path):
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(values) + 1.3), dpi=160)
    ax.barh(range(len(values)), values, color=colors, height=0.55)
    for i, (value, label) in enumerate(zip(values, labels)):
        ax.text(max(value, 0) + max(values) * 0.01, i, label, va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(values)), values.index, color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.12)
    ax.xaxis.set_visible(False)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.text(0.02, 1 - 0.62 / fig.get_figheight(), subtitle, color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    test = pd.read_csv(RESULTS / "metrics_2025-26.csv", index_col="model")["MAE"]
    trained = test.index.str.contains("regression|LSTM")
    bar_chart(
        test, [BLUE if t else GRAY for t in trained], [f"{v:.3f}" for v in test],
        "Linear regression and the LSTM tie on the test season",
        "MAE in points, 2025-26, lower is better. Blue: trained models. Gray: simple baselines.",
        RESULTS / "test_mae.png",
    )

    ablation = pd.read_csv(RESULTS / "ablation.csv", index_col="variant")["LSTM MAE"]
    increase = (ablation - ablation["full (10 games)"]).drop("full (10 games)").sort_values(ascending=False)
    bar_chart(
        increase, [BLUE] * len(increase), [f"+{v:.3f}" for v in increase],
        "Game order matters more than opponent, rest or a longer window",
        "Increase in LSTM validation MAE (points) when one thing is changed.",
        RESULTS / "ablation.png",
    )
