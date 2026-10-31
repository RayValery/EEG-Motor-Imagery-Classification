"""Static result figures (PNG) for the README."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import config  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
    "legend.frameon": False,
})


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.relative_to(config.BASE_DIR)}")


def plot_training_curves(history):
    epochs = np.arange(1, len(history["accuracy"]) + 1)
    best = int(np.argmax(history["val_accuracy"])) + 1
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title in [(axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")]:
        ax.plot(epochs, history[key], color=BLUE, lw=2, label="Train (S001-S080)")
        ax.plot(epochs, history[f"val_{key}"], color=ORANGE, lw=2,
                label="Validation (S081-S095)")
        ax.axvline(best, color=INK_2, lw=1, ls="--")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(axis="x", visible=False)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for ax in axes:
        ax.annotate(f"best val epoch {best}", xy=(best, 1), xycoords=("data", "axes fraction"),
                    xytext=(-4, -2), textcoords="offset points", ha="right", va="top",
                    color=INK_2, fontsize=9)
    axes[0].legend(loc="lower right")
    fig.suptitle("Training history", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    _save(fig, "training_curves.png")


def plot_confusion_matrix(cm):
    cm = np.asarray(cm)
    rates = cm / cm.sum(axis=1, keepdims=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{rates[i, j]:.1%}\n({cm[i, j]})", ha="center", va="center",
                    color="white" if rates[i, j] > 0.55 else INK, fontsize=11)
    ax.set_xticks([0, 1], config.CLASS_NAMES)
    ax.set_yticks([0, 1], config.CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Confusion matrix, test subjects")
    fig.tight_layout()
    _save(fig, "confusion_matrix.png")


def plot_per_subject(rows, metrics):
    rows = sorted(rows, key=lambda r: r["accuracy"], reverse=True)
    names = [r["subject"] for r in rows]
    acc = np.array([r["accuracy"] for r in rows])
    thr = np.median([r["chance_threshold_p05"] for r in rows])
    x = np.arange(len(rows))

    significant = np.array([r["above_chance"] in (True, "True") for r in rows])

    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.bar(x[significant], acc[significant], width=0.62, color=BLUE, zorder=2,
           label="above chance (p < 0.05)")
    ax.bar(x[~significant], acc[~significant], width=0.62, color=BLUES[1], zorder=2,
           label="not significant")
    for xi, a in zip(x, acc):
        ax.text(xi, a + 0.01, f"{a:.0%}", ha="center", va="bottom", fontsize=8, color=INK_2)
    # Reference lines, labelled in the right margin so they never collide with bars.
    right = len(x) - 0.4
    for y, color, ls, lw, label in [
        (metrics["accuracy"], ORANGE, "-", 1.5, f"pooled {metrics['accuracy']:.1%}"),
        (thr, INK_2, "--", 1, f"p < 0.05 ({thr:.0%})"),
        (0.5, INK, "-", 1, "chance 50%"),
    ]:
        ax.axhline(y, color=color, lw=lw, ls=ls, zorder=3)
        ax.text(right + 0.15, y, label, va="center", ha="left", fontsize=8,
                color=INK if color == INK else INK_2, clip_on=False)
    ax.set_xlim(-0.6, right)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set_ylim(0.4, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Accuracy")
    ax.grid(axis="x", visible=False)
    ax.set_title("Accuracy per unseen test subject")
    fig.tight_layout()
    _save(fig, "per_subject_accuracy.png")


def make_all_figures(metrics, rows, history=None):
    if history:
        plot_training_curves(history)
    plot_confusion_matrix(metrics["confusion_matrix"])
    plot_per_subject(rows, metrics)
