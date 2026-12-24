"""Charts for the evaluation results (Matplotlib, written to reports/charts)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {"precision": "Precision@10", "recall": "Recall@10", "f1": "F1@10", "ap": "MAP@10", "ndcg": "NDCG@10"}


def plot_method_comparison(summary, path, title="Retrieval methods compared (test queries)"):
    """Grouped bars: one group per metric, one bar per method."""
    metrics = [m for m in LABELS if m in summary.columns]
    methods = list(summary.index)
    x = np.arange(len(metrics))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, method in enumerate(methods):
        ax.bar(x + i * width, [summary.loc[method, m] for m in metrics], width, label=method)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([LABELS[m] for m in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean score")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_category_metric(by_category, metric, path):
    """Mean ``metric`` per query category and method."""
    table = by_category[metric].unstack("method")
    ax = table.plot(kind="bar", figsize=(10, 5))
    ax.set_ylabel(LABELS.get(metric, metric))
    ax.set_ylim(0, 1)
    ax.set_title(f"{LABELS.get(metric, metric)} by query category")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
