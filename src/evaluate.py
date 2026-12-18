"""Metrics, uncertainty (entropy), and plotting helpers."""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .config import CLASS_ROMAN, FIG_DIR, NUM_CLASSES, RESULTS_DIR


def summary_metrics(y_true, probs):
    pred = probs.argmax(1)
    eps = 1e-12
    nll = float(-np.log(probs[np.arange(len(y_true)), y_true] + eps).mean())
    return dict(accuracy=float((pred == y_true).mean()),
                macro_f1=float(f1_score(y_true, pred, average="macro")),
                cross_entropy=nll)


def entropy(probs):
    """Predictive entropy H[p] = -sum_k p_k ln p_k (Bishop Ch 2). 0 = certain, ln 46 = 3.83 = clueless."""
    return -(probs * np.log(probs + 1e-12)).sum(1)


def reject_curve(y_true, probs, coverages=np.linspace(0.5, 1.0, 11)):
    """Decision theory reject option (Bishop Ch 4/5): refuse the most uncertain inputs.
    Returns accuracy on the kept fraction for each coverage."""
    H = entropy(probs)
    order = np.argsort(H)  # most confident first
    correct = probs.argmax(1) == y_true
    accs = [correct[order[: max(1, int(c * len(order)))]].mean() for c in coverages]
    return np.array(coverages), np.array(accs)


def top_confusions(y_true, pred, k=10):
    cm = confusion_matrix(y_true, pred, labels=range(NUM_CLASSES))
    np.fill_diagonal(cm, 0)
    flat = np.argsort(cm.ravel())[::-1][:k]
    rows = []
    for f in flat:
        t, p = divmod(int(f), NUM_CLASSES)
        if cm[t, p] == 0:
            break
        rows.append((CLASS_ROMAN[t], CLASS_ROMAN[p], int(cm[t, p])))
    return rows


# ----------------------------------------------------------------- plots
def savefig(name):
    path = FIG_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved figure -> results/figures/{name}.png")


def plot_curves(histories: dict, key="val_acc", title="", ylabel=None, name=None):
    plt.figure(figsize=(6.5, 4))
    for lbl, h in histories.items():
        plt.plot(range(1, len(h[key]) + 1), h[key], marker="o", ms=3, label=lbl)
    plt.xlabel("epoch")
    plt.ylabel(ylabel or key)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    if name:
        savefig(name)
    plt.show()


def plot_train_val(h, title="", name=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ep = range(1, len(h["train_loss"]) + 1)
    ax[0].plot(ep, h["train_loss"], label="train"); ax[0].plot(ep, h["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, h["train_acc"], label="train"); ax[1].plot(ep, h["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.suptitle(title)
    if name:
        savefig(name)
    plt.show()


def plot_confusion(y_true, pred, title="Confusion matrix", name=None):
    cm = confusion_matrix(y_true, pred, labels=range(NUM_CLASSES), normalize="true")
    plt.figure(figsize=(11, 10))
    plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(fraction=0.046)
    plt.xticks(range(NUM_CLASSES), CLASS_ROMAN, rotation=90, fontsize=7)
    plt.yticks(range(NUM_CLASSES), CLASS_ROMAN, fontsize=7)
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(title)
    if name:
        savefig(name)
    plt.show()


def show_images(X, titles, n_cols=10, figsize_per=1.1, name=None, suptitle=None):
    n = len(X)
    n_rows = int(np.ceil(n / n_cols))
    plt.figure(figsize=(n_cols * figsize_per, n_rows * (figsize_per + 0.35)))
    for i in range(n):
        plt.subplot(n_rows, n_cols, i + 1)
        plt.imshow(X[i], cmap="gray")
        plt.title(titles[i], fontsize=7)
        plt.axis("off")
    if suptitle:
        plt.suptitle(suptitle)
    plt.tight_layout()
    if name:
        savefig(name)
    plt.show()


# ----------------------------------------------------------------- results file
def save_results(name, obj):
    path = RESULTS_DIR / f"{name}.json"

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)
    print(f"saved results -> results/{name}.json")
