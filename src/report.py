"""Plots, macro metrics and paired comparisons from the restored model checkpoints."""

from itertools import combinations
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from .data import CLASSES, RESULTS, SEED, view

NAMES = ("ResNet50", "ResNet101", "EfficientNetB0", "VGG16")
MODELS_ORDER = {n: k for k, n in enumerate(NAMES)}


def plot_images(d):
    img = RESULTS / "figures"
    img.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 7, figsize=(12, 2.15), layout="constrained")
    items = []
    for cl, ax in zip(CLASSES, axes):
        f = (
            d[(d.split == "train") & (d.label == cl)]
            .sample(1, random_state=SEED)
            .path.iloc[0]
        )
        items.append(f)
        ax.imshow(view(f))
        ax.set_title(cl.capitalize(), fontsize=10)
        ax.axis("off")
    fig.savefig(img / "training_examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 4.6), layout="constrained")
    for j, k in enumerate((1, 2, 6)):
        for i in (0, 1):
            ax = axes[i, j]
            ax.imshow(view(items[k], bool(i)))
            ax.set(xticks=[], yticks=[])
            if not i:
                ax.set_title(CLASSES[k].capitalize())
            if j == 0:
                ax.set_ylabel(("Original", "Augmented")[i])
    fig.savefig(img / "augmentation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def paired(dfs, repeats=5000):
    # Each bootstrap replicate reuses the same test-row indices for all models.
    # Stratifying by true label preserves the seven fixed test class sizes.
    base = dfs[NAMES[0]].sort_values("path").reset_index(drop=True)
    y = base.class_id.to_numpy()
    codes = []
    for model in NAMES:
        f = dfs[model].sort_values("path").reset_index(drop=True)
        if not f[["path", "class_id"]].equals(base[["path", "class_id"]]):
            raise ValueError("Unpaired test rows")
        codes.append(7 * y + f.predicted_id.to_numpy())
    codes = np.stack(codes)
    groups = [np.flatnonzero(y == c) for c in range(7)]

    def f1(ix):
        cm = np.stack(
            [np.bincount(row[ix], minlength=49).reshape(7, 7) for row in codes]
        )
        denom = cm.sum(axis=1) + cm.sum(axis=2)
        return (2 * np.diagonal(cm, axis1=1, axis2=2) / denom).mean(axis=1)

    original = f1(np.arange(len(y)))
    rng = np.random.default_rng(SEED)
    boot = np.empty((repeats, 4))
    for k in range(repeats):
        ix = np.concatenate(
            [rng.choice(group, len(group), replace=True) for group in groups]
        )
        boot[k] = f1(ix)
    rows = []
    alpha = 0.05 / 6
    for i, j in combinations(range(4), 2):
        lo, hi = np.quantile(boot[:, i] - boot[:, j], [alpha / 2, 1 - alpha / 2])
        rows.append((NAMES[i], NAMES[j], original[i] - original[j], lo, hi))
    return pd.DataFrame(
        rows, columns=["model_a", "model_b", "f1_a_minus_b", "lower", "upper"]
    )


def build_results():
    image_dir = RESULTS / "figures"
    image_dir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(RESULTS / "manifest.csv").fillna("")
    plot_images(d)
    metrics = pd.concat(
        [pd.read_csv(RESULTS / m / "metrics.csv") for m in NAMES], ignore_index=True
    )
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    stats = {m: json.loads((RESULTS / m / "fit.json").read_text()) for m in NAMES}
    val = metrics[metrics.split == "validation"]
    test = metrics[metrics.split == "test"]
    winner = val.sort_values(
        ["accuracy", "f1"], ascending=False, kind="stable"
    ).model.iloc[0]
    ranking = test.sort_values("f1", ascending=False, kind="stable").model.tolist()
    top, second = ranking[:2]
    histories = {m: pd.read_csv(RESULTS / m / "history.csv") for m in NAMES}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey=True, layout="constrained")
    for ax, m in zip(axes.flat, NAMES):
        h = histories[m]
        ep = stats[m]["selected_epoch"]
        y = h.loc[h.epoch == ep, "validation_error"].iloc[0]
        ax.plot(h.epoch, h.train_error, color="#255783", label="Training")
        ax.plot(h.epoch, h.validation_error, color="#ba552a", label="Validation")
        ax.plot(ep, y, "o", color="#71320e", ms=4, label="Restored epoch")
        ax.set(title=m, xlabel="Epoch", ylabel="Classification error")
        ax.grid(axis="y", alpha=0.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    max_error = max(
        h[["train_error", "validation_error"]].to_numpy().max()
        for h in histories.values()
    )
    axes[0, 0].set_ylim(0, min(1.0, 1.08 * max_error))
    axes[0, 0].legend(fontsize=8)
    fig.savefig(image_dir / "error_curves.png", dpi=150)
    plt.close(fig)
    cm = pd.read_csv(RESULTS / winner / "test_confusion.csv", index_col=0)
    a = cm.to_numpy()
    frac = a / a.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    art = ax.imshow(frac, vmin=0, vmax=1, cmap="Blues")
    fig.colorbar(art, ax=ax, label="Fraction of true class")
    ax.set_xticks(range(7), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(7), CLASSES)
    ax.set(
        xlabel="Predicted scene",
        ylabel="True scene",
        title=winner + " — official test set",
    )
    for i in range(7):
        for j in range(7):
            ax.text(
                j,
                i,
                str(a[i, j]),
                ha="center",
                va="center",
                color="white" if frac[i, j] > 0.55 else "#243644",
                fontsize=8,
            )
    fig.savefig(image_dir / "test_confusion.png", dpi=150)
    plt.close(fig)
    pred = {
        m: pd.read_csv(RESULTS / m / "predictions.csv.gz").query("split == 'test'")
        for m in NAMES
    }
    intervals = paired(pred)
    intervals.to_csv(RESULTS / "paired_f1_intervals.csv", index=False)

    def interval(m1, m2):
        name1, name2 = (m1, m2) if MODELS_ORDER[m1] < MODELS_ORDER[m2] else (m2, m1)
        row = intervals[
            (intervals.model_a == name1) & (intervals.model_b == name2)
        ].iloc[0]
        return (
            [float(row.lower), float(row.upper)]
            if name1 == m1
            else [-float(row.upper), -float(row.lower)]
        )

    by = test.set_index("model")
    all_metrics = ["precision", "recall", "f1", "auc_ovr"]
    off = a.copy()
    np.fill_diagonal(off, 0)
    row, col = np.unravel_index(np.argmax(off), off.shape)
    data = {
        "validation_choice": winner,
        "test_f1_order": ranking,
        "top_f1": float(by.loc[top, "f1"]),
        "runner_f1": float(by.loc[second, "f1"]),
        "top_minus_runner": float(by.loc[top, "f1"] - by.loc[second, "f1"]),
        "top_minus_runner_ci": interval(top, second),
        "top_separated_in_f1": bool(all(interval(top, m)[0] > 0 for m in ranking[1:])),
        "test_metric_leaders": {k: by[k].idxmax() for k in all_metrics},
        "test_count": int(a.sum()),
        "frequent_confusion": {
            "actual": CLASSES[row],
            "predicted": CLASSES[col],
            "n": int(a[row, col]),
            "class_n": int(a[row].sum()),
        },
        "bootstrap_repetitions": 5000,
    }
    (RESULTS / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


def comparison_text(a):
    first, runner = a["test_f1_order"][:2]
    lo, hi = a["top_minus_runner_ci"]
    delta = 100 * a["top_minus_runner"]
    parts = [
        f"{a['validation_choice']} made the fewest validation errors. On the official test set, {first} had the highest macro F1 ({a['top_f1']:.4f}), followed by {runner} ({a['runner_f1']:.4f}).",
        f"The gap was {delta:.2f} percentage points, with an adjusted interval of [{100 * lo:.2f}, {100 * hi:.2f}] percentage points.",
    ]
    if a["top_separated_in_f1"]:
        parts.append(
            f"{first} has a clear test macro-F1 advantage over all three alternatives on this split."
        )
    elif lo <= 0 <= hi:
        parts.append(
            "Neither of the top two models had a clear F1 advantage on this test set."
        )
    else:
        parts.append("The leading model did not separate clearly from all three alternatives.")
    leaders = a["test_metric_leaders"]
    names = {
        "precision": "precision",
        "recall": "recall",
        "auc_ovr": "one-vs-rest AUC",
    }
    if len(set(leaders.values())) == 1:
        parts.append(f"{first} also leads on the three other reported test metrics.")
    else:
        for model in dict.fromkeys(leaders[k] for k in names):
            scores = [word for k, word in names.items() if leaders[k] == model]
            parts.append(f"{model} had the highest {' and '.join(scores)}.")
    mix = a["frequent_confusion"]
    parts.append(
        f"{a['validation_choice']} classified {mix['n']} of {mix['class_n']} {mix['actual']} images as {mix['predicted']}, its most common mistake."
    )
    return " ".join(parts)


if __name__ == "__main__":
    print(comparison_text(build_results()))
