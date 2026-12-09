"""Audit the distributed images, split, selected epochs and reported metrics."""

import hashlib, json
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
from .data import DATA, RESULTS, CACHE, CLASSES
from .report import NAMES


def check():
    import keras

    m = pd.read_csv(RESULTS / "manifest.csv").fillna("")
    digests = {}
    archives = pd.read_csv(DATA / "shards.csv")
    for item in archives.itertuples():
        path = DATA / "shards" / item.archive
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == item.sha256
        with ZipFile(path) as z:
            assert len(z.namelist()) == item.images
            for fn in z.namelist():
                assert fn not in digests
                digests[fn] = hashlib.sha256(z.read(fn)).hexdigest()
    assert digests == m.set_index("path").sha256.to_dict()
    hashes = {
        split: set(g.sha256) for split, g in m[m.split != "excluded"].groupby("split")
    }
    assert not (
        hashes["train"] & hashes["validation"]
        or hashes["train"] & hashes["test"]
        or hashes["test"] & hashes["validation"]
    )
    assert m.loc[m.source == "seg_test", "split"].eq("test").all() and m.path.is_unique
    sizes = (
        m.query("split in ['train','validation']")
        .groupby(["label", "split"])
        .size()
        .unstack()
    )
    assert (sizes.validation == np.floor(0.2 * sizes.sum(axis=1) + 0.5)).all()
    combined = pd.read_csv(RESULTS / "metrics.csv")
    assert len(combined) == 12
    for model in NAMES:
        p = RESULTS / model
        info = json.loads((p / "fit.json").read_text())
        h = pd.read_csv(p / "history.csv")
        ens = pd.read_csv(p / "predictions.csv.gz")
        columns = ["p_" + cl for cl in CLASSES]
        assert len(h) >= 20 and h.epoch.tolist() == list(range(1, len(h) + 1))
        assert info["selected_epoch"] == h.loc[h.validation_misses.idxmin(), "epoch"]
        assert (p / "head.keras").stat().st_size > 1000 and info[
            "trainable_parameters"
        ] == (info["feature_dimension"] + 1) * 7
        head = keras.models.load_model(p / "head.keras", compile=False)
        assert (
            tuple(head.output_shape) == (None, 7) and len(head.trainable_weights) == 2
        )
        feature_file = CACHE / (model + "_features.npy")
        if feature_file.is_file():
            feat = np.load(feature_file, mmap_mode="r")
            loc = np.linspace(0, len(ens) - 1, 28, dtype=int)
            sampled = head(np.asarray(feat[loc]), training=False).numpy()
            assert np.allclose(sampled, ens.iloc[loc][columns].to_numpy(), atol=2e-6)
        for split in ["train", "validation", "test"]:
            g = ens[ens.split == split].sort_values("path")
            meta = m[m.split == split].sort_values("path")
            assert g.path.tolist() == meta.path.tolist() and np.array_equal(
                g.class_id, meta.class_id
            )
            prob = g[columns].to_numpy()
            y = g.class_id.to_numpy()
            pred = prob.argmax(1)
            assert (
                np.isfinite(prob).all()
                and np.allclose(prob.sum(1), 1)
                and (prob >= 0).all()
                and np.array_equal(pred, g.predicted_id)
            )
            pre, rec, f1, _ = precision_recall_fscore_support(
                y, pred, average="macro", zero_division=0
            )
            target = combined[
                (combined.model == model) & (combined.split == split)
            ].iloc[0]
            assert np.allclose(
                [
                    accuracy_score(y, pred),
                    pre,
                    rec,
                    f1,
                    roc_auc_score(y, prob, multi_class="ovr", average="macro"),
                ],
                target[["accuracy", "precision", "recall", "f1", "auc_ovr"]].to_numpy(
                    dtype=float
                ),
            )
            cm = confusion_matrix(y, pred, labels=range(7))
            assert np.array_equal(
                cm, pd.read_csv(p / (split + "_confusion.csv"), index_col=0)
            )
            if split == "validation":
                assert int(sum(y != pred)) == int(h.validation_misses.min())
    print(
        f"Verified {len(digests):,} original images, class-stratified split, four restored epochs and all 12 metric rows."
    )


if __name__ == "__main__":
    check()
