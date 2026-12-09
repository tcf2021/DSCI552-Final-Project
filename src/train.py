"""Fit one regularized seven-way head on frozen features and restore the best epoch."""

import argparse, json
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
from .data import CLASSES, RESULTS, CACHE, SEED, image_frame
from .features import NAMES, DIMS

BATCH, L2, LR, MIN_EPOCHS, MAX_EPOCHS, PATIENCE = 128, 1e-4, 1e-3, 50, 80, 10


def classifier(dim):
    inputs = keras.Input((dim,), name="penultimate_features")
    x = keras.layers.BatchNormalization(
        center=False, scale=False, momentum=0.95, name="feature_bn"
    )(inputs)
    x = keras.layers.Dropout(0.2, seed=SEED, name="dropout")(x)
    x = keras.layers.Dense(
        len(CLASSES),
        activation="relu",
        bias_initializer="ones",
        kernel_regularizer=keras.regularizers.L2(L2),
        name="scene_scores",
    )(x)
    return keras.Model(inputs, keras.layers.Softmax(name="probabilities")(x))


def evaluate(y, p):
    label_ids = np.arange(len(CLASSES))
    pred = p.argmax(axis=1)
    pre, rec, f1, _ = precision_recall_fscore_support(
        y, pred, labels=label_ids, average="macro", zero_division=0
    )
    auc = roc_auc_score(y, p, labels=label_ids, average="macro", multi_class="ovr")
    return dict(
        accuracy=accuracy_score(y, pred), precision=pre, recall=rec, f1=f1, auc_ovr=auc
    )


def fit_head(name, d):
    keras.backend.clear_session()
    keras.mixed_precision.set_global_policy("float32")
    keras.utils.set_random_seed(SEED)
    dim = DIMS[name]
    keep = image_frame(d)
    sizes = [int(sum(keep.split == s)) for s in ("train", "validation", "test")]
    n, nv, nt = sizes
    feats = np.load(CACHE / (name + "_features.npy"), mmap_mode="r")
    stop = n + nv + nt
    if (
        feats.shape != (stop + n, dim)
        or not (CACHE / (name + "_features.json")).is_file()
    ):
        raise RuntimeError("Feature cache is incomplete.")
    xs = np.concatenate([feats[:n], feats[stop:]], axis=0)
    labels = keep.class_id.to_numpy(dtype="int32")
    yh = np.eye(len(CLASSES), dtype="float32")[np.tile(labels[:n], 2)]
    rng = np.random.default_rng(SEED)
    model = classifier(dim)
    opt = keras.optimizers.Adam(learning_rate=LR)
    loss_fn = keras.losses.CategoricalCrossentropy()

    @tf.function(
        input_signature=[
            tf.TensorSpec([None, dim], tf.float32),
            tf.TensorSpec([None, len(CLASSES)], tf.float32),
        ],
        autograph=False,
    )
    def step(x, y):
        with tf.GradientTape() as tape:
            p = model(x, training=True)
            loss = loss_fn(y, p) + tf.add_n(model.losses)
        g = tape.gradient(loss, model.trainable_weights)
        opt.apply_gradients(zip(g, model.trainable_weights))
        return loss

    @tf.function(
        input_signature=[tf.TensorSpec([None, dim], tf.float32)], autograph=False
    )
    def infer(x):
        return model(x, training=False)

    def predict(x):
        return np.concatenate(
            [infer(x[j : j + 512]).numpy() for j in range(0, len(x), 512)]
        )

    hist = []
    best_count = nv + 1
    best_epoch = 0
    best_weights = None
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(yh))
        total = 0.0
        for j in range(0, len(order), BATCH):
            idx = order[j : j + BATCH]
            total += len(idx) * float(step(xs[idx], yh[idx]).numpy())
        train_predictions = predict(feats[:n]).argmax(axis=1)
        val_predictions = predict(feats[n : n + nv]).argmax(axis=1)
        misses = int(np.count_nonzero(val_predictions != labels[n : n + nv]))
        hist.append(
            dict(
                epoch=epoch,
                train_error=np.mean(train_predictions != labels[:n]),
                validation_error=misses / nv,
                validation_misses=misses,
                optimization_loss=total / len(order),
            )
        )
        if misses < best_count:
            best_count = misses
            best_epoch = epoch
            best_weights = model.get_weights()
        if epoch % 10 == 0:
            print(
                f"{name} epoch {epoch}: validation {misses / nv:.4f}, best epoch {best_epoch}",
                flush=True,
            )
        if epoch >= MIN_EPOCHS and epoch - best_epoch >= PATIENCE:
            break
    assert best_weights is not None
    model.set_weights(best_weights)
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "head.keras")
    # Predictions on the untouched official test rows are computed only after model selection.
    scores = predict(feats[:stop]).astype("float64")
    scores /= scores.sum(axis=1, keepdims=True)
    assert np.isfinite(scores).all() and np.allclose(scores.sum(axis=1), 1)
    estimates = keep[["path", "split", "label", "class_id"]].copy()
    estimates["predicted_id"] = scores.argmax(axis=1)
    for k, c in enumerate(CLASSES):
        estimates["p_" + c] = scores[:, k]
    estimates.to_csv(
        out / "predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    aggregate = []
    per = []
    for split in ("train", "validation", "test"):
        mask = keep.split.eq(split).to_numpy()
        y = labels[mask]
        p = scores[mask]
        pred = p.argmax(axis=1)
        aggregate.append(dict(model=name, split=split, n=len(y), **evaluate(y, p)))
        prec, rec, f1, support = precision_recall_fscore_support(
            y, pred, labels=np.arange(len(CLASSES)), zero_division=0
        )
        for i, c in enumerate(CLASSES):
            per.append(
                dict(
                    model=name,
                    split=split,
                    label=c,
                    support=support[i],
                    precision=prec[i],
                    recall=rec[i],
                    f1=f1[i],
                    auc_ovr=roc_auc_score(y == i, p[:, i]),
                )
            )
        cm = confusion_matrix(y, pred, labels=np.arange(len(CLASSES)))
        pd.DataFrame(
            cm, index=pd.Index(CLASSES, name="actual"), columns=CLASSES
        ).to_csv(out / (split + "_confusion.csv"))
    assert round((1 - aggregate[1]["accuracy"]) * nv) == best_count
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    pd.DataFrame(aggregate).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(per).to_csv(out / "by_class.csv", index=False)
    record = dict(
        model=name,
        epochs=len(hist),
        selected_epoch=best_epoch,
        validation_misses=best_count,
        feature_dimension=dim,
        trainable_parameters=sum(
            int(np.prod(v.shape)) for v in model.trainable_weights
        ),
        feature_cache=json.loads((CACHE / (name + "_features.json")).read_text()),
    )
    (out / "fit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, "complete", aggregate[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=NAMES)
    name = p.parse_args().model
    fit_head(name, pd.read_csv(RESULTS / "manifest.csv").fillna(""))
