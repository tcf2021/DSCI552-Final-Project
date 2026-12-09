"""Classify a new RGB image using a frozen Keras backbone and its restored head."""

import argparse
import json
from pathlib import Path
import keras
import numpy as np
from PIL import Image, ImageOps
from .data import CLASSES, RESULTS, SIDE
from .features import NAMES, backbone


def predict(path, name):
    # The portable single-image path uses full-precision Keras for all backbones.
    keras.mixed_precision.set_global_policy("float32")
    with Image.open(path) as im:
        im = (
            ImageOps.exif_transpose(im)
            .convert("RGB")
            .resize((SIDE, SIDE), Image.Resampling.BILINEAR)
        )
        x = np.asarray(im, dtype="float32")[None, ...]
    if name.startswith("ResNet"):
        x = keras.applications.resnet.preprocess_input(x)
    elif name == "VGG16":
        x = keras.applications.vgg16.preprocess_input(x)
    encoder = backbone(name)
    features = encoder(x, training=False)
    head = keras.models.load_model(RESULTS / name / "head.keras", compile=False)
    p = np.asarray(head(features, training=False))[0]
    return {c: float(v) for c, v in zip(CLASSES, p)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("image", type=Path)
    cli.add_argument("--model", choices=NAMES)
    a = cli.parse_args()
    name = (
        a.model
        or json.loads((RESULTS / "comparison.json").read_text())["validation_choice"]
    )
    prob = predict(a.image, name)
    print(
        json.dumps(
            {"model": name, "scene": max(prob, key=prob.get), "probabilities": prob},
            indent=2,
        )
    )
