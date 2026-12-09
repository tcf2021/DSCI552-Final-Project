"""CPU-only inference optimization. The layers and ImageNet weights come from Keras."""

import gc
import json
import numpy as np
import tensorflow as tf
import keras
import openvino as ov
from .data import CACHE, SIDE


def prepare(name, reference_pixels, threads=8):
    from .features import backbone

    folder = CACHE / "ir"
    folder.mkdir(exist_ok=True)
    key = f"{name}-keras{keras.__version__}-ov{ov.__version__.split('-')[0]}"
    file = folder / (key + ".xml")
    verified = folder / (key + ".json")
    if not (
        file.is_file() and file.with_suffix(".bin").is_file() and verified.is_file()
    ):
        keras.mixed_precision.set_global_policy("float32")
        base = backbone(name)
        fn = (
            keras.applications.vgg16.preprocess_input
            if name == "VGG16"
            else keras.applications.resnet.preprocess_input
        )

        @tf.function(
            input_signature=[tf.TensorSpec([None, SIDE, SIDE, 3], tf.uint8)],
            autograph=False,
        )
        def forward(x):
            return base(fn(tf.cast(x, tf.float32)), training=False)

        gold = forward(reference_pixels).numpy()
        graph = ov.convert_model(forward, input=[-1, SIDE, SIDE, 3])
        ov.save_model(graph, str(file), compress_to_fp16=False)
        del graph, base, forward
        keras.backend.clear_session()
        gc.collect()
    else:
        gold = None
    core = ov.Core()
    model = core.compile_model(
        str(file),
        "CPU",
        {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": "bf16",
            "INFERENCE_NUM_THREADS": int(threads),
            "NUM_STREAMS": "1",
            "ENABLE_CPU_PINNING": False,
        },
    )
    if gold is not None:
        actual = model(reference_pixels)[0]
        similarity = np.sum(actual * gold, axis=1) / np.maximum(
            np.linalg.norm(actual, axis=1) * np.linalg.norm(gold, axis=1), 1e-20
        )
        if not np.all(similarity > 0.995):
            raise RuntimeError(
                f"Compiled features disagree with the Keras reference: {similarity}"
            )
        verified.write_text(
            json.dumps(
                {
                    "reference_rows": len(gold),
                    "minimum_cosine": float(similarity.min()),
                    "weights_compressed": False,
                },
                indent=2,
            )
        )
    return model, json.loads(verified.read_text())
