"""Forward passes through frozen ImageNet feature extractors; no backbone is fitted."""

import argparse, importlib.util, json, os, platform, time
import numpy as np
import tensorflow as tf
import keras
from filelock import FileLock
from .data import CACHE, RESULTS, SIDE, pixel_cache

NAMES = ("ResNet50", "ResNet101", "EfficientNetB0", "VGG16")
DIMS = dict(zip(NAMES, (2048, 2048, 1280, 4096)))


def backbone(name):
    if name == "VGG16":
        original = keras.applications.VGG16(weights="imagenet", include_top=True)
        net = keras.Model(
            original.input, original.get_layer("fc2").output, name="vgg16_fc2"
        )
    else:
        constructor = getattr(keras.applications, name)
        net = constructor(
            include_top=False,
            weights="imagenet",
            input_shape=(SIDE, SIDE, 3),
            pooling="avg",
        )
    net.trainable = False
    if net.trainable_weights:
        raise RuntimeError("The extractor must be fully frozen.")
    return net


def extract(name, d, batch=32, policy=None, engine="auto", stop_after=None):
    """Optionally checkpoint a partial feature pass; only full caches can be fitted."""
    CACHE.mkdir(exist_ok=True)
    with FileLock(str(CACHE / (name + ".lock"))):
        return _extract(name, d, batch, policy, engine, stop_after)


def _extract(name, d, batch, policy, engine, stop_after):
    gpu = bool(tf.config.list_physical_devices("GPU"))
    x86 = platform.machine().lower() in {"x86_64", "amd64"}
    has_ov = x86 and importlib.util.find_spec("openvino") is not None
    if policy is None:
        if gpu:
            policy = "mixed_float16"
        else:
            bf16 = False
            if has_ov:
                import openvino as ov

                bf16 = "BF16" in ov.Core().get_property(
                    "CPU", "OPTIMIZATION_CAPABILITIES"
                )
            policy = "mixed_bfloat16" if bf16 else "float32"
    fn, sig = pixel_cache(d)
    src = np.load(fn, mmap_mode="r")
    n = len(src)
    path = CACHE / (name + "_features.npy")
    complete = CACHE / (name + "_features.json")
    progress = CACHE / (name + "_progress.json")
    key = {
        "pixels": sig,
        "model": name,
        "weights": "imagenet",
        "keras": keras.__version__,
        "tensorflow": tf.__version__,
        "policy": policy,
        "dimension": DIMS[name],
    }
    cpu_opt = engine == "openvino" or (
        engine == "auto"
        and name in ("ResNet101", "VGG16")
        and policy == "mixed_bfloat16"
        and not gpu
        and has_ov
    )
    if cpu_opt:
        import openvino as ov

        if name not in ("ResNet101", "VGG16") or policy != "mixed_bfloat16":
            raise ValueError(
                "The compiled path is provided for the two larger CPU extractors in bfloat16."
            )
        key.update(engine="OpenVINO CPU", openvino=ov.__version__)
    if path.exists() and complete.exists() and json.loads(complete.read_text()) == key:
        return path
    keras.backend.clear_session()
    keras.mixed_precision.set_global_policy(policy)
    if cpu_opt:
        from .compiled import prepare

        refs = np.asarray(src[np.linspace(0, len(src) - 1, 4, dtype=int)])
        optimized, check = prepare(
            name, refs, threads=int(os.getenv("TF_NUM_INTRAOP_THREADS", "8"))
        )
        (RESULTS / name).mkdir(parents=True, exist_ok=True)
        (RESULTS / name / "keras_equivalence.json").write_text(
            json.dumps(check, indent=2) + "\n"
        )
        print(name, "Keras equivalence check:", check, flush=True)

        def infer(batch_pixels):
            return optimized(batch_pixels)[0]
    else:
        net = backbone(name)

        @tf.function(
            input_signature=[tf.TensorSpec((None, SIDE, SIDE, 3), tf.uint8)],
            autograph=False,
        )
        def forward(x):
            x = tf.cast(x, tf.float32)
            if name.startswith("ResNet"):
                x = keras.applications.resnet.preprocess_input(x)
            elif name == "VGG16":
                x = keras.applications.vgg16.preprocess_input(x)
            # EfficientNetB0 includes its own input rescaling/normalization layers.
            return tf.cast(net(x, training=False), tf.float32)

        def infer(batch_pixels):
            return forward(batch_pixels).numpy()

    record = json.loads(progress.read_text()) if progress.exists() else {}
    if path.exists() and record.get("key") == key:
        out = np.load(path, mmap_mode="r+")
        start = record["count"]
    else:
        out = np.lib.format.open_memmap(
            path, mode="w+", dtype="float32", shape=(n, DIMS[name])
        )
        start = 0
    tic = time.monotonic()
    mark = start
    stop = n if stop_after is None else min(n, stop_after)
    for lo in range(start, stop, batch):
        hi = min(stop, lo + batch)
        outputs = infer(np.asarray(src[lo:hi]))
        if not np.isfinite(outputs).all():
            raise ValueError(f"Non-finite features in {name}, row {lo}")
        out[lo:hi] = outputs
        if hi - mark >= 512 or hi == stop:
            out.flush()
            progress.write_text(json.dumps({"key": key, "count": hi}))
            mark = hi
            print(
                f"{name}: {hi}/{n} views ({(hi - start) / max(time.monotonic() - tic, 0.01):.1f} views/s)",
                flush=True,
            )
    if stop == n:
        complete.write_text(json.dumps(key))
        progress.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    import pandas as pd

    p = argparse.ArgumentParser()
    p.add_argument("model", choices=NAMES)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--policy", choices=["float32", "mixed_bfloat16", "mixed_float16"])
    p.add_argument(
        "--engine", choices=["auto", "tensorflow", "openvino"], default="auto"
    )
    args = p.parse_args()
    extract(
        args.model,
        pd.read_csv(RESULTS / "manifest.csv").fillna(""),
        args.batch,
        args.policy,
        args.engine,
    )
