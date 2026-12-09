"""Run from the repository root with python -m src.run [--retrain]."""

import argparse, os, subprocess, sys
from .data import ROOT, RESULTS, manifest, pixel_cache
from .report import NAMES, build_results, comparison_text


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--retrain", action="store_true", help="refit even if saved results exist"
    )
    p.add_argument("--feature-batch", type=int, default=32)
    p.add_argument("--policy", choices=["float32", "mixed_bfloat16", "mixed_float16"])
    p.add_argument("--engine", choices=["auto", "tensorflow"], default="auto")
    a = p.parse_args()
    if a.feature_batch < 1:
        p.error("--feature-batch must be positive")
    env = os.environ.copy()
    for key, val in {
        "TF_CPP_MIN_LOG_LEVEL": "2",
        "OMP_NUM_THREADS": "8",
        "TF_NUM_INTRAOP_THREADS": "8",
        "TF_NUM_INTEROP_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }.items():
        env.setdefault(key, val)
    d = manifest()
    for m in NAMES:
        if not a.retrain and (RESULTS / m / "fit.json").exists():
            continue
        pixel_cache(d)
        args = [
            sys.executable,
            "-m",
            "src.features",
            m,
            "--batch",
            str(a.feature_batch),
            "--engine",
            a.engine,
        ]
        if a.policy:
            args.extend(["--policy", a.policy])
        subprocess.run(args, cwd=ROOT, env=env, check=True)
        subprocess.run(
            [sys.executable, "-m", "src.train", m], cwd=ROOT, env=env, check=True
        )
    print(comparison_text(build_results()))


if __name__ == "__main__":
    main()
