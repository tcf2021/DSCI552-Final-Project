"""Course image manifest, leakage checks, deterministic split and training views."""

from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, zlib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS, CACHE = ROOT / "data", ROOT / "results", ROOT / ".cache"
CLASSES = ("buildings", "desert", "forest", "glacier", "mountain", "sea", "street")
SEED = 552
SIDE = 224
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def unpack():
    """Extract repository data shards with their original relative names, if necessary."""
    shards = sorted((DATA / "shards").glob("*.zip"))
    index = pd.read_csv(DATA / "shards.csv").set_index("archive")
    missing = set(index.index) - {p.name for p in shards}
    if missing:
        raise FileNotFoundError(
            "Missing course archives: " + ", ".join(sorted(missing))
        )
    for part in shards:
        if part.name not in index.index:
            raise ValueError(f"Unexpected archive: {part.name}")
        with part.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != index.at[part.name, "sha256"]
            ):
                raise ValueError(f"Archive checksum mismatch: {part.name}")
        with ZipFile(part) as archive:
            for member in archive.infolist():
                p = Path(member.filename)
                if (
                    len(p.parts) != 3
                    or p.parts[0] not in {"seg_train", "seg_test"}
                    or p.parts[1] not in CLASSES
                    or p.name.startswith(".")
                    or p.suffix.lower() not in IMAGE_TYPES
                ):
                    raise ValueError(
                        f"Unexpected data entry in {part.name}: {member.filename}"
                    )
                f = DATA / p
                if (
                    not f.is_file()
                    or f.stat().st_size != member.file_size
                    or zlib.crc32(f.read_bytes()) != member.CRC
                ):
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(archive.read(member))


def manifest():
    unpack()
    paths = sorted(
        p
        for split in ("seg_train", "seg_test")
        for c in CLASSES
        for p in (DATA / split / c).glob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_TYPES
    )

    def inspect(path):
        with Image.open(path) as im:
            width, height = im.size
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        source, label, _ = path.relative_to(DATA).parts
        return (
            path.relative_to(DATA).as_posix(),
            source,
            label,
            CLASSES.index(label),
            width,
            height,
            digest,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(inspect, paths))
    d = pd.DataFrame(
        rows,
        columns=["path", "source", "label", "class_id", "width", "height", "sha256"],
    )
    if d.empty or (d.groupby(["source", "label"]).size().shape[0] != 14):
        raise ValueError(
            "Both course splits must contain the seven class folders under data/."
        )
    train = d.source.eq("seg_train")
    test = ~train
    d["split"] = ""
    d["exclusion"] = ""
    d.loc[test, "split"] = "test"
    d.loc[train & d.sha256.isin(set(d.loc[test, "sha256"])), "exclusion"] = (
        "duplicate of official test image"
    )
    remaining = train & d.exclusion.eq("")
    conflicts = d[remaining].groupby("sha256").label.nunique()
    d.loc[remaining & d.sha256.isin(conflicts[conflicts > 1].index), "exclusion"] = (
        "conflicting training labels"
    )
    remaining = train & d.exclusion.eq("")
    dup = d[remaining].duplicated("sha256", keep="first")
    d.loc[dup.index[dup], "exclusion"] = "duplicate training image"
    eligible = train & d.exclusion.eq("")
    d.loc[eligible, "split"] = "train"
    rng = np.random.default_rng(SEED)
    for label in CLASSES:
        ids = d.index[eligible & d.label.eq(label)].to_numpy()
        val = rng.choice(ids, size=int(np.floor(0.2 * len(ids) + 0.5)), replace=False)
        d.loc[val, "split"] = "validation"
    d.loc[d.exclusion.ne(""), "split"] = "excluded"
    used = d[d.split != "excluded"]
    split_hash = {s: set(g.sha256) for s, g in used.groupby("split")}
    assert not (
        split_hash["train"] & split_hash["validation"]
        or split_hash["train"] & split_hash["test"]
        or split_hash["validation"] & split_hash["test"]
    )
    RESULTS.mkdir(exist_ok=True)
    d.to_csv(RESULTS / "manifest.csv", index=False)
    return d


def image_frame(d):
    return pd.concat(
        [d[d.split == s] for s in ("train", "validation", "test")], ignore_index=True
    )


def view(path, augmented=False, side=SIDE):
    with Image.open(DATA / path) as f:
        im = ImageOps.exif_transpose(f).convert("RGB")
    if augmented:
        # A deterministic but independent draw for each training filename.
        seed = int.from_bytes(
            hashlib.sha256(f"{SEED}:{path}".encode()).digest()[:8], "little"
        )
        rng = np.random.default_rng(seed)
        w, h = im.size
        frac = rng.uniform(0.86, 0.99)
        cw, ch = max(1, round(w * frac)), max(1, round(h * frac))
        l = int(rng.integers(w - cw + 1))
        t = int(rng.integers(h - ch + 1))
        im = im.crop((l, t, l + cw, t + ch))
        if rng.random() < 0.5:
            im = ImageOps.mirror(im)
        im = im.resize((side, side), Image.Resampling.BILINEAR)
        angle = np.deg2rad(rng.uniform(-12, 12))
        zoom = rng.uniform(0.9, 1.15)
        tx, ty = rng.uniform(-0.07, 0.07, 2) * side
        a, b = np.cos(angle) / zoom, np.sin(angle) / zoom
        mid = (side - 1) / 2
        coeff = (
            a,
            b,
            mid - a * (mid + tx) - b * (mid + ty),
            -b,
            a,
            mid + b * (mid + tx) - a * (mid + ty),
        )
        fill = im.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
        im = im.transform(
            im.size,
            Image.Transform.AFFINE,
            coeff,
            Image.Resampling.BILINEAR,
            fillcolor=fill,
        )
        im = ImageEnhance.Contrast(im).enhance(float(rng.uniform(0.8, 1.2)))
    else:
        im = im.resize((side, side), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def pixel_cache(d):
    """One clean view per retained row, plus one fixed augmented view per training row."""
    CACHE.mkdir(exist_ok=True)
    keep = image_frame(d)
    tr = keep[keep.split == "train"]
    items = [(p, False) for p in keep.path] + [(p, True) for p in tr.path]
    sig = hashlib.sha256(
        (f"v1-{SEED}-{SIDE}" + "".join(keep.path + keep.sha256 + keep.split)).encode()
    ).hexdigest()
    filename = CACHE / "pixels.npy"
    signature = CACHE / "pixels.json"
    if not (
        filename.exists()
        and signature.exists()
        and json.loads(signature.read_text()) == sig
    ):
        out = np.lib.format.open_memmap(
            filename, mode="w+", dtype="uint8", shape=(len(items), SIDE, SIDE, 3)
        )
        with ThreadPoolExecutor(max_workers=6) as ex:
            for start in range(0, len(items), 96):
                batch = items[start : start + 96]
                out[start : start + len(batch)] = list(
                    ex.map(lambda x: view(*x), batch)
                )
        out.flush()
        del out
        signature.write_text(json.dumps(sig))
    return filename, sig


if __name__ == "__main__":
    d = manifest()
    print(d.groupby(["source", "split"]).size(), flush=True)
    pixel_cache(d)
