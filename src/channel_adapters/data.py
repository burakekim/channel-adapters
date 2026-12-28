"""Datasets as in-memory tensors.

Two datasets, both small enough to hold on the GPU as float tensors:

* Similar-but-Different (HF ``calebrob6/similar-but-different``): 12 Sentinel-2
  L2A bands, 32x32, 10 classes, fixed scene-disjoint split from ``splits.json``.
* EuroSAT (torchgeo, HF mirror ``torchgeo/eurosat``): 13 Sentinel-2 L1C bands,
  64x64, 10 classes, the train/val/test split used by torchgeo.

The first call decodes the raw files once and caches ``uint16`` arrays under
``$CHADAPT_DATA`` (default ``~/.cache/channel-adapters``). Later calls load
the cache.
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DATA_ROOT = Path(os.environ.get("CHADAPT_DATA", Path.home() / ".cache" / "channel-adapters"))

SBD_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
EUROSAT_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B8A")
RGB_NAMES = ("B04", "B03", "B02")  # red, green, blue
# Digital number of zero reflectance. Similar-but-Different is L2A from processing baseline 04.00 on,
# which adds 1000 (its lowest values sit just above 1000 in every band); EuroSAT (L1C) and m-so2sat do not.
DN_OFFSET = {"sbd": 1000.0, "eurosat": 0.0, "so2sat": 0.0, "so2sat-lcz": 0.0, "dl4gam": 0.0}

SBD_CLASSES = (
    "Bare_sparse_veg", "Built-up", "Cropland", "Grassland", "Herbaceous_wetland",
    "Mangroves", "Moss_and_lichen", "Permanent_water", "Shrubland", "Tree_cover",
)


@dataclass
class Split:
    x: torch.Tensor  # (N, C, H, W) uint16 on CPU
    y: torch.Tensor  # (N,) long


@dataclass
class Dataset:
    name: str
    bands: tuple[str, ...]
    classes: tuple[str, ...]
    train: Split
    val: Split
    test: Split

    @property
    def rgb_indices(self) -> list[int]:
        return [self.bands.index(b) for b in RGB_NAMES]

    @property
    def n_bands(self) -> int:
        return len(self.bands)


# ----------------------------------------------------------------------------
# Similar-but-Different
# ----------------------------------------------------------------------------
def _decode_tif(buf: bytes) -> np.ndarray:
    import rasterio
    from rasterio.io import MemoryFile

    with MemoryFile(io.BytesIO(buf).read()) as mem, mem.open() as src:
        return src.read()  # (12, 32, 32) uint16


def _build_sbd(cache: Path) -> None:
    import pandas as pd
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download("calebrob6/similar-but-different", repo_type="dataset"))
    splits = json.loads((local / "splits.json").read_text())
    class_to_idx = splits["class_to_idx"]
    pid_to_split = {}
    for split in ("train", "val", "test"):
        for cls, pids in splits[split].items():
            for pid in pids:
                pid_to_split[pid] = split
    out = {s: ([], []) for s in ("train", "val", "test")}
    for shard in sorted((local / "shards").glob("*.parquet")):
        df = pd.read_parquet(shard, columns=["patch_id", "wc_mode_label", "tif"])
        for pid, label, buf in zip(df.patch_id, df.wc_mode_label, df.tif):
            split = pid_to_split.get(pid)
            if split is None:
                continue
            out[split][0].append(_decode_tif(buf))
            out[split][1].append(class_to_idx[label])
    cache.mkdir(parents=True, exist_ok=True)
    for split, (xs, ys) in out.items():
        np.save(cache / f"{split}_x.npy", np.stack(xs).astype(np.uint16))
        np.save(cache / f"{split}_y.npy", np.asarray(ys, dtype=np.int64))
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    (cache / "classes.json").write_text(json.dumps(classes))


# ----------------------------------------------------------------------------
# EuroSAT (torchgeo)
# ----------------------------------------------------------------------------
def _build_eurosat(cache: Path) -> None:
    from torchgeo.datasets import EuroSAT

    root = DATA_ROOT / "eurosat_raw"
    cache.mkdir(parents=True, exist_ok=True)
    classes = None
    for split in ("train", "val", "test"):
        ds = EuroSAT(root=str(root), split=split, download=True, checksum=False)
        xs, ys = [], []
        for i in range(len(ds)):
            s = ds[i]
            xs.append(s["image"].numpy().astype(np.uint16))
            ys.append(int(s["label"]))
        np.save(cache / f"{split}_x.npy", np.stack(xs))
        np.save(cache / f"{split}_y.npy", np.asarray(ys, dtype=np.int64))
        classes = list(ds.classes)
    (cache / "classes.json").write_text(json.dumps(classes))


# ----------------------------------------------------------------------------
# So2Sat LCZ42 (GEO-Bench m-so2sat, Sentinel-2 bands only)
# ----------------------------------------------------------------------------
class _AnyObject:
    """Stands in for geobench's classes when unpickling a sample's metadata."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})


def _so2sat_label(attrs) -> int:
    import pickle

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            return _AnyObject if module.startswith("geobench") else super().find_class(module, name)

    raw = attrs["pickle"]
    raw = raw if isinstance(raw, bytes) else raw.encode("latin1")
    if raw[:2] in (b'b"', b"b'"):  # geobench stores repr(bytes) as a string
        import ast
        raw = ast.literal_eval(raw.decode("latin1"))
    return int(Unpickler(io.BytesIO(raw)).load()["label"])


def _build_so2sat(cache: Path) -> None:
    import h5py
    from huggingface_hub import hf_hub_download
    import zipfile

    raw = DATA_ROOT / "so2sat_raw"
    folder = raw / "classification_v1.0" / "m-so2sat"
    if not (folder / "default_partition.json").exists():
        z = hf_hub_download("recursix/geo-bench-1.0", "classification_v1.0/m-so2sat.zip",
                            repo_type="dataset", local_dir=raw)
        with zipfile.ZipFile(z) as f:
            f.extractall(raw / "classification_v1.0")
    partition = json.loads((folder / "default_partition.json").read_text())
    keys = [_SO2SAT_KEYS[b] for b in SO2SAT_BANDS]
    cache.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train"), ("val", "valid"), ("test", "test")):
        xs, ys = [], []
        for sid in partition[name]:
            with h5py.File(folder / f"{sid}.hdf5", "r") as f:
                # reflectance in [0, ~2] -> digital numbers x 10000, as in the other Sentinel-2 datasets
                x = np.stack([f[k][()] for k in keys])
                xs.append(np.clip(np.round(x * 10000), 0, 65535).astype(np.uint16))
                ys.append(_so2sat_label(f.attrs))
        np.save(cache / f"{split}_x.npy", np.stack(xs))
        np.save(cache / f"{split}_y.npy", np.asarray(ys, dtype=np.int64))
    (cache / "classes.json").write_text(json.dumps(list(SO2SAT_CLASSES)))


SO2SAT_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
_SO2SAT_KEYS = {
    "B02": "02 - Blue", "B03": "03 - Green", "B04": "04 - Red", "B05": "05 - Vegetation Red Edge",
    "B06": "06 - Vegetation Red Edge", "B07": "07 - Vegetation Red Edge", "B08": "08 - NIR",
    "B8A": "08A - Vegetation Red Edge", "B11": "11 - SWIR", "B12": "12 - SWIR",
}
SO2SAT_CLASSES = (
    "Compact high rise", "Compact mid rise", "Compact low rise", "Open high rise", "Open mid rise",
    "Open low rise", "Lightweight low rise", "Large low rise", "Sparsely built", "Heavy industry",
    "Dense trees", "Scattered trees", "Bush, scrub", "Low plants", "Bare rock or paved",
    "Bare soil or sand", "Water",
)


# ----------------------------------------------------------------------------
# So2Sat LCZ42, official splits (Hugging Face zhu-xlab/So2Sat-LCZ42, v4)
# ----------------------------------------------------------------------------
SO2SAT_FULL_N = {"train": 50_000, "val": 5_000, "pool": 150_000}


def _stratified(y: np.ndarray, n: int, seed: int, exclude=None) -> np.ndarray:
    """Indices of a class-proportional sample of n from labels y (optionally excluding some indices)."""
    rng = np.random.default_rng(seed)
    allowed = np.ones(len(y), bool)
    if exclude is not None:
        allowed[exclude] = False
    idx = []
    for c in np.unique(y):
        members = np.flatnonzero((y == c) & allowed)
        k = int(round(n * len(members) / allowed.sum()))
        idx.append(rng.choice(members, size=min(k, len(members)), replace=False))
    return np.sort(np.concatenate(idx))


def _read_sen2(h, idx) -> np.ndarray:
    out = []
    for i in range(0, len(idx), 4096):            # h5py needs increasing indices; read in blocks
        x = h["sen2"][idx[i:i + 4096]]            # (n, 32, 32, 10) reflectance, float64
        out.append(np.clip(np.round(x * 10000), 0, 65535).astype(np.uint16).transpose(0, 3, 1, 2))
    return np.concatenate(out)


def _build_so2sat_full(cache: Path) -> None:
    import h5py
    raw = DATA_ROOT / "so2sat_official" / "v4"
    cache.mkdir(parents=True, exist_ok=True)
    with h5py.File(raw / "testing.h5", "r") as h:          # official test: eastern halves of 10 held-out cities
        np.save(cache / "test_x.npy", _read_sen2(h, np.arange(len(h["label"]))))
        np.save(cache / "test_y.npy", h["label"][:].argmax(1).astype(np.int64))
    with h5py.File(raw / "validation.h5", "r") as h:       # official validation: western halves of the same cities
        y = h["label"][:].argmax(1)
        idx = _stratified(y, SO2SAT_FULL_N["val"], seed=0)
        np.save(cache / "val_x.npy", _read_sen2(h, idx))
        np.save(cache / "val_y.npy", y[idx].astype(np.int64))
    with h5py.File(raw / "training.h5", "r") as h:         # 42 training cities
        y = h["label"][:].argmax(1)
        idx = _stratified(y, SO2SAT_FULL_N["train"], seed=0)
        np.save(cache / "train_x.npy", _read_sen2(h, idx))
        np.save(cache / "train_y.npy", y[idx].astype(np.int64))
        pool = np.sort(np.random.default_rng(1).choice(np.setdiff1d(np.arange(len(y)), idx), SO2SAT_FULL_N["pool"],
                                                       replace=False))
        np.save(cache / "pool_x.npy", _read_sen2(h, pool))      # unlabeled pool for the label-free phase
    (cache / "classes.json").write_text(json.dumps(list(SO2SAT_CLASSES)))


# ----------------------------------------------------------------------------
# DL4GAM Alps (glacier segmentation; Hugging Face dcodrut/dl4gam_alps, small version, split 1)
# ----------------------------------------------------------------------------
DL4GAM_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")


def _build_dl4gam(cache: Path) -> None:
    """Patches of 256 x 256 px at 10 m, averaged 2 x 2 to 128 x 128 (20 m); the glacier mask is 1 where at least
    half of the 2 x 2 block is glacier. Masks are stored as the labels (N, 128, 128)."""
    import csv
    import xarray as xr
    raw = DATA_ROOT / "dl4gam_raw" / "data"
    split_of = {r["entry_id"]: r["split_1"] for r in csv.DictReader(open(raw / "map_all_splits_all_folds.csv"))}
    names = {"fold_train": "train", "fold_valid": "val", "fold_test": "test"}
    out = {k: ([], []) for k in names.values()}
    for f in sorted((raw / "patches").glob("*/*.nc")):
        split = names[split_of[f.parent.name]]
        with xr.open_dataset(f, decode_coords="all", mask_and_scale=True) as nc:
            img = nc.band_data.values[:13].astype(np.float32)                    # B1..B12 incl. B8A and B10
            mask = (~np.isnan(nc.mask_all_g_id.values)).astype(np.float32)
        img = np.nan_to_num(img, nan=0.0)
        img = img.reshape(13, 128, 2, 128, 2).mean((2, 4))
        mask = mask.reshape(128, 2, 128, 2).mean((1, 3)) >= 0.5
        out[split][0].append(np.clip(np.round(img), 0, 65535).astype(np.uint16))
        out[split][1].append(mask.astype(np.int64))
    cache.mkdir(parents=True, exist_ok=True)
    for split, (xs, ys) in out.items():
        np.save(cache / f"{split}_x.npy", np.stack(xs))
        np.save(cache / f"{split}_y.npy", np.stack(ys))
    (cache / "classes.json").write_text(json.dumps(["background", "glacier"]))


# ----------------------------------------------------------------------------
# public
# ----------------------------------------------------------------------------
_BUILDERS = {"sbd": (_build_sbd, SBD_BANDS), "eurosat": (_build_eurosat, EUROSAT_BANDS),
             "so2sat": (_build_so2sat, SO2SAT_BANDS), "so2sat-lcz": (_build_so2sat_full, SO2SAT_BANDS),
             "dl4gam": (_build_dl4gam, DL4GAM_BANDS)}


def load_dataset(name: str) -> Dataset:
    builder, bands = _BUILDERS[name]
    cache = DATA_ROOT / name
    if not (cache / "test_y.npy").exists():
        builder(cache)
    classes = tuple(json.loads((cache / "classes.json").read_text()))
    splits = {}
    for split in ("train", "val", "test"):
        x = torch.from_numpy(np.load(cache / f"{split}_x.npy").astype(np.int32))  # uint16 -> int32 for torch
        y = torch.from_numpy(np.load(cache / f"{split}_y.npy"))
        splits[split] = Split(x, y)
    return Dataset(name, bands, classes, **splits)


def band_stats(split: Split) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-band mean and std of the raw digital numbers."""
    x = split.x.float()
    return x.mean(dim=(0, 2, 3)), x.std(dim=(0, 2, 3))


def subsample(split: Split, fraction: float, seed: int) -> Split:
    """A stratified subset of ``fraction`` of the split (at least one per class)."""
    if fraction >= 1.0:
        return split
    g = torch.Generator().manual_seed(seed)
    keep = []
    for c in split.y.unique():
        idx = (split.y == c).nonzero().flatten()
        n = max(1, int(round(len(idx) * fraction)))
        keep.append(idx[torch.randperm(len(idx), generator=g)[:n]])
    keep = torch.cat(keep)
    return Split(split.x[keep], split.y[keep])


def band_order(bands: tuple[str, ...], key: str) -> list[int]:
    """One band order (or subset) by name: the keys of ``band_orders``, ``random-<k>`` for any k
    (the same permutation ``band_orders`` gives for k = 0, 1), ``rgbnir`` (B02, B03, B04, B08 in
    their native order, a subset) or ``rgbnir-c`` (B04, B03, B02, B08: red, green, blue, NIR, the order of
    Caleb's report; under timm's tiling the R, G, B kernels then land on red, green and blue, whereas with
    ``rgbnir`` the R kernel lands on blue and the B kernel on red)."""
    if key == "rgbnir":
        return sorted(bands.index(b) for b in ("B02", "B03", "B04", "B08"))
    if key == "rgbnir-c":
        return [bands.index(b) for b in ("B04", "B03", "B02", "B08")]
    if key.startswith("random-"):
        g = torch.Generator().manual_seed(1000 + int(key.split("-")[1]))
        return torch.randperm(len(bands), generator=g).tolist()
    return band_orders(bands)[key]


# band orders used by the permutation experiment (E0)
def band_orders(bands: tuple[str, ...], seeds: tuple[int, ...] = (0, 1)) -> dict[str, list[int]]:
    n = len(bands)
    rgb = [bands.index(b) for b in RGB_NAMES]
    rest = [i for i in range(n) if i not in rgb]
    orders = {
        "native": list(range(n)),
        "rgb-first": rgb + rest,
        "reversed": list(range(n))[::-1],
    }
    for s in seeds:
        g = torch.Generator().manual_seed(1000 + s)
        orders[f"random-{s}"] = torch.randperm(n, generator=g).tolist()
    return orders
