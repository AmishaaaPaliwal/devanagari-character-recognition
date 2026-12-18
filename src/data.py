"""Dataset download, caching, stratified splitting, subsets and preprocessing."""
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, DATASET_URL, NUM_CLASSES, folder_to_label


# =====================================================================
# 1. Download + extract
# =====================================================================
def _find_split_dirs(root: Path):
    """Return (train_dir, test_dir) anywhere under root, or (None, None)."""
    train = test = None
    for p in root.rglob("*"):
        if p.is_dir() and p.name.lower() == "train" and train is None:
            if any(c.is_dir() for c in p.iterdir()):
                train = p
        if p.is_dir() and p.name.lower() == "test" and test is None:
            if any(c.is_dir() for c in p.iterdir()):
                test = p
    return train, test


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def download_dhcd(data_dir: Path = DATA_DIR):
    """Download and unzip the UCI Devanagari dataset (about 50 MB), once.

    If the download fails (no internet, SSL certificate issue on macOS),
    download the zip in your browser from the UCI page and unzip it into
    the project's data/ folder, then run this again.
    """
    data_dir = Path(data_dir)
    train, test = _find_split_dirs(data_dir)
    if train and test:
        print(f"Dataset found: {train.parent}")
        return train, test

    zip_path = data_dir / "dhcd.zip"
    if not zip_path.exists():
        print("Downloading DHCD from UCI (~50 MB) ...")
        req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=_ssl_context()) as r, open(zip_path, "wb") as f:
            f.write(r.read())
    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    # Some mirrors wrap the dataset in a second zip.
    for inner in data_dir.rglob("*.zip"):
        if inner != zip_path:
            with zipfile.ZipFile(inner) as z:
                z.extractall(inner.parent)
    train, test = _find_split_dirs(data_dir)
    if not (train and test):
        raise RuntimeError("Could not find Train/ and Test/ folders after extraction.")
    print(f"Dataset ready: {train.parent}")
    return train, test


# =====================================================================
# 2. Load PNGs once -> cached .npz (uint8)
# =====================================================================
def _load_folder(split_dir: Path):
    xs, ys = [], []
    class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()],
                        key=lambda d: folder_to_label(d.name))
    for d in class_dirs:
        label = folder_to_label(d.name)
        for f in sorted(d.glob("*.png")):
            xs.append(np.array(Image.open(f).convert("L"), dtype=np.uint8))
            ys.append(label)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def load_dhcd(data_dir: Path = DATA_DIR):
    """Return (X_train_full, y_train_full, X_test, y_test) as uint8 arrays (N, 32, 32)."""
    cache = Path(data_dir) / "dhcd_cache.npz"
    if cache.exists():
        d = np.load(cache)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    train_dir, test_dir = download_dhcd(data_dir)
    print("Reading PNG files (first time only, ~1 minute) ...")
    Xtr, ytr = _load_folder(train_dir)
    Xte, yte = _load_folder(test_dir)
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    print(f"Cached to {cache}")
    return Xtr, ytr, Xte, yte


# =====================================================================
# 3. Sampling: stratified split and stratified / random subsets
# =====================================================================
def stratified_split(X, y, val_fraction=0.1, seed=42):
    """Split the official training set into train/val keeping class proportions equal."""
    return train_test_split(X, y, test_size=val_fraction, stratify=y, random_state=seed)


def stratified_subset(X, y, per_class, seed=0):
    """Take exactly `per_class` examples of every class."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(NUM_CLASSES):
        cls_idx = np.flatnonzero(y == c)
        idx.append(rng.choice(cls_idx, size=min(per_class, len(cls_idx)), replace=False))
    idx = rng.permutation(np.concatenate(idx))
    return X[idx], y[idx]


def get_standard_split(quick=False, val_fraction=0.1, seed=42):
    """The ONE split every notebook uses:
    official Train -> stratified 90% train / 10% validation; official Test kept untouched.
    quick=True shrinks everything to a few images per class (only for a fast smoke test)."""
    Xtr_full, ytr_full, Xte, yte = load_dhcd()
    Xtr, Xval, ytr, yval = stratified_split(Xtr_full, ytr_full, val_fraction, seed)
    if quick:
        Xtr, ytr = stratified_subset(Xtr, ytr, 20, seed)
        Xval, yval = stratified_subset(Xval, yval, 5, seed)
        Xte, yte = stratified_subset(Xte, yte, 5, seed)
    return Xtr, ytr, Xval, yval, Xte, yte


def random_subset(X, y, n_total, seed=0):
    """Take n_total examples uniformly at random (classes may end up unequal)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=n_total, replace=False)
    return X[idx], y[idx]


# =====================================================================
# 4. Preprocessing
# =====================================================================
@dataclass
class Preprocessor:
    """How raw uint8 pixels are turned into network inputs.

    mode = 'raw'          -> x in [0, 255]
           'unit'         -> x / 255 in [0, 1]
           'standardize'  -> (x/255 - mean) / std, mean & std from TRAINING data only
    """
    mode: str = "standardize"
    mean: float = 0.0
    std: float = 1.0

    @classmethod
    def fit(cls, X_train_uint8, mode="standardize"):
        x = X_train_uint8.astype(np.float32) / 255.0
        return cls(mode=mode, mean=float(x.mean()), std=float(x.std()))

    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = x_uint8.float()
        if self.mode == "raw":
            return x
        x = x / 255.0
        if self.mode == "unit":
            return x
        return (x - self.mean) / self.std

    def numpy(self, X_uint8):
        """Same transform for numpy arrays (used by the classic ML models)."""
        return self(torch.from_numpy(X_uint8)).numpy()


# =====================================================================
# 5. Bundles kept on the training device (no DataLoader needed)
# =====================================================================
@dataclass
class Split:
    X: torch.Tensor  # uint8, (N, 32, 32)
    y: torch.Tensor  # int64, (N,)

    def __len__(self):
        return len(self.y)


@dataclass
class DataBundle:
    train: Split
    val: Split
    test: Split
    pre: Preprocessor


def make_bundle(Xtr, ytr, Xval, yval, Xte, yte, device, mode="standardize", pre=None):
    pre = pre or Preprocessor.fit(Xtr, mode=mode)

    def to_split(X, y):
        return Split(torch.from_numpy(X).to(device), torch.from_numpy(y).to(device))

    return DataBundle(to_split(Xtr, ytr), to_split(Xval, yval), to_split(Xte, yte), pre)


# =====================================================================
# 6. Data augmentation (Prince Ch 9) - small random rotation, scale, shift.
#    No flips: a mirrored character is a different (or invalid) character.
# =====================================================================
def augment_batch(x: torch.Tensor, max_rot_deg=10.0, scale=(0.9, 1.1), max_shift=0.08):
    """x: float tensor (B, 1, H, W). A different random affine warp per image."""
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * max_rot_deg * np.pi / 180
    s = torch.empty(B, device=dev).uniform_(*scale)
    tx = (torch.rand(B, device=dev) * 2 - 1) * max_shift
    ty = (torch.rand(B, device=dev) * 2 - 1) * max_shift
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([cos, -sin, tx], 1),
                         torch.stack([sin, cos, ty], 1)], 1)
    grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
    # padding with the image's own border value keeps the background colour
    return torch.nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)


def background_is_dark(X_uint8) -> bool:
    """True if characters are bright strokes on a dark background (needed by the web UI)."""
    return float(X_uint8.mean()) < 127.5
