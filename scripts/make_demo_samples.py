"""Save a small set of test images (10 per class) so the deployed web demo can offer
the 'Random test image' button without shipping the whole dataset.

Run once from the project folder, after notebook 01 has created data/dhcd_cache.npz:
    python scripts/make_demo_samples.py
It writes webapp/demo_samples.npz (about 300 KB), which you commit to GitHub.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR  # noqa: E402

d = np.load(DATA_DIR / "dhcd_cache.npz")
X, y = d["Xte"], d["yte"]
rng = np.random.default_rng(42)
idx = np.concatenate([rng.choice(np.where(y == k)[0], 10, replace=False) for k in np.unique(y)])
out = ROOT / "webapp" / "demo_samples.npz"
np.savez_compressed(out, X=X[idx], y=y[idx])
print(f"saved {len(idx)} images -> {out} ({out.stat().st_size/1024:.0f} KB)")
