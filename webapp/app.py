"""Web UI for the Devanagari character recogniser.

Run from the project folder (with the .venv active):
    python webapp/app.py
then open http://127.0.0.1:5050 in your browser.
"""
import base64
import io
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR  # noqa: E402
from src.train import load_for_web  # noqa: E402

app = Flask(__name__)

# ------------------------------------------------------------------ model
model, pre, meta = load_for_web("best_model", device="cpu")
GLYPHS, ROMAN = meta["class_glyphs"], meta["class_roman"]
DARK_BG = meta.get("dark_background", True)
# The notebook's threshold (95th percentile of test-set entropy) is very strict because the
# ResNet is ~99.6% accurate on scanned test images. Mouse/trackpad drawings differ from the
# training data (distribution shift), so the web UI uses at least 0.7 nats.
THRESH = max(meta["metrics"].get("reject_entropy_threshold", 0.7), 0.7)
MAX_ENTROPY = math.log(len(GLYPHS))
print(f"Loaded {meta['metrics'].get('model', meta['arch'])} "
      f"(test accuracy {meta['metrics'].get('test_accuracy', float('nan')):.4f})")

# test images for the "random test image" button (optional)
_test = None


def test_set():
    global _test
    if _test is None:
        cache = DATA_DIR / "dhcd_cache.npz"
        if cache.exists():
            d = np.load(cache)
            _test = (d["Xte"], d["yte"])
        else:
            _test = (None, None)
    return _test


# ------------------------------------------------------------------ preprocessing
def to_dhcd_format(gray: np.ndarray):
    """Turn any drawing/photo into a DHCD-style 32x32 image:
    bright strokes on dark background, cropped to the ink, centred in 28x28 with 2 px padding."""
    a = gray.astype(np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean()
    if border > 127:                       # dark ink on light paper -> invert
        a = 255.0 - a
    a = np.clip(a - np.percentile(a, 5), 0, None)   # remove a grey background level
    if a.max() < 30:
        return None                        # nothing drawn
    a = a * (255.0 / a.max())
    ys, xs = np.nonzero(a > 60)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = a[y0:y1, x0:x1]
    h, w = crop.shape
    side = int(max(h, w) * 1.05) + 2       # square canvas, keep aspect ratio
    sq = np.zeros((side, side), np.float32)
    oy, ox = (side - h) // 2, (side - w) // 2
    sq[oy:oy + h, ox:ox + w] = crop
    small = Image.fromarray(sq.astype(np.uint8)).resize((28, 28), Image.LANCZOS)
    out = np.zeros((32, 32), np.uint8)
    out[2:30, 2:30] = np.asarray(small)
    if not DARK_BG:
        out = 255 - out
    return out


def png_data_url(img32: np.ndarray, scale=6) -> str:
    im = Image.fromarray(img32).resize((32 * scale, 32 * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@torch.no_grad()
def classify(img32: np.ndarray, k=5):
    x = pre(torch.from_numpy(img32)[None]).unsqueeze(1)    # (1, 1, 32, 32)
    p = F.softmax(model(x), 1)[0].numpy()
    H = float(-(p * np.log(p + 1e-12)).sum())
    top = np.argsort(p)[::-1][:k]
    return dict(
        top=[dict(glyph=GLYPHS[i], roman=ROMAN[i], prob=float(p[i])) for i in top],
        entropy=H, max_entropy=MAX_ENTROPY, threshold=THRESH, uncertain=H > THRESH,
        model_input=png_data_url(img32),
    )


def decode_image(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw))
    if im.mode in ("RGBA", "LA"):           # transparent background -> black
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA"))
    return np.asarray(im.convert("L"))


# ------------------------------------------------------------------ routes
@app.route("/")
def index():
    m = meta["metrics"]
    return render_template("index.html", model_name=m.get("model", meta["arch"]),
                           test_acc=m.get("test_accuracy"), glyphs=list(zip(GLYPHS, ROMAN)),
                           has_test=test_set()[0] is not None)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        gray = decode_image(request.json["image"])
    except Exception:
        return jsonify(error="Could not read that image."), 400
    img32 = to_dhcd_format(gray)
    if img32 is None:
        return jsonify(error="Nothing to recognise yet: draw a character first."), 400
    return jsonify(classify(img32))


@app.route("/sample")
def sample():
    X, y = test_set()
    if X is None:
        return jsonify(error="Test data not found (run notebook 01 first)."), 404
    i = int(np.random.randint(len(y)))
    res = classify(X[i])
    res.update(true_glyph=GLYPHS[y[i]], true_roman=ROMAN[y[i]], index=i)
    return jsonify(res)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
