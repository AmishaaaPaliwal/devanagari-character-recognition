"""Paths, class names, device selection and seeding."""
import os
import random
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DHCD_DIR", ROOT / "data"))
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = ROOT / "models"
for _d in (DATA_DIR, RESULTS_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/389/"
    "devanagari+handwritten+character+dataset.zip"
)

# ---------------------------------------------------------------- classes
# Label order used everywhere: character_1 ... character_36, then digit_0 ... digit_9.
CONSONANT_GLYPHS = [
    "क", "ख", "ग", "घ", "ङ", "च", "छ", "ज", "झ", "ञ",
    "ट", "ठ", "ड", "ढ", "ण", "त", "थ", "द", "ध", "न",
    "प", "फ", "ब", "भ", "म", "य", "र", "ल", "व", "श",
    "ष", "स", "ह", "क्ष", "त्र", "ज्ञ",
]
CONSONANT_ROMAN = [
    "ka", "kha", "ga", "gha", "nga", "cha", "chha", "ja", "jha", "nya",
    "Ta", "Tha", "Da", "Dha", "Na", "ta", "tha", "da", "dha", "na",
    "pa", "pha", "ba", "bha", "ma", "ya", "ra", "la", "va", "sha",
    "Sha", "sa", "ha", "ksha", "tra", "gya",
]
DIGIT_GLYPHS = ["०", "१", "२", "३", "४", "५", "६", "७", "८", "९"]

CLASS_GLYPHS = CONSONANT_GLYPHS + DIGIT_GLYPHS
CLASS_ROMAN = CONSONANT_ROMAN + [f"digit {d}" for d in range(10)]
NUM_CLASSES = len(CLASS_GLYPHS)  # 46


def folder_to_label(folder_name: str) -> int:
    """'character_12_thaa' -> 11, 'digit_3' -> 39."""
    parts = folder_name.split("_")
    if parts[0] == "character":
        return int(parts[1]) - 1
    if parts[0] == "digit":
        return 36 + int(parts[1])
    raise ValueError(f"Unknown class folder: {folder_name}")


# ---------------------------------------------------------------- device / seeds
def get_device() -> torch.device:
    """Apple-silicon GPU (MPS) if available, else CUDA, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
