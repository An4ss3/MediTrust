"""Display names of the nine PathMNIST classes, in the official class order of ``src.data.CLASS_NAMES``."""

from __future__ import annotations

from src.data import CLASS_NAMES

_DISPLAY = {   # official name -> (short label, full label)
    "adipose": ("Adipose", "Adipose tissue"),
    "background": ("Background", "Background"),
    "debris": ("Debris", "Debris"),
    "lymphocytes": ("Lymphocytes", "Lymphocytes"),
    "mucus": ("Mucus", "Mucus"),
    "smooth muscle": ("Smooth muscle", "Smooth muscle"),
    "normal colon mucosa": ("Normal mucosa", "Normal colon mucosa"),
    "cancer-associated stroma": ("Stroma", "Cancer-associated stroma"),
    "colorectal adenocarcinoma epithelium": ("Tumor", "Colorectal adenocarcinoma epithelium"),
}
assert set(_DISPLAY) == set(CLASS_NAMES), "class names differ from src.data.CLASS_NAMES"

SHORT = [_DISPLAY[c][0] for c in CLASS_NAMES]
FULL = [_DISPLAY[c][1] for c in CLASS_NAMES]
N_CLASSES = len(CLASS_NAMES)
