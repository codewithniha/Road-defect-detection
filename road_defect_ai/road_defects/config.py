from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
ANNOT_DIR = DATA_DIR / "annotated"
DB_PATH = DATA_DIR / "defects.db"
DEFAULT_WEIGHTS = ROOT / "weights" / "best.pt"

CLASS_NAMES = ("Crack", "Lane", "Pothole", "Speed_Breaker")
SEVERITY_LEVELS = ("low", "medium", "high")
CLASS_HEX = {"Lane": "#1479bd", "Speed_Breaker": "#7950b3"}
UNRATED_HEX = "#6e7a85"
# BGR colours for OpenCV drawing
SEVERITY_BGR = {"low": (80, 200, 80), "medium": (0, 165, 255), "high": (0, 0, 230)}
CLASS_BGR = {"Lane": (189, 121, 20), "Speed_Breaker": (179, 80, 121)}
UNRATED_BGR = (133, 122, 110)
# Hex colours for map markers
SEVERITY_HEX = {"low": "#2e9e44", "medium": "#f08c00", "high": "#d62828"}


@dataclass(frozen=True)
class SeverityConfig:
    """Image-based severity bands. These are STARTING VALUES, not validated
    engineering thresholds: calibrate them against human-labelled examples
    (see evaluate.py severity)."""
    # pothole: mask area / image area -> (low|medium boundary, medium|high boundary)
    pothole_area_bands: tuple = (0.005, 0.02)
    # crack: skeleton length / image diagonal
    crack_length_bands: tuple = (0.15, 0.40)
    # crack: mean width (area / length) / image diagonal
    crack_width_bands: tuple = (0.004, 0.010)
