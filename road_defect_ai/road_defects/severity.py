from __future__ import annotations
import cv2
import numpy as np
from skimage.morphology import skeletonize
from .config import SEVERITY_LEVELS, SeverityConfig

CRACK_KEYWORDS = ("crack", "longitudinal", "transverse", "alligator", "fissure")


def is_crack_class(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in CRACK_KEYWORDS)


def has_severity(name: str) -> bool:
    return is_crack_class(name) or name.casefold() == "pothole"


def polygon_to_mask(polygon, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def _band(value: float, bands) -> int:
    lo, hi = bands
    return 0 if value < lo else (1 if value < hi else 2)


def assess(defect_type: str, mask: np.ndarray | None, cfg: SeverityConfig | None = None,
           meters_per_pixel: float | None = None) -> dict:
    """Image-based severity estimate from a binary mask.

    NOT a depth or engineering measurement. Pothole: area band. Crack: the
    higher of a length band and a mean-width band. Crack length is the
    skeleton pixel count (approximate; slightly under-counts diagonal runs).
    """
    out = {"severity": None, "severity_score": None, "area_px": 0, "area_ratio": 0.0,
           "length_px": None, "mean_width_px": None, "basis": None}
    if mask is None:
        return out
    rated = has_severity(defect_type)
    h, w = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    area_px = len(ys)
    if not area_px:
        if rated:
            out.update(severity="low", severity_score=0, basis="empty mask")
        return out
    area_ratio = area_px / float(h * w)
    out.update(area_px=area_px, area_ratio=area_ratio)
    if meters_per_pixel:
        out["area_m2"] = area_px * meters_per_pixel ** 2
    if not rated:
        return out

    cfg = cfg or SeverityConfig()
    if is_crack_class(defect_type):
        diag = float(np.hypot(h, w))
        crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(bool)
        length_px = float(max(skeletonize(crop).sum(), 1))
        width_px = area_px / length_px
        score = max(_band(length_px / diag, cfg.crack_length_bands),
                    _band(width_px / diag, cfg.crack_width_bands))
        out.update(length_px=length_px, mean_width_px=width_px,
                   basis="crack: max(length band, width band)")
        if meters_per_pixel:
            out["length_m"] = length_px * meters_per_pixel
    else:
        score = _band(area_ratio, cfg.pothole_area_bands)
        out["basis"] = "pothole: image-area band"
    out["severity_score"] = int(score)
    out["severity"] = SEVERITY_LEVELS[score]
    return out
