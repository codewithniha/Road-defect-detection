from __future__ import annotations
import cv2
import numpy as np
from .config import CLASS_BGR, SEVERITY_BGR, UNRATED_BGR, SeverityConfig
from .severity import assess, polygon_to_mask


def analyze_frame(detector, image_bgr, cfg: SeverityConfig | None = None,
                  meters_per_pixel: float | None = None) -> list[dict]:
    h, w = image_bgr.shape[:2]
    results = []
    for d in detector.predict(image_bgr):
        mask = polygon_to_mask(d.polygon, h, w) if len(d.polygon) >= 3 else None
        sev = assess(d.defect_type, mask, cfg, meters_per_pixel)
        results.append({"defect_type": d.defect_type, "confidence": d.confidence,
                        "bbox": d.bbox, "polygon": d.polygon, **sev})
    return results


def draw(image_bgr, results: list[dict]):
    overlay = image_bgr.copy()
    annotations = []
    for r in results:
        col = SEVERITY_BGR.get(r["severity"], CLASS_BGR.get(r["defect_type"], UNRATED_BGR))
        pts = np.round(np.asarray(r["polygon"])).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(overlay, [pts], col)
        annotations.append((r, pts, col))
    out = cv2.addWeighted(overlay, 0.4, image_bgr, 0.6, 0)
    for r, pts, col in annotations:
        if len(pts) >= 3:
            cv2.polylines(out, [pts], True, col, 2)
        x1, y1, x2, y2 = (int(v) for v in r["bbox"])
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
        label_fields = [r["defect_type"]]
        if r["severity"] is not None:
            label_fields.append(r["severity"])
        label_fields.append(f'{r["confidence"]:.2f}')
        label = " | ".join(label_fields)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y0 = max(y1 - th - 6, 0)
        cv2.rectangle(out, (x1, y0), (x1 + tw + 4, y0 + th + 6), col, -1)
        cv2.putText(out, label, (x1 + 2, y0 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out
