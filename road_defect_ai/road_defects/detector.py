from __future__ import annotations
from dataclasses import dataclass

from .dataset import validate_class_names


@dataclass
class Detection:
    defect_type: str
    confidence: float
    bbox: list      # [x1, y1, x2, y2] in original-image pixels
    polygon: list   # [[x, y], ...] in original-image pixels


class RoadDefectDetector:
    """Thin wrapper over an Ultralytics YOLO segmentation model (YOLOv8/YOLO11-seg)."""

    def __init__(self, weights, conf: float = 0.25, iou: float = 0.5,
                 imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO  # lazy: keeps tests/import light
        self.model = YOLO(str(weights))
        if self.model.task != "segment":
            raise ValueError(f"{weights} must be a YOLO segmentation checkpoint.")
        self._names = validate_class_names(self.model.names, str(weights))
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device

    @property
    def names(self) -> dict:
        return self._names.copy()

    def predict(self, image_bgr) -> list[Detection]:
        r = self.model.predict(image_bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                               device=self.device, verbose=False)[0]
        if r.boxes is None:
            return []
        polygons = r.masks.xy if r.masks is not None else []
        out = []
        for i, box in enumerate(r.boxes):
            poly = polygons[i].tolist() if i < len(polygons) and len(polygons[i]) >= 3 else []
            out.append(Detection(self._names[int(box.cls.item())], float(box.conf.item()),
                                 box.xyxy[0].tolist(), poly))
        return out
