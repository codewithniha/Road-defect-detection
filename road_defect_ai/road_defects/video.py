from __future__ import annotations
import cv2


def iter_frames(path, sample_fps: float = 1.0):
    """Yield (frame_index, time_seconds, frame_bgr) at ~sample_fps."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(int(round(fps / max(sample_fps, 0.01))), 1)
    i = 0
    try:
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield i, i / fps, frame
            i += 1
    finally:
        cap.release()
