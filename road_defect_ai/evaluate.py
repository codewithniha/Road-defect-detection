"""Evaluation toolkit.

  python evaluate.py detection --data path/to/data.yaml [night.yaml rain.yaml ...]
  python evaluate.py errors    --data path/to/data.yaml
  python evaluate.py severity  --data path/to/data.yaml --csv severity_labels.csv
  python evaluate.py gps       --images ... --csv gps_truth.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from road_defects import geotag
from road_defects.config import CLASS_NAMES, DEFAULT_WEIGHTS, SEVERITY_LEVELS, SeverityConfig
from road_defects.dataset import check_split, image_files, labels_path, load_dataset, read_segments
from road_defects.detector import RoadDefectDetector
from road_defects.severity import assess, has_severity, polygon_to_mask

METRIC_NAMES = ("P", "R", "mAP50", "mAP50-95")


def eval_dirs(a) -> tuple[Path, Path]:
    dataset = load_dataset(a.data[0])
    images = Path(a.images) if a.images else dataset.images(a.split)
    labels = Path(a.labels) if a.labels else labels_path(images)
    return images, labels


def read_labels(path: Path, w: int, h: int):
    return [(class_id, np.asarray(coords).reshape(-1, 2) * [w, h])
            for class_id, coords in read_segments(path)]


def read_image(path: Path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path}.")
    return image


def metric_columns(prefix, values):
    return {f"{prefix}_{name}": value for name, value in zip(METRIC_NAMES, values)}


# ---------- 1. detection metrics (mAP, P, R), optionally per condition slice ----------
def cmd_detection(a):
    datasets = [(Path(path), load_dataset(path)) for path in a.data]
    model = RoadDefectDetector(a.weights).model
    rows, per_class = [], []
    for source, dataset in datasets:
        _, counts = check_split(dataset.images(a.split))
        if not any(counts):
            raise ValueError(f"{source}: the '{a.split}' split has no annotated polygons to evaluate.")
        with dataset.ultralytics_yaml() as data_yaml:
            metrics = model.val(data=data_yaml, split=a.split, imgsz=a.imgsz, device=a.device,
                                conf=0.001, iou=0.6, plots=True)
        metric_sets = {"box": metrics.box, "mask": metrics.seg}
        summary = {"dataset": source.stem}
        class_rows = [{"dataset": source.stem, "split": a.split, "class_id": i, "class": name,
                       "instances": int(count)}
                      for i, (name, count) in enumerate(zip(CLASS_NAMES, getattr(metrics, "nt_per_class", counts)))]
        for prefix, metric in metric_sets.items():
            summary.update(metric_columns(prefix, metric.mean_results()))
            positions = {int(class_id): i for i, class_id in enumerate(metric.ap_class_index)}
            for row in class_rows:
                position = positions.get(row["class_id"])
                if position is not None:
                    values = metric.class_result(position)
                else:
                    values = [0.0 if row["instances"] else None] * len(METRIC_NAMES)
                row.update(metric_columns(prefix, values))
        rows.append(summary)
        per_class.extend(class_rows)
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    class_out = out.with_name(f"{out.stem}_per_class.csv")
    df.to_csv(out, index=False)
    pd.DataFrame(per_class).to_csv(class_out, index=False)
    print(f"Aggregate metrics: {out}\nPer-class metrics: {class_out}")


# ---------- 2. false positives / missed defects (box IoU, at a fixed confidence) ----------
def iou_xyxy(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _box(img, b, col, text):
    x1, y1, x2, y2 = map(int, b)
    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
    cv2.putText(img, text, (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def cmd_errors(a):
    images, labels = eval_dirs(a)
    det = RoadDefectDetector(a.weights, conf=a.conf, imgsz=a.imgsz, device=a.device)
    out = Path(a.out)
    for s in ("fp", "fn"):
        (out / s).mkdir(parents=True, exist_ok=True)
    tp = fp = fn = 0
    saved = {"fp": 0, "fn": 0}
    for p in image_files(images):
        rel = p.relative_to(images)
        img = read_image(p)
        h, w = img.shape[:2]
        gts = [(CLASS_NAMES[c], [*poly.min(0), *poly.max(0)])
               for c, poly in read_labels(labels / rel.with_suffix(".txt"), w, h)]
        matched, fps = set(), []
        for d in sorted(det.predict(img), key=lambda d: -d.confidence):
            best, bi = 0.0, -1
            for i, (n, b) in enumerate(gts):
                if i in matched or n != d.defect_type:
                    continue
                v = iou_xyxy(d.bbox, b)
                if v > best:
                    best, bi = v, i
            if bi >= 0 and best >= a.iou:
                matched.add(bi)
                tp += 1
            else:
                fp += 1
                fps.append(d)
        fns = [g for i, g in enumerate(gts) if i not in matched]
        fn += len(fns)
        for kind, items in (("fp", fps), ("fn", fns)):
            if items and saved[kind] < a.max_examples:
                vis = img.copy()
                for n, b in gts:
                    _box(vis, b, (0, 200, 0), f"GT {n}")
                for d in fps:
                    _box(vis, d.bbox, (0, 0, 255), f"FP {d.defect_type} {d.confidence:.2f}")
                for n, b in fns:
                    _box(vis, b, (0, 220, 255), f"MISSED {n}")
                example = out / kind / rel
                example.parent.mkdir(parents=True, exist_ok=True)
                success, encoded = cv2.imencode(".jpg", vis)
                if not success:
                    raise OSError(f"Could not encode evaluation example: {example}.")
                example.with_suffix(".jpg").write_bytes(encoded.tobytes())
                saved[kind] += 1
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    print(f"@conf={a.conf}, box IoU>={a.iou}: TP={tp} FP={fp} FN={fn} precision={P:.3f} recall={R:.3f}")
    print(f"examples written to {out}/fp and {out}/fn")


# ---------- 3. severity vs human labels (rules applied to GROUND-TRUTH masks) ----------
def cmd_severity(a):
    from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
    images, labels = eval_dirs(a)
    df = pd.read_csv(a.csv)  # columns: image,label_index,human_severity
    if not {"image", "label_index", "human_severity"}.issubset(df.columns):
        raise ValueError("Severity CSV requires image, label_index, and human_severity columns.")
    rows = []
    skipped = 0
    config = SeverityConfig()
    for _, r in df.iterrows():
        rel = Path(r["image"])
        img = read_image(images / rel)
        h, w = img.shape[:2]
        segments = read_labels(labels / rel.with_suffix(".txt"), w, h)
        index = int(r["label_index"])
        if not 0 <= index < len(segments) or float(r["label_index"]) != index:
            raise ValueError(f"{rel}: label_index {r['label_index']} does not point to a polygon.")
        cls, poly = segments[index]
        name = CLASS_NAMES[cls]
        if not has_severity(name):
            skipped += 1
            continue
        human = str(r["human_severity"]).strip().lower()
        if human not in SEVERITY_LEVELS:
            raise ValueError(f"{rel}: human_severity must be low, medium, or high for {name}.")
        res = assess(name, polygon_to_mask(poly, h, w), config)
        rows.append({"type": name, "human": human, "rule": res["severity"]})
    if not rows:
        raise ValueError("The severity CSV contains no annotated Crack or Pothole instances.")
    print(f"Skipped {skipped} Lane or Speed_Breaker entries.")
    d = pd.DataFrame(rows)
    ix = {s: i for i, s in enumerate(SEVERITY_LEVELS)}
    y, yp = d["human"].map(ix), d["rule"].map(ix)
    print(f"n={len(d)}  accuracy={np.mean(y == yp):.3f}  macroF1={f1_score(y, yp, average='macro'):.3f}  "
          f"quadratic-weighted kappa={cohen_kappa_score(y, yp, weights='quadratic'):.3f}")
    print("confusion (rows=human, cols=rule):")
    print(pd.DataFrame(confusion_matrix(y, yp, labels=[0, 1, 2]), index=SEVERITY_LEVELS,
                       columns=SEVERITY_LEVELS))
    print(d.assign(ok=d.human == d.rule).groupby("type")["ok"].mean().rename("accuracy_by_type"))
    print("Isolates rule quality from detector error. Tune SeverityConfig bands, then re-test on a held-out set.")


# ---------- 4. GPS error (separate from detection) ----------
def cmd_gps(a):
    df = pd.read_csv(a.csv)  # columns: image,true_lat,true_lon
    errs, missing = [], 0
    for _, r in df.iterrows():
        ex = geotag.read_exif(Path(a.images) / r["image"])
        if ex["lat"] is None:
            missing += 1
            continue
        errs.append(geotag.haversine_m(ex["lat"], ex["lon"], r["true_lat"], r["true_lon"]))
    if not errs:
        print("No EXIF GPS found.")
        return
    e = np.array(errs)
    print(f"n={len(e)} missing_gps={missing}  median={np.median(e):.1f} m  mean={e.mean():.1f} m  "
          f"p95={np.percentile(e, 95):.1f} m  max={e.max():.1f} m")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("detection", cmd_detection), ("errors", cmd_errors),
                     ("severity", cmd_severity), ("gps", cmd_gps)):
        s = sub.add_parser(name)
        s.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
        s.add_argument("--data", nargs="+" if name == "detection" else 1, required=name != "gps")
        s.add_argument("--split", choices=("train", "val", "test"), default="test")
        s.add_argument("--imgsz", type=int, default=640)
        s.add_argument("--device", default=None)
        s.add_argument("--images", required=name == "gps")
        s.add_argument("--labels")
        s.add_argument("--csv", required=name in ("severity", "gps"))
        s.add_argument("--conf", type=float, default=0.25)
        s.add_argument("--iou", type=float, default=0.5)
        s.add_argument("--max-examples", dest="max_examples", type=int, default=30)
        s.add_argument("--out", default="eval_out" if name != "detection" else "eval_detection.csv")
        s.set_defaults(fn=fn)
    a = ap.parse_args()
    try:
        a.fn(a)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
