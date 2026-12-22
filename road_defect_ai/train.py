"""Check a four-class YOLO segmentation dataset and fine-tune a model."""
import argparse
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import yaml

from road_defects.config import CLASS_NAMES, DEFAULT_WEIGHTS
from road_defects.dataset import check_split, load_dataset, validate_class_names


def publish_best(best: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        shutil.copyfile(best, staged)
        staged.replace(destination)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="Path to the dataset's data.yaml")
    ap.add_argument("--check-only", action="store_true", help="Validate dataset paths and polygons without training")
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="road_seg")
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-weights", type=Path, default=DEFAULT_WEIGHTS)
    a = ap.parse_args()

    try:
        dataset = load_dataset(a.data)
        for split, images in dataset.splits.items():
            image_count, counts = check_split(images)
            summary = ", ".join(f"{name}={count}" for name, count in zip(CLASS_NAMES, counts))
            print(f"{split}: {image_count} images, polygon instances: {summary}", flush=True)
            missing = [name for name, count in zip(CLASS_NAMES, counts) if count == 0]
            if split == "train" and missing:
                raise ValueError(f"Training polygons are missing for: {', '.join(missing)}.")
            if split != "train" and missing:
                print(f"{split}: per-class metrics unavailable for {', '.join(missing)}.", flush=True)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        ap.error(str(exc))
    if a.check_only:
        return
    if a.epochs < 1 or a.imgsz < 32 or a.workers < 0:
        ap.error("Use at least one epoch, an image size of at least 32, and a nonnegative worker count.")

    from ultralytics import YOLO

    model = YOLO(a.model)
    if model.task != "segment":
        ap.error("--model must be a YOLO segmentation model, such as yolo11s-seg.pt.")
    project = Path(a.project).expanduser().resolve()
    # Keep the normalized YAML available to the training run and checkpoint metadata.
    configs = project / "datasets"
    configs.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix="road-seg-", suffix=".yaml", dir=configs, delete=False) as config:
        data_yaml = Path(config.name)
    dataset.write_ultralytics_yaml(data_yaml)
    model.train(data=str(data_yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                workers=a.workers, project=str(project), name=a.name, device=a.device,
                patience=30, seed=0, cos_lr=True, hsv_v=0.5, degrees=5.0,
                scale=0.5, fliplr=0.5, mosaic=1.0, close_mosaic=10)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        ap.error(f"Training did not produce a best checkpoint at {best}.")
    validate_class_names(YOLO(str(best)).names, str(best))
    destination = a.output_weights.expanduser().resolve()
    publish_best(best, destination)
    print(f"Copied {best} -> {destination}")


if __name__ == "__main__":
    main()
