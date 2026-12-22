"""Load the project class mapping and validate YOLO segmentation data."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .config import CLASS_NAMES

IMAGE_SUFFIXES = frozenset(".avif .bmp .dng .heic .heif .jp2 .jpeg .jpg .mpo .png .tif .tiff .webp".split())


def validate_class_names(names, source: str) -> dict[int, str]:
    expected = dict(enumerate(CLASS_NAMES))
    if isinstance(names, list):
        actual = dict(enumerate(names))
    elif isinstance(names, Mapping):
        actual = {i: names.get(i, names.get(str(i))) for i in expected}
        if len(names) != len(expected):
            actual = None
    else:
        actual = None
    if actual != expected:
        order = ", ".join(f"{i}={name}" for i, name in expected.items())
        raise ValueError(f"{source} must declare these classes in order: {order}. Found {names!r}.")
    return expected


@dataclass(frozen=True)
class Dataset:
    root: Path
    splits: dict[str, Path]

    def images(self, split: str) -> Path:
        if split not in self.splits:
            raise ValueError(f"The dataset YAML has no '{split}' split.")
        return self.splits[split]

    def write_ultralytics_yaml(self, path: Path) -> None:
        # Absolute paths keep Ultralytics from resolving against its global datasets directory.
        config = {"path": self.root.as_posix(), "nc": len(CLASS_NAMES), "names": list(CLASS_NAMES)}
        config.update({split: images.as_posix() for split, images in self.splits.items()})
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    @contextmanager
    def ultralytics_yaml(self):
        with TemporaryDirectory(prefix="road-seg-") as temp:
            path = Path(temp) / "data.yaml"
            self.write_ultralytics_yaml(path)
            yield str(path)


def load_dataset(yaml_path) -> Dataset:
    path = Path(yaml_path).expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a YOLO dataset mapping.")
    validate_class_names(config.get("names"), str(path))
    if config.get("nc", len(CLASS_NAMES)) != len(CLASS_NAMES):
        raise ValueError(f"{path}: nc must be {len(CLASS_NAMES)}.")
    root = config.get("path", ".")
    if not isinstance(root, str) or not root.strip():
        raise ValueError(f"{path}: path must be a directory path.")
    root = (path.parent / Path(root).expanduser()).resolve()
    splits = {}
    for split in ("train", "val", "test"):
        value = config.get(split)
        if value in (None, "") and split == "test":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path}: '{split}' must point to an images directory.")
        splits[split] = (root / Path(value).expanduser()).resolve()
    return Dataset(root, splits)


def labels_path(images_path: Path) -> Path:
    # Matches Ultralytics' substitution of the last images directory component.
    parts = list(images_path.parts)
    if "images" not in parts:
        raise ValueError(f"Expected an 'images' directory in {images_path}.")
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts)


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"Images directory not found: {directory}.")
    images = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No supported images found in {directory}.")
    return images


def read_segments(path: Path) -> list[tuple[int, list[float]]]:
    """Read normalized polygons in file order. Missing/empty labels are background images."""
    if not path.exists():
        return []
    segments = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        source = f"{path}:{line_no}"
        if len(parts) < 7 or len(parts) % 2 != 1:
            raise ValueError(f"{source}: expected a class ID followed by at least three polygon points.")
        try:
            class_id = int(parts[0])
            coords = [float(part) for part in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"{source}: invalid class ID or polygon coordinate.") from exc
        if not 0 <= class_id < len(CLASS_NAMES):
            raise ValueError(f"{source}: class ID {class_id} is outside 0–{len(CLASS_NAMES) - 1}.")
        if not all(isfinite(v) and 0 <= v <= 1 for v in coords):
            raise ValueError(f"{source}: polygon coordinates must be finite and between 0 and 1.")
        if len(set(zip(coords[::2], coords[1::2]))) < 3:
            raise ValueError(f"{source}: the polygon needs at least three distinct points.")
        segments.append((class_id, coords))
    return segments


def check_split(images: Path) -> tuple[int, list[int]]:
    labels = labels_path(images)
    files = image_files(images)
    counts = [0] * len(CLASS_NAMES)
    for image in files:
        label = labels / image.relative_to(images).with_suffix(".txt")
        for class_id, _ in read_segments(label):
            counts[class_id] += 1
    return len(files), counts
