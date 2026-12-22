import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from road_defects import storage
from road_defects.config import CLASS_NAMES
from road_defects.dataset import check_split, load_dataset, read_segments
from road_defects.detector import RoadDefectDetector
from road_defects.pipeline import analyze_frame, draw


def test_data_yaml_relative_splits_and_polygon_counts(tmp_path, monkeypatch):
    root = tmp_path / "Road Defects"
    root.mkdir()
    source = root / "data.yaml"
    source.write_text(
        "train: ./train/images\nval: ./val/images\ntest: ./test/images\nnc: 4\n"
        "names: [Crack, Lane, Pothole, Speed_Breaker]\n",
        encoding="utf-8",
    )
    for split in ("train", "val", "test"):
        images = root / split / "images" / "nested"
        labels = root / split / "labels" / "nested"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        (images / "positive.jpg").touch()
        (images / "background.jpg").touch()
        (labels / "positive.txt").write_text(
            "\n".join(f"{i} 0.1 0.1 0.5 0.1 0.3 0.8" for i in range(4)), encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    data = load_dataset(source)
    assert data.images("test") == root / "test" / "images"
    assert check_split(data.images("train")) == (2, [1, 1, 1, 1])
    with data.ultralytics_yaml() as normalized:
        config = yaml.safe_load(Path(normalized).read_text(encoding="utf-8"))
        assert config["val"] == (root / "val" / "images").as_posix()
        assert config["names"] == list(CLASS_NAMES)

    template = tmp_path / "example.yaml"
    config["path"] = "Road Defects"
    config["names"] = dict(enumerate(CLASS_NAMES))
    config["train"] = "train/images"
    template.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert load_dataset(template).images("train") == data.images("train")


@pytest.mark.parametrize("row, problem", [
    ("4 0.1 0.1 0.5 0.1 0.3 0.8", "class ID 4"),
    ("0 0.5 0.5 0.1 0.2", "at least three polygon points"),
    ("0 0.1 0.1 0.5 0.1 nan 0.8", "finite and between 0 and 1"),
])
def test_label_errors_include_source(tmp_path, row, problem):
    label = tmp_path / "sample.txt"
    label.write_text(f"\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"sample.txt:2:.*{problem}"):
        read_segments(label)


def test_checkpoint_mapping_and_all_four_outputs(monkeypatch):
    boxes = [SimpleNamespace(cls=np.array([i]), conf=np.array([0.9]),
                             xyxy=np.array([[10, 10, 60, 60]])) for i in range(4)]
    polygon = np.array([[10, 10], [60, 10], [60, 60], [10, 60]])
    result = SimpleNamespace(boxes=boxes, masks=SimpleNamespace(xy=[polygon] * 4))
    model = SimpleNamespace(task="segment", names={0: "pothole", 1: "crack"},
                            predict=lambda *args, **kwargs: [result])
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: model))
    with pytest.raises(ValueError, match="0=Crack, 1=Lane, 2=Pothole, 3=Speed_Breaker"):
        RoadDefectDetector("old.pt")
    model.names = dict(enumerate(CLASS_NAMES))
    model.task = "detect"
    with pytest.raises(ValueError, match="segmentation checkpoint"):
        RoadDefectDetector("boxes.pt")
    model.task = "segment"
    detector = RoadDefectDetector("best.pt")

    image = np.zeros((128, 128, 3), np.uint8)
    predictions = analyze_frame(detector, image)
    assert tuple(p["defect_type"] for p in predictions) == CLASS_NAMES
    assert all(p["polygon"] and p["area_ratio"] > 0 for p in predictions)
    assert [p["severity"] is not None for p in predictions] == [True, False, True, False]
    assert [p["severity_score"] is not None for p in predictions] == [True, False, True, False]
    assert np.any(draw(image, predictions))

    conn = storage.connect(":memory:")
    storage.save_image_with_detections(conn, source_name="road.png", image_path="road.png",
                                       annotated_path="overlay.png", lat=1, lon=2, detections=predictions)
    assert set(storage.query_detections(conn, severities=[None])["defect_type"]) == {"Lane", "Speed_Breaker"}
    assert len(storage.query_detections(conn, severities=[None, "high"])) == 4

    result.masks = None
    box_only = analyze_frame(detector, image)
    assert len(box_only) == 4 and all(p["polygon"] == [] and p["severity"] is None for p in box_only)
    assert np.any(draw(image, box_only))
