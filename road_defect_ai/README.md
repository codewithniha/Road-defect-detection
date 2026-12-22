# Road Defect AI

The Streamlit dashboard runs YOLO11 instance segmentation on road photos and dashcam frames. Each detection has a class, a confidence score, a box, and a segmentation polygon when the model returns one.

| Class ID | Class name | Functions |
| --- | --- | --- |
| 0 | `Crack` | Detection, segmentation, image-based severity |
| 1 | `Lane` | Detection and segmentation |
| 2 | `Pothole` | Detection, segmentation, image-based severity |
| 3 | `Speed_Breaker` | Detection and segmentation |

## 1. Install

Open a terminal in the extracted `road_defect_ai` folder. Python 3.11 or 3.12 is recommended.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `.\.venv\Scripts\python.exe` in place of `python` in the commands below.

## 2. Validate and train

Extract your dataset. Use the `data.yaml` next to its split folders.

```text
RoadDefects-1Seg/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

```yaml
train: ./train/images
val: ./val/images
test: ./test/images
nc: 4
names: [Crack, Lane, Pothole, Speed_Breaker]
```

Keep the class order shown above. Match each label file to its image's base name and relative subfolder. Each object occupies one row of the form `class_id x1 y1 x2 y2 x3 y3 ...` with coordinates normalized to 0–1. Empty or missing label files represent background images. The validation command reports the number of annotated instances per class and shows the file and line for malformed labels.

```bash
python train.py --data "datasets/RoadDefects-1Seg/data.yaml" --check-only
python train.py --data "datasets/RoadDefects-1Seg/data.yaml" --model yolo11s-seg.pt --epochs 100
```

Replace the example path with the location of your own `data.yaml`. Absolute paths and paths with spaces work. The example in `data/dataset.example.yaml` can also be used by setting its `path` to the dataset location, relative to the YAML file or absolute.

Training fine-tunes the segmentation model and puts its best checkpoint in `weights/best.pt`. The first run downloads the starting checkpoint if needed. For a smaller run, use `--model yolo11n-seg.pt --batch 8`. Use `--device cpu --workers 0` to train on CPU, or `--device 0` with a CUDA-enabled PyTorch installation to select the first NVIDIA GPU.

## 3. Run the dashboard

```bash
python -m streamlit run app.py
```

Upload road images or dashcam video and select **Run detection**. The dashboard defaults to the checkpoint made in step 2. It also accepts a compatible four-class YOLO segmentation checkpoint through the **Weights path** field.

The results, map, and records display **Not applicable** for Lane and Speed_Breaker severity. Select **Unrated** in the Severity filter to find detections with no severity score. CSV exports store those scores as empty fields.

## 4. Evaluate on the test split

```bash
python evaluate.py detection --data "datasets/RoadDefects-1Seg/data.yaml"
python evaluate.py errors --data "datasets/RoadDefects-1Seg/data.yaml"
python evaluate.py severity --data "datasets/RoadDefects-1Seg/data.yaml" --csv severity_labels.csv
python evaluate.py gps --images gps_test_images --csv gps_truth.csv
```

`detection` writes aggregate box and mask metrics to `eval_detection.csv` and all four class rows to `eval_detection_per_class.csv`. Classes without test annotations have empty per-class metrics. `errors` writes examples of false positives and missed objects using box IoU. Use `--split val` to evaluate on validation images. The detection command also accepts multiple dataset YAMLs for condition-specific comparisons.

The severity CSV has columns `image,label_index,human_severity`. Use the path relative to the split's images folder, the zero-based polygon index in the matching label file, and `low`, `medium`, or `high` for a human-rated Crack or Pothole. GPS truth CSV columns are `image,true_lat,true_lon`.

Severity uses image geometry. Pothole severity uses mask area relative to frame area. Crack severity uses the higher band from skeleton length and mean width, normalized to the image diagonal. Calibrate these bands against human ratings from your camera setup. Metres-per-pixel requires a calibrated view of a flat road.

GPS marks the camera position from EXIF, an uploaded GPX track, or manual coordinates. GPX interpolation uses the first track timestamp plus the video offset you enter. Video frames are processed independently, so one object can appear in several saved frames.

## Tests

```bash
python -m pytest -q
```
