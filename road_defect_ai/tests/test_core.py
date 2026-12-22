import io
from datetime import datetime, timedelta, timezone
import cv2
import numpy as np
from PIL import Image

from road_defects import geotag, storage
from road_defects.detector import Detection
from road_defects.pipeline import analyze_frame, draw
from road_defects.severity import assess, polygon_to_mask


def test_pothole_bands():
    h = w = 100
    small = polygon_to_mask([[0, 0], [5, 0], [5, 5], [0, 5]], h, w)       # ~0.3 %
    mid = polygon_to_mask([[0, 0], [12, 0], [12, 12], [0, 12]], h, w)     # ~1.7 %
    big = polygon_to_mask([[0, 0], [40, 0], [40, 40], [0, 40]], h, w)     # ~16 %
    assert [assess("pothole", m)["severity"] for m in (small, mid, big)] == ["low", "medium", "high"]


def test_crack_length_and_width():
    h, w = 200, 300
    thin_short = np.zeros((h, w), np.uint8); cv2.line(thin_short, (10, 100), (50, 100), 1, 1)
    thin_long = np.zeros((h, w), np.uint8); cv2.line(thin_long, (5, 100), (295, 100), 1, 1)
    r1, r2 = assess("crack", thin_short), assess("crack", thin_long)
    assert r1["severity"] == "low" and r2["severity"] == "high"
    assert r2["length_px"] > 250 and r2["mean_width_px"] < 2
    thick = np.zeros((h, w), np.uint8); cv2.line(thick, (10, 100), (60, 100), 1, 8)
    assert assess("crack", thick)["severity_score"] >= 1


def test_empty_mask_and_meters():
    assert assess("pothole", np.zeros((10, 10), np.uint8))["severity"] == "low"
    m = polygon_to_mask([[0, 0], [10, 0], [10, 10], [0, 10]], 100, 100)
    assert abs(assess("pothole", m, meters_per_pixel=0.01)["area_m2"] - 0.0121) < 0.005


def test_exif_gps_roundtrip():
    exif = Image.Exif()
    exif[0x8825] = {1: "N", 2: (33.0, 41.0, 3.84), 3: "E", 4: (73.0, 2.0, 52.44)}
    exif[306] = "2026:11:26 10:30:00"
    buf = io.BytesIO(); Image.new("RGB", (20, 20)).save(buf, "JPEG", exif=exif); buf.seek(0)
    r = geotag.read_exif(buf)
    assert abs(r["lat"] - 33.6844) < 1e-4 and abs(r["lon"] - 73.0479) < 1e-4
    assert r["captured_at"] == "2026-11-26T10:30:00"
    buf2 = io.BytesIO(); Image.new("RGB", (20, 20)).save(buf2, "JPEG"); buf2.seek(0)
    assert geotag.read_exif(buf2)["lat"] is None


def test_southwest_sign_and_haversine():
    assert geotag._dms_to_deg((10, 30, 0), "S") == -10.5
    assert geotag._dms_to_deg((10, 30, 0), "W") == -10.5
    assert abs(geotag.haversine_m(0, 0, 0, 1) - 111195) < 200


def test_gpx_interpolation():
    t0 = datetime(2026, 11, 26, 10, 0, 0, tzinfo=timezone.utc)
    xml = "<gpx>" + "".join(
        f'<trk><trkseg><trkpt lat="{33 + i * 0.001}" lon="73.0"><time>{(t0 + timedelta(seconds=10 * i)).isoformat()}</time></trkpt></trkseg></trk>'
        for i in range(3)) + "</gpx>"
    tr = geotag.parse_gpx(xml.encode())
    assert len(tr) == 3
    lat, lon = geotag.position_at(tr, 5)
    assert abs(lat - 33.0005) < 1e-6 and lon == 73.0
    assert geotag.position_at(tr, 999)[0] == tr[-1][1]


class FakeDetector:
    def predict(self, img):
        return [Detection("pothole", 0.9, [10, 10, 60, 60], [[10, 10], [60, 10], [60, 60], [10, 60]]),
                Detection("crack", 0.7, [0, 90, 190, 100], [[0, 95], [190, 95], [190, 97], [0, 97]])]


def test_pipeline_and_storage():
    img = np.full((200, 200, 3), 128, np.uint8)
    res = analyze_frame(FakeDetector(), img)
    assert {r["defect_type"] for r in res} == {"pothole", "crack"}
    out = draw(img, res)
    assert out.shape == img.shape and not np.array_equal(out, img)
    conn = storage.connect(":memory:")
    a = storage.save_image_with_detections(conn, source_name="a.jpg", image_path="a", annotated_path="a2",
                                           captured_at="2026-11-20T09:00:00", lat=33.6, lon=73.0,
                                           gps_source="exif", detections=res)
    b = storage.save_image_with_detections(conn, source_name="b.jpg", image_path="b", annotated_path="b2",
                                           captured_at="2026-11-25T09:00:00", detections=res[:1])
    assert len(storage.query_detections(conn)) == 3
    assert len(storage.query_detections(conn, defect_types=["crack"])) == 1
    assert len(storage.query_detections(conn, date_from="2026-11-24")) == 1
    assert len(storage.query_detections(conn, geotagged_only=True)) == 2
    storage.update_location(conn, b, 33.7, 73.1, "Main Rd")
    assert len(storage.query_detections(conn, geotagged_only=True)) == 3
