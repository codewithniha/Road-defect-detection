"""Streamlit dashboard: upload -> detect -> severity -> save -> geotagged map with filters.
Run:  streamlit run app.py
"""
from __future__ import annotations
import io
import tempfile
import uuid
from html import escape
from pathlib import Path

import cv2
import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from road_defects import geotag, storage
from road_defects.config import (ANNOT_DIR, CLASS_HEX, DEFAULT_WEIGHTS, SEVERITY_HEX, SEVERITY_LEVELS,
                                 UNRATED_HEX, UPLOAD_DIR, SeverityConfig)
from road_defects.pipeline import analyze_frame, draw
from road_defects.video import iter_frames

st.set_page_config(page_title="Road Defect Dashboard", layout="wide")
st.title("Road Defect Detection Dashboard")
st.caption("Crack and Pothole severity is estimated from image measurements. GPS marks the camera position.")

conn = storage.connect()
st.session_state.setdefault("pending", [])
IMG_TYPES, VID_TYPES = ["jpg", "jpeg", "png", "webp"], ["mp4", "mov", "avi", "mkv"]
MAX_VIDEO_FRAMES = 300

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Model")
    weights = st.text_input("Weights path", str(DEFAULT_WEIGHTS))
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    imgsz = st.select_slider("Inference size", [480, 640, 800, 960, 1280], value=640)
    st.header("Severity bands (image-based)")
    p_lo = st.number_input("Pothole medium from (area fraction)", 0.0, 1.0, 0.005, 0.001, format="%.3f")
    p_hi = st.number_input("Pothole high from (area fraction)", 0.0, 1.0, 0.02, 0.001, format="%.3f")
    c_lo = st.number_input("Crack medium from (length / diagonal)", 0.0, 2.0, 0.15, 0.01)
    c_hi = st.number_input("Crack high from (length / diagonal)", 0.0, 2.0, 0.40, 0.01)
    sev_cfg = SeverityConfig(pothole_area_bands=(p_lo, p_hi), crack_length_bands=(c_lo, c_hi))
    mpp = st.number_input("Metres per pixel (0 = unknown)", 0.0, 1.0, 0.0, 0.0005, format="%.5f",
                          help="Only meaningful for a calibrated, top-down-ish view of a flat road.")


@st.cache_resource(show_spinner="Loading model...")
def load_detector(weights_path: str, modified_ns: int, conf: float, imgsz: int):
    from road_defects.detector import RoadDefectDetector
    return RoadDefectDetector(weights_path, conf=conf, imgsz=imgsz)


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def severity_label(defect_type, severity):
    if pd.notna(severity):
        return severity
    return "Not applicable" if defect_type in CLASS_HEX else "Unavailable"


tab_an, tab_map = st.tabs(["1. Analyze", "2. Map & records"])

# ---------------- analyze ----------------
with tab_an:
    files = st.file_uploader("Upload road images or dashcam video", type=IMG_TYPES + VID_TYPES,
                             accept_multiple_files=True)
    c1, c2 = st.columns(2)
    location_text = c1.text_input("Road / location name (optional)")
    manual = c1.checkbox("Enter coordinates manually (overrides EXIF / GPX)")
    m_lat = m_lon = None
    if manual:
        m_lat = c2.number_input("Latitude", -90.0, 90.0, 33.6844, format="%.6f")
        m_lon = c2.number_input("Longitude", -180.0, 180.0, 73.0479, format="%.6f")
    gpx_file = st.file_uploader("GPX track for video (optional)", type=["gpx"])
    v1, v2 = st.columns(2)
    sample_fps = v1.slider("Video: frames analysed per second", 0.2, 5.0, 1.0, 0.2)
    gpx_offset = v2.number_input("Video start offset into GPX track (s)", value=0.0)

    if st.button("Run detection", type="primary", disabled=not files):
        weights_path = Path(weights).expanduser().resolve()
        if not weights_path.is_file():
            st.error(f"Checkpoint missing at {weights_path}. Train with `python train.py --data <path/to/data.yaml>` "
                     "or select a compatible four-class segmentation checkpoint.")
            st.stop()
        try:
            detector = load_detector(str(weights_path), weights_path.stat().st_mtime_ns, conf, imgsz)
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"Could not load the checkpoint. {exc}")
            st.stop()
        track = geotag.parse_gpx(gpx_file.getvalue()) if gpx_file else None
        pending, bar = [], st.progress(0.0)
        mpp_val = mpp or None
        for fi, f in enumerate(files):
            ext = f.name.rsplit(".", 1)[-1].lower()
            if ext in IMG_TYPES:
                data = f.getvalue()
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    st.warning(f"Could not decode {f.name}")
                    continue
                ex = geotag.read_exif(io.BytesIO(data))
                lat, lon, src = ex["lat"], ex["lon"], ("exif" if ex["lat"] is not None else None)
                if manual:
                    lat, lon, src = m_lat, m_lon, "manual"
                res = analyze_frame(detector, img, sev_cfg, mpp_val)
                pending.append(dict(source_name=f.name, frame_idx=None, image=img,
                                    annotated=draw(img, res), detections=res, lat=lat, lon=lon,
                                    gps_source=src, captured_at=ex["captured_at"]))
            else:
                with tempfile.NamedTemporaryFile(suffix="." + ext, delete=False) as tmp:
                    tmp.write(f.getvalue())
                kept = 0
                for idx, t, frame in iter_frames(tmp.name, sample_fps):
                    res = analyze_frame(detector, frame, sev_cfg, mpp_val)
                    if not res:
                        continue
                    lat = lon = src = None
                    if track:
                        lat, lon = geotag.position_at(track, t + gpx_offset)
                        src = "gpx"
                    if manual:
                        lat, lon, src = m_lat, m_lon, "manual"
                    pending.append(dict(source_name=f"{f.name}@{t:.1f}s", frame_idx=idx, image=frame,
                                        annotated=draw(frame, res), detections=res, lat=lat, lon=lon,
                                        gps_source=src, captured_at=None))
                    kept += 1
                    if kept >= MAX_VIDEO_FRAMES:
                        st.warning(f"{f.name}: stopped after {MAX_VIDEO_FRAMES} frames with detections.")
                        break
                Path(tmp.name).unlink(missing_ok=True)
            bar.progress((fi + 1) / len(files))
        st.session_state["pending"] = pending
        st.session_state["pending_loc"] = location_text
        if not pending:
            st.info("No detections to display from the uploaded files.")

    pending = st.session_state["pending"]
    if pending:
        total = sum(len(p["detections"]) for p in pending)
        st.subheader(f"Results: {total} detection(s) in {len(pending)} image(s)/frame(s)")
        st.caption("Video frames are analysed independently: the same defect can appear in several "
                   "frames and is not de-duplicated.")
        for p in pending:
            with st.expander(f'{p["source_name"]} - {len(p["detections"])} detection(s)', expanded=len(pending) <= 3):
                a, b = st.columns([3, 2])
                a.image(to_rgb(p["annotated"]), width="stretch")
                if p["detections"]:
                    b.dataframe(pd.DataFrame([{
                        "type": d["defect_type"], "severity": severity_label(d["defect_type"], d["severity"]),
                        "conf": round(d["confidence"], 2),
                        "area %": round(100 * d["area_ratio"], 2),
                        "crack length px": None if d["length_px"] is None else round(d["length_px"]),
                    } for d in p["detections"]]), hide_index=True)
                else:
                    b.info("No road features detected.")
                b.write("GPS: " + (f'{p["lat"]:.6f}, {p["lon"]:.6f} ({p["gps_source"]})'
                                    if p["lat"] is not None else "not available - enter manually above"))
        if st.button("Save results to database"):
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            ANNOT_DIR.mkdir(parents=True, exist_ok=True)
            saved = 0
            for p in pending:
                if not p["detections"]:
                    continue
                uid = uuid.uuid4().hex[:12]
                ip, ap = UPLOAD_DIR / f"{uid}.jpg", ANNOT_DIR / f"{uid}.jpg"
                cv2.imwrite(str(ip), p["image"])
                cv2.imwrite(str(ap), p["annotated"])
                storage.save_image_with_detections(
                    conn, source_name=p["source_name"], frame_idx=p["frame_idx"], image_path=ip,
                    annotated_path=ap, captured_at=p["captured_at"], lat=p["lat"], lon=p["lon"],
                    gps_source=p["gps_source"], location_text=st.session_state.get("pending_loc") or None,
                    detections=p["detections"])
                saved += 1
            st.session_state["pending"] = []
            st.success(f"Saved {saved} image(s)/frame(s) with detections.")

# ---------------- map & records ----------------
with tab_map:
    all_df = storage.query_detections(conn)
    if all_df.empty:
        st.info("No saved detections yet.")
    else:
        f1, f2, f3 = st.columns(3)
        types = f1.multiselect("Class", sorted(all_df["defect_type"].unique()))
        sevs = f2.multiselect("Severity", [*SEVERITY_LEVELS, "Unrated"])
        dmin, dmax = pd.to_datetime(all_df["event_date"]).min().date(), pd.to_datetime(all_df["event_date"]).max().date()
        rng = f3.date_input("Date range", (dmin, dmax))
        d_from, d_to = (rng if isinstance(rng, tuple) and len(rng) == 2 else (dmin, dmax))
        df = storage.query_detections(conn, types or None,
                                      [None if sev == "Unrated" else sev for sev in sevs], d_from, d_to)
        geo = df.dropna(subset=["lat", "lon"])
        k1, k2, k3 = st.columns(3)
        k1.metric("Detections", len(df))
        k2.metric("Geotagged", len(geo))
        k3.metric("High severity", int((df["severity"] == "high").sum()))

        centre = [geo["lat"].mean(), geo["lon"].mean()] if len(geo) else [33.6844, 73.0479]
        m = folium.Map(location=centre, zoom_start=14 if len(geo) else 11, control_scale=True)
        for _, r in geo.iterrows():
            col = SEVERITY_HEX.get(r["severity"], CLASS_HEX.get(r["defect_type"], UNRATED_HEX))
            label = severity_label(r["defect_type"], r["severity"])
            folium.CircleMarker(
                [r["lat"], r["lon"]], radius=7, color=col, fill=True,
                fill_opacity=0.8,
                popup=folium.Popup(
                    f'<b>{escape(r["defect_type"])}</b><br>Severity: {escape(label)}<br>conf {r["confidence"]:.2f}<br>'
                    f'{escape(str(r["event_time"]))}<br>{escape(r["location_text"] or "")}<br>'
                    f'GPS source: {escape(str(r["gps_source"]))}',
                    max_width=260)).add_to(m)
        st_folium(m, height=520, use_container_width=True, returned_objects=[])
        st.caption("Marker = camera GPS position for the image, not survey-grade defect location.")

        table = df.drop(columns=["annotated_path"]).assign(
            severity=[severity_label(cls, sev) for cls, sev in zip(df["defect_type"], df["severity"])])
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download CSV", df.to_csv(index=False).encode(), "defects.csv", "text/csv")

        no_gps = df[df["lat"].isna()].drop_duplicates("image_id")
        if len(no_gps):
            st.subheader("Add location to images without GPS")
            pick = st.selectbox("Image", no_gps["image_id"],
                                format_func=lambda i: no_gps.loc[no_gps.image_id == i, "source_name"].iloc[0])
            e1, e2, e3 = st.columns(3)
            nl = e1.text_input("Road / location", key="nl")
            la = e2.number_input("Latitude", -90.0, 90.0, 33.6844, format="%.6f", key="la")
            lo = e3.number_input("Longitude", -180.0, 180.0, 73.0479, format="%.6f", key="lo")
            if st.button("Save location"):
                storage.update_location(conn, int(pick), la, lo, nl or None)
                st.rerun()
