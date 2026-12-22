from __future__ import annotations
import json
import sqlite3
from datetime import datetime
from pathlib import Path
import pandas as pd
from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS images(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source_name TEXT, frame_idx INTEGER, image_path TEXT, annotated_path TEXT,
  captured_at TEXT, created_at TEXT, lat REAL, lon REAL,
  gps_source TEXT, location_text TEXT);
CREATE TABLE IF NOT EXISTS detections(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  defect_type TEXT, confidence REAL, severity TEXT, severity_score INTEGER,
  area_ratio REAL, length_px REAL, mean_width_px REAL, bbox TEXT, polygon TEXT);
CREATE INDEX IF NOT EXISTS idx_det_image ON detections(image_id);
"""


def connect(db_path=DB_PATH) -> sqlite3.Connection:
    db_path = str(db_path)
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def save_image_with_detections(conn, *, source_name, frame_idx=None, image_path, annotated_path,
                               captured_at=None, lat=None, lon=None, gps_source=None,
                               location_text=None, detections=()) -> int:
    cur = conn.execute(
        "INSERT INTO images(source_name,frame_idx,image_path,annotated_path,captured_at,created_at,"
        "lat,lon,gps_source,location_text) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (source_name, frame_idx, str(image_path), str(annotated_path), captured_at,
         datetime.now().isoformat(timespec="seconds"), lat, lon, gps_source, location_text))
    image_id = cur.lastrowid
    conn.executemany(
        "INSERT INTO detections(image_id,defect_type,confidence,severity,severity_score,area_ratio,"
        "length_px,mean_width_px,bbox,polygon) VALUES(?,?,?,?,?,?,?,?,?,?)",
        [(image_id, d["defect_type"], d["confidence"], d["severity"], d["severity_score"],
          d["area_ratio"], d.get("length_px"), d.get("mean_width_px"),
          json.dumps(d["bbox"]), json.dumps(d["polygon"])) for d in detections])
    conn.commit()
    return image_id


def update_location(conn, image_id: int, lat, lon, location_text) -> None:
    conn.execute("UPDATE images SET lat=?, lon=?, location_text=?, gps_source='manual' WHERE id=?",
                 (lat, lon, location_text, image_id))
    conn.commit()


def query_detections(conn, defect_types=None, severities=None, date_from=None, date_to=None,
                     geotagged_only=False) -> pd.DataFrame:
    sql = ("SELECT d.id AS detection_id, d.defect_type, d.confidence, d.severity, d.severity_score, "
           "d.area_ratio, d.length_px, i.id AS image_id, i.source_name, i.frame_idx, i.annotated_path, "
           "i.lat, i.lon, i.gps_source, i.location_text, "
           "COALESCE(i.captured_at, i.created_at) AS event_time, "
           "date(COALESCE(i.captured_at, i.created_at)) AS event_date "
           "FROM detections d JOIN images i ON i.id = d.image_id WHERE 1=1")
    params: list = []
    if defect_types:
        sql += f" AND d.defect_type IN ({','.join('?' * len(defect_types))})"
        params += list(defect_types)
    if severities:
        rated = [severity for severity in severities if severity is not None]
        clauses = []
        if rated:
            clauses.append(f"d.severity IN ({','.join('?' * len(rated))})")
            params += rated
        if None in severities:
            clauses.append("d.severity IS NULL")
        sql += f" AND ({' OR '.join(clauses)})"
    if date_from:
        sql += " AND date(COALESCE(i.captured_at, i.created_at)) >= date(?)"
        params.append(str(date_from))
    if date_to:
        sql += " AND date(COALESCE(i.captured_at, i.created_at)) <= date(?)"
        params.append(str(date_to))
    if geotagged_only:
        sql += " AND i.lat IS NOT NULL AND i.lon IS NOT NULL"
    sql += " ORDER BY event_time DESC, d.id DESC"
    return pd.read_sql_query(sql, conn, params=params)
