from __future__ import annotations
import math
import xml.etree.ElementTree as ET
from bisect import bisect_left
from datetime import datetime, timedelta
from PIL import Image

_GPS_IFD, _EXIF_IFD = 0x8825, 0x8769


def _dms_to_deg(dms, ref) -> float:
    d, m, s = (float(x) for x in dms)
    deg = d + m / 60.0 + s / 3600.0
    return -deg if str(ref).upper() in ("S", "W") else deg


def read_exif(path_or_file) -> dict:
    """Return {'lat','lon','captured_at'} (any may be None). Many apps strip GPS on
    upload/share, so a missing GPS tag is normal."""
    res = {"lat": None, "lon": None, "captured_at": None}
    try:
        with Image.open(path_or_file) as im:
            exif = im.getexif()
            gps = exif.get_ifd(_GPS_IFD)
            sub = exif.get_ifd(_EXIF_IFD)
            raw = sub.get(36867) or exif.get(306)
    except Exception:
        return res
    if gps and all(k in gps for k in (1, 2, 3, 4)):
        try:
            lat, lon = _dms_to_deg(gps[2], gps[1]), _dms_to_deg(gps[4], gps[3])
            if -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0):
                res["lat"], res["lon"] = lat, lon
        except Exception:
            pass
    if raw:
        try:
            res["captured_at"] = datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S").isoformat()
        except ValueError:
            pass
    return res


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def parse_gpx(data: bytes) -> list[tuple[datetime, float, float]]:
    root = ET.fromstring(data)
    pts = []
    for el in root.iter():
        if el.tag.endswith("trkpt"):
            t = None
            for ch in el:
                if ch.tag.endswith("time") and ch.text:
                    t = datetime.fromisoformat(ch.text.strip().replace("Z", "+00:00"))
            if t is not None:
                pts.append((t, float(el.attrib["lat"]), float(el.attrib["lon"])))
    pts.sort(key=lambda p: p[0])
    return pts


def position_at(track, seconds_from_start: float):
    """Linear interpolation along a GPX track. ASSUMES video t=0 aligns with the
    first track point (+ user offset); clamps to the track ends."""
    if not track:
        return None
    t = track[0][0] + timedelta(seconds=seconds_from_start)
    times = [p[0] for p in track]
    i = bisect_left(times, t)
    if i <= 0:
        return track[0][1], track[0][2]
    if i >= len(track):
        return track[-1][1], track[-1][2]
    (t0, la0, lo0), (t1, la1, lo1) = track[i - 1], track[i]
    span = (t1 - t0).total_seconds()
    f = 0.0 if span == 0 else (t - t0).total_seconds() / span
    return la0 + f * (la1 - la0), lo0 + f * (lo1 - lo0)
