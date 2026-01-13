import cv2
import time
import threading
import numpy as np
import pandas as pd
from collections import deque
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from flask import Response, Flask, render_template_string, stream_with_context, jsonify

# ===================== CONFIG =====================
VIDEO_PATH = "test2.mp4"
OUTPUT_VIDEO = "output_full.mp4"
CSV_ALL = "trajectories_all.csv"
CSV_EVENTS = "events.csv"

CONF_TH = 0.35

# ---- SCENE CONTEXT ----
ROAD_TYPE = "HIGHWAY"  # "URBAN" / "INTERSECTION"

if ROAD_TYPE == "HIGHWAY":
    SPEED_LIMIT = 130
    ENABLE_TRAFFIC_LIGHT = False
elif ROAD_TYPE == "URBAN":
    SPEED_LIMIT = 50
    ENABLE_TRAFFIC_LIGHT = True
else:  # INTERSECTION
    SPEED_LIMIT = 50
    ENABLE_TRAFFIC_LIGHT = True

PIXELS_PER_METER = 10.0

# DeepSORT
MAX_AGE = 30
N_INIT = 3

# Speed smoothing
SPEED_SMOOTH_N = 8

# YOLO classes
KEEP_CLASSES = {
    "car", "truck", "bus", "motorbike", "bicycle", "person",
    "stop sign", "yield sign", "traffic sign"
}

# ---- MEMORY / PERFORMANCE ----
INFER_SCALE = 0.5           # YOLO pe imagine mică
STREAM_SCALE = 0.5          # stream mai mic în browser
MAX_STREAM_WIDTH = 960      # limită pentru stream
STREAM_JPEG_QUALITY = 82
STREAM_MAX_FPS = 15

# Optional: maschează watermark (jos) ca să nu “murdărească” lanes
DRAW_WATERMARK_MASK = True
IGNORE_BOTTOM_RATIO = 0.18

# ===================== GLOBALS (Flask) =====================
output_frame = None        # frame complet (nu îl copiem pentru stream)
stream_frame = None        # frame mic pentru browser
lock = threading.Lock()

stats = {"frames": 0, "tracked": 0, "avg_speed_kmh": 0.0, "signs": 0, "road_type": ROAD_TYPE}

INDEX_HTML = """
<!DOCTYPE html>
<html lang="ro">
<head>
  <meta charset="utf-8"/>
  <title>Traffic Simulator</title>
  <style>
    body { background:#111; color:#ddd; font-family:Arial; text-align:center; margin:0; }
    .wrap { max-width:1200px; margin:0 auto; padding:16px; }
    img { width:100%; max-width:1200px; border:3px solid #222; border-radius:10px; }
    .row { display:flex; gap:10px; justify-content:center; flex-wrap:wrap; margin-top:10px; }
    .card { background:#222; padding:10px 16px; border-radius:10px; min-width:220px; }
    .big { font-size:22px; font-weight:bold; }
  </style>
</head>
<body>
<div class="wrap">
  <h1>🚦 Traffic Simulator</h1>
  <p style="opacity:.85;margin-top:-6px;">
    ROAD_TYPE: <b id="rt"></b> | stream: <code>/video_feed</code> | stats: <code>/stats</code>
  </p>
  <img src="/video_feed" />
  <div class="row">
    <div class="card"><div>Frames</div><div class="big" id="frames">0</div></div>
    <div class="card"><div>Tracked</div><div class="big" id="tracked">0</div></div>
    <div class="card"><div>Avg speed (km/h)</div><div class="big" id="avg">0.0</div></div>
    <div class="card"><div>Signs/frame</div><div class="big" id="signs">0</div></div>
  </div>
</div>
<script>
async function tick(){
  try{
    const r = await fetch("/stats");
    const s = await r.json();
    document.getElementById("frames").innerText = s.frames ?? 0;
    document.getElementById("tracked").innerText = s.tracked ?? 0;
    document.getElementById("avg").innerText = (s.avg_speed_kmh ?? 0).toFixed(1);
    document.getElementById("signs").innerText = s.signs ?? 0;
    document.getElementById("rt").innerText = s.road_type ?? "";
  }catch(e){}
}
setInterval(tick, 500);
tick();
</script>
</body>
</html>
"""

# ===================== HELPERS =====================
def estimate_speed_m_s(prev_pos, cur_pos, dt):
    if prev_pos is None or cur_pos is None or dt <= 0:
        return 0.0
    dist_px = np.hypot(cur_pos[0] - prev_pos[0], cur_pos[1] - prev_pos[1])
    meters = dist_px / max(PIXELS_PER_METER, 1e-6)
    return meters / dt

def detect_traffic_light_state(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255))
    red2 = cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    green = cv2.inRange(hsv, (40, 50, 50), (90, 255, 255))
    yellow = cv2.inRange(hsv, (15, 100, 100), (35, 255, 255))

    k = np.ones((3, 3), np.uint8)
    red = cv2.morphologyEx(red1 | red2, cv2.MORPH_OPEN, k)
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, k)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, k)

    if cv2.countNonZero(red) > 200:
        return "RED"
    if cv2.countNonZero(green) > 200:
        return "GREEN"
    if cv2.countNonZero(yellow) > 150:
        return "YELLOW"
    return "UNKNOWN"

def detect_crosswalk_strips(frame):
    H, W = frame.shape[:2]
    roi_y = int(H * 0.62)
    roi = frame[roi_y:H, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    strips = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 60 and h > 6 and w * h > 450:
            strips.append((x, y + roi_y, w, h))
    return strips

def detect_lanes_clean(frame):
    h, w = frame.shape[:2]
    roi_y1 = int(h * 0.60)
    roi_y2 = int(h * 0.90)
    roi = frame[roi_y1:roi_y2, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=90,
        minLineLength=80,
        maxLineGap=60
    )

    out = []
    if lines is None:
        return out

    for l in lines:
        x1, y1, x2, y2 = l[0]
        angle = abs(np.degrees(np.arctan2((y2 - y1), (x2 - x1 + 1e-6))))
        if angle < 20 or angle > 80:
            continue
        out.append((x1, y1 + roi_y1, x2, y2 + roi_y1))
    return out

def _scale_params(W, H):
    s = max(0.6, min(2.0, (W * H) / (1920 * 1080)))
    font = 0.75 * (s ** 0.5)
    thick = int(max(2, 2 * (s ** 0.5)))
    return font, thick

def draw_label(frame, text, x, y, color=(255, 255, 255), bg=(0, 0, 0), font_scale=0.8, thickness=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    x1, y1 = max(0, x - pad), max(0, y - th - pad)
    x2, y2 = min(frame.shape[1] - 1, x + tw + pad), min(frame.shape[0] - 1, y + pad)
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg, -1)
    cv2.putText(frame, text, (x, y), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

def clamp_box(x, y, w, h, W, H):
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return x, y, w, h

# ===================== PROCESSOR =====================
class TrafficProcessor:
    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        ok, first = self.cap.read()
        if not ok or first is None:
            raise RuntimeError("Cannot read first frame.")
        self.h, self.w = first.shape[:2]
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.model = YOLO("yolov8n.pt")  # mai ușor (mai puțină memorie)
        self.tracker = DeepSort(max_age=MAX_AGE, n_init=N_INIT)

        self.writer = cv2.VideoWriter(
            OUTPUT_VIDEO,
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (self.w, self.h)
        )
        if not self.writer.isOpened():
            raise RuntimeError("Cannot open VideoWriter.")

        self.prev_positions = {}
        self.speed_hist = {}
        self.rows = []
        self.events = []
        self.last_time = time.time()

    def _push_speed(self, tid, kmh):
        dq = self.speed_hist.get(tid)
        if dq is None:
            dq = deque(maxlen=SPEED_SMOOTH_N)
            self.speed_hist[tid] = dq
        dq.append(float(kmh))
        return float(np.mean(dq)) if len(dq) else float(kmh)

    def process(self):
        global output_frame, stream_frame, stats

        frame_id = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            frame_id += 1

            if frame.shape[1] != self.w or frame.shape[0] != self.h:
                frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)

            # mask watermark (optional)
            if DRAW_WATERMARK_MASK:
                H, W = frame.shape[:2]
                y0 = int(H * (1 - IGNORE_BOTTOM_RATIO))
                frame[y0:H, :] = cv2.GaussianBlur(frame[y0:H, :], (31, 31), 0)

            now = time.time()
            dt = now - self.last_time
            self.last_time = now

            H, W = frame.shape[:2]
            font_scale, thick = _scale_params(W, H)

            # classic CV
            tl_state = "N/A"
            if ENABLE_TRAFFIC_LIGHT:
                tl_state = detect_traffic_light_state(frame)

            strips = detect_crosswalk_strips(frame)
            lanes = detect_lanes_clean(frame)

            for x1, y1, x2, y2 in lanes:
                cv2.line(frame, (x1, y1), (x2, y2), (235, 235, 235), thick)

            for (x, y, w, h) in strips:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), thick)

            # ================= YOLO on smaller infer frame =================
            iw = max(320, int(W * INFER_SCALE))
            ih = max(320, int(H * INFER_SCALE))

            try:
                infer = cv2.resize(frame, (iw, ih), interpolation=cv2.INTER_AREA)
            except Exception:
                # dacă nu poate aloca, sari peste frame
                continue

            sx = W / float(iw)
            sy = H / float(ih)

            result = self.model(infer, conf=CONF_TH, verbose=False)[0]

            ds_dets = []
            signs_count = 0

            if result.boxes is not None and len(result.boxes) > 0:
                for b in result.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    conf = float(b.conf[0])
                    cls = int(b.cls[0])
                    name = self.model.names.get(cls, str(cls))

                    if name not in KEEP_CLASSES:
                        continue

                    # scale back to original coords
                    x1 = int(x1 * sx); y1 = int(y1 * sy)
                    x2 = int(x2 * sx); y2 = int(y2 * sy)

                    w_box = x2 - x1
                    h_box = y2 - y1
                    if w_box <= 0 or h_box <= 0:
                        continue

                    if name in {"stop sign", "yield sign", "traffic sign"}:
                        signs_count += 1

                    ds_dets.append(([x1, y1, w_box, h_box], conf, name))

            tracks = self.tracker.update_tracks(ds_dets, frame=frame)

            tracked_ids = 0
            speeds_list = []

            # HUD (lizibil)
            draw_label(frame, f"ROAD: {ROAD_TYPE}", 10, 30, font_scale=font_scale + 0.2, thickness=thick)
            draw_label(frame, f"Speed limit: {SPEED_LIMIT} km/h", 10, 65, font_scale=font_scale, thickness=thick)
            draw_label(frame, f"Semafor: {tl_state}", 10, 100, font_scale=font_scale, thickness=thick)
            draw_label(frame, f"Signs/frame: {signs_count}", 360, 65, font_scale=font_scale, thickness=thick)

            for tr in tracks:
                if not tr.is_confirmed():
                    continue

                tid = tr.track_id
                x, y, w_box, h_box = map(int, tr.to_ltwh())
                x, y, w_box, h_box = clamp_box(x, y, w_box, h_box, W, H)
                cx = x + w_box // 2
                cy = y + h_box // 2
                cls_name = tr.get_det_class()

                prev = self.prev_positions.get(tid)

                direction = "STRAIGHT"
                if prev is not None:
                    dx = cx - prev[0]
                    if dx > 6:
                        direction = "RIGHT"
                    elif dx < -6:
                        direction = "LEFT"

                m_s = estimate_speed_m_s(prev, (cx, cy), dt)
                kmh_raw = m_s * 3.6
                kmh = self._push_speed(tid, kmh_raw)

                speeds_list.append(kmh)
                self.prev_positions[tid] = (cx, cy)

                is_vehicle = cls_name in {"car", "truck", "bus", "motorbike", "bicycle"}
                is_person = cls_name == "person"
                is_sign = cls_name in {"stop sign", "yield sign", "traffic sign"}

                if is_vehicle:
                    color = (0, 255, 0)
                elif is_person:
                    color = (255, 255, 0)
                elif is_sign:
                    color = (0, 0, 255)
                else:
                    color = (200, 200, 200)

                cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), color, thick)

                # label compact + lizibil
                if is_vehicle:
                    label = f"ID {tid}  {int(kmh)} km/h"
                elif is_person:
                    label = f"ID {tid}  PERSON"
                else:
                    label = f"ID {tid}"

                draw_label(frame, label, x, max(20, y - 8), font_scale=font_scale, thickness=thick)

                if is_vehicle and direction != "STRAIGHT":
                    draw_label(frame, direction, x, min(H - 5, y + h_box + 22),
                               color=(0, 255, 255), font_scale=font_scale, thickness=thick)

                # events + risk
                risk = 0
                if is_vehicle and kmh > SPEED_LIMIT:
                    risk += 2
                    self.events.append({"frame": frame_id, "id": tid, "event": "speeding", "speed_kmh": float(kmh)})
                    draw_label(frame, "SPEEDING!", x, max(40, y - 40), color=(0, 0, 255),
                               font_scale=font_scale, thickness=thick)

                if is_vehicle and ENABLE_TRAFFIC_LIGHT and tl_state == "RED" and kmh > 5:
                    risk += 3
                    self.events.append({"frame": frame_id, "id": tid, "event": "red_light_moving", "speed_kmh": float(kmh)})
                    draw_label(frame, "RED LIGHT!", x, max(60, y - 60), color=(0, 0, 255),
                               font_scale=font_scale, thickness=thick)

                if is_vehicle and direction != "STRAIGHT":
                    risk += 1

                if is_person and strips:
                    for (sx0, sy0, sw, sh) in strips:
                        if sx0 <= cx <= sx0 + sw and sy0 <= cy <= sy0 + sh:
                            risk += 2
                            self.events.append({"frame": frame_id, "id": tid, "event": "pedestrian_on_crosswalk"})
                            draw_label(frame, "PEDESTRIAN", x, max(40, y - 40), color=(255, 255, 0),
                                       font_scale=font_scale, thickness=thick)
                            break

                if (is_vehicle or is_person) and risk > 0:
                    risk_color = (0, 0, 255) if risk >= 3 else (0, 255, 255)
                    draw_label(frame, f"RISK {risk}", x, max(80, y - 80), color=risk_color,
                               font_scale=font_scale, thickness=thick)

                self.rows.append({
                    "frame": frame_id, "id": tid, "class": cls_name,
                    "cx": cx, "cy": cy, "x": x, "y": y, "w": w_box, "h": h_box,
                    "speed_kmh": float(kmh), "direction": direction, "road_type": ROAD_TYPE
                })

                tracked_ids += 1

            avg_speed = float(np.mean(speeds_list)) if speeds_list else 0.0
            stats["frames"] = frame_id
            stats["tracked"] = tracked_ids
            stats["avg_speed_kmh"] = avg_speed
            stats["signs"] = signs_count
            stats["road_type"] = ROAD_TYPE

            draw_label(frame, f"Tracked: {tracked_ids}", 360, 30, font_scale=font_scale, thickness=thick)
            draw_label(frame, f"Avg speed: {avg_speed:.1f} km/h", 360, 100, font_scale=font_scale, thickness=thick)

            # write output video
            self.writer.write(frame)

            # prepare stream frame (small, low memory)
            target_w = min(MAX_STREAM_WIDTH, int(W * STREAM_SCALE))
            target_h = int(target_w * (H / W))
            try:
                small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            except Exception:
                small = None

            with lock:
                output_frame = frame          # no copy
                stream_frame = small          # small buffer for browser

        self.cap.release()
        self.writer.release()
        pd.DataFrame(self.rows).to_csv(CSV_ALL, index=False)
        pd.DataFrame(self.events).to_csv(CSV_EVENTS, index=False)
        print("✅ Processing finished. CSV & video saved.")

# ===================== FLASK =====================
app = Flask(__name__)

@app.route("/")
def index():
    return render_template_string(INDEX_HTML)

def gen():
    global stream_frame
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), STREAM_JPEG_QUALITY]
    last_sent = 0.0
    min_dt = 1.0 / max(1, STREAM_MAX_FPS)

    while True:
        now = time.time()
        if now - last_sent < min_dt:
            time.sleep(0.002)
            continue
        last_sent = now

        with lock:
            frame = stream_frame  # NO copy

        if frame is None:
            time.sleep(0.01)
            continue

        ok, encoded = cv2.imencode(".jpg", frame, encode_params)
        if not ok:
            continue

        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
               encoded.tobytes() + b'\r\n')

@app.route("/video_feed")
def video_feed():
    return Response(stream_with_context(gen()),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stats")
def get_stats():
    return jsonify(stats)

# ===================== MAIN =====================
if __name__ == "__main__":
    tp = TrafficProcessor(VIDEO_PATH)
    threading.Thread(target=tp.process, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True)
