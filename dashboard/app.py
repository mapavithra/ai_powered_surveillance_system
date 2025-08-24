#!/usr/bin/env python3
"""
Integrated Abandoned Object + Weapon Detection
YOLO + ByteTrack for abandonment
YOLO (trained) for weapon detection
Flask dashboard provides events via /events and playable clips via /watch/<file>
"""

import cv2
import time
import math
import argparse
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, Deque, Tuple, Optional
import threading
from flask import Flask, render_template, jsonify, send_from_directory, abort
import os

from ultralytics import YOLO

# ----------------------------
# Tracking States
# ----------------------------

@dataclass
class TrackState:
    track_id: int
    cls: int
    label: str
    last_pos: Tuple[float, float] = (0.0, 0.0)
    pos_hist: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=30))
    t_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=30))
    last_seen_ts: float = 0.0

    def update(self, cx: float, cy: float, ts: float):
        self.last_pos = (cx, cy)
        self.pos_hist.append((cx, cy))
        self.t_hist.append(ts)
        self.last_seen_ts = ts

    def avg_speed(self) -> float:
        if len(self.pos_hist) < 2:
            return 0.0
        dist_sum = 0.0
        time_sum = 0.0
        for i in range(1, len(self.pos_hist)):
            x1, y1 = self.pos_hist[i - 1]
            x2, y2 = self.pos_hist[i]
            dt = self.t_hist[i] - self.t_hist[i - 1]
            if dt <= 0:
                continue
            dist_sum += math.hypot(x2 - x1, y2 - y1)
            time_sum += dt
        return dist_sum / time_sum if time_sum > 0 else 0.0


@dataclass
class ObjectAssocState(TrackState):
    static_since_ts: Optional[float] = None
    is_static: bool = False
    proximity_hist: Dict[int, Deque[Tuple[float, float]]] = field(
        default_factory=lambda: defaultdict(lambda: deque(maxlen=90))
    )
    owner_id: Optional[int] = None
    owner_locked_ts: Optional[float] = None
    abandoned_ts: Optional[float] = None


# ----------------------------
# Abandoned Detector
# ----------------------------

class AbandonedDetector:
    def __init__(
        self,
        object_model_path="yolov8n.pt",
        weapon_model_path="D:\\hwell\\ai_surveillance_system\\weapon\\runs\\detect\\weapon_detect\\weights\\best.pt",
        conf=0.35,
        iou=0.5,
        device=None,
        speed_static_thresh_px_s=15.0,
        static_min_duration_s=8.0,
        owner_bind_window_s=6.0,
        owner_far_dist_px=180.0,
        owner_far_min_duration_s=5.0,
        draw=True,
    ):
        self.obj_model = YOLO(object_model_path)    # persons + bags
        self.weapon_model = YOLO(weapon_model_path) # trained for weapons
        self.conf = conf
        self.iou = iou
        self.device = device
        self.draw = draw

        # Class indices
        self.CLS_PERSON = None
        self.CLS_OBJECTS = set()
        self._init_classes()

        # Thresholds
        self.speed_static_thresh_px_s = speed_static_thresh_px_s
        self.static_min_duration_s = static_min_duration_s
        self.owner_bind_window_s = owner_bind_window_s
        self.owner_far_dist_px = owner_far_dist_px
        self.owner_far_min_duration_s = owner_far_min_duration_s

        # State
        self.persons: Dict[int, TrackState] = {}
        self.objects: Dict[int, ObjectAssocState] = {}
        self.frame_buffer = deque(maxlen=150)  # ~5s @ 30 FPS
        self.fps = 30.0  # set in run()

        # weapon de-duplication (id -> last_logged_ts)
        self.weapon_last_logged: Dict[str, float] = {}
        self.weapon_cooldown_s = 5.0  # only log a weapon id again if seen after cooldown

    def _init_classes(self):
        names = self.obj_model.model.names if hasattr(self.obj_model, "model") else self.obj_model.names
        for idx, name in names.items():
            if name == "person":
                self.CLS_PERSON = idx
            if name in {"backpack", "handbag", "suitcase"}:
                self.CLS_OBJECTS.add(idx)

    @staticmethod
    def _centroid(xyxy):
        x1, y1, x2, y2 = map(float, xyxy)
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    @staticmethod
    def _dist(p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _update_person(self, tid, cls, label, cx, cy, ts):
        st = self.persons.get(tid)
        if st is None:
            st = TrackState(track_id=tid, cls=cls, label=label)
            self.persons[tid] = st
        st.update(cx, cy, ts)

    def _update_object(self, tid, cls, label, cx, cy, ts):
        st = self.objects.get(tid)
        if st is None:
            st = ObjectAssocState(track_id=tid, cls=cls, label=label)
            self.objects[tid] = st
        st.update(cx, cy, ts)
        return st

    def _update_abandon_state(self, obj: ObjectAssocState, ts: float):
        avg_speed = obj.avg_speed()
        if obj.is_static:
            if avg_speed > self.speed_static_thresh_px_s:
                obj.is_static = False
                obj.static_since_ts = None
        else:
            if avg_speed <= self.speed_static_thresh_px_s:
                if obj.static_since_ts is None:
                    obj.static_since_ts = ts
                elif ts - obj.static_since_ts >= self.static_min_duration_s:
                    obj.is_static = True

        for pid, person in list(self.persons.items()):
            d = self._dist(obj.last_pos, person.last_pos)
            obj.proximity_hist[pid].append((ts, d))

        if obj.is_static and obj.owner_id is None:
            self._bind_owner_if_applicable(obj, ts)

        if obj.is_static and obj.owner_id is not None:
            owner = self.persons.get(obj.owner_id)
            if owner is None or self._dist(obj.last_pos, owner.last_pos) > self.owner_far_dist_px:
                if obj.abandoned_ts is None:
                    obj.abandoned_ts = ts
            else:
                obj.abandoned_ts = None

    def _bind_owner_if_applicable(self, obj: ObjectAssocState, ts: float):
        best_id, best_score = None, float("inf")
        window_start = ts - self.owner_bind_window_s
        for pid, dq in obj.proximity_hist.items():
            distances = [d for (t, d) in dq if t >= window_start]
            if not distances:
                continue
            median_d = float(np.median(np.array(distances)))
            if median_d < best_score:
                best_score = median_d
                best_id = pid
        if best_id is not None:
            obj.owner_id = best_id
            obj.owner_locked_ts = ts

    def _is_abandoned(self, obj: ObjectAssocState, ts: float):
        return (
            obj.is_static
            and obj.abandoned_ts is not None
            and (ts - obj.abandoned_ts) >= self.owner_far_min_duration_s
        )

    def _draw(self, frame, obj_boxes, person_boxes, weapon_boxes, obj_states, person_states):
        # Draw persons
        for (xyxy, tid) in person_boxes:
            x1, y1, x2, y2 = map(int, xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
            cv2.putText(frame, f"ID{tid}: person", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Draw objects
        for (xyxy, tid) in obj_boxes:
            st = obj_states.get(int(tid))
            if st is None:
                continue
            x1, y1, x2, y2 = map(int, xyxy)
            color, status = (0, 200, 255), "moving"
            if st.is_static:
                color, status = (0, 255, 0), "static"
            if self._is_abandoned(st, st.last_seen_ts):
                color, status = (0, 0, 255), "ABANDONED"
            label = f"ID{tid}: {st.label} | {status}"
            if st.owner_id:
                label += f" | owner {st.owner_id}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Draw weapons
        for xyxy, cls_name, conf, w_id in weapon_boxes:
            x1, y1, x2, y2 = map(int, xyxy)
            label = f"{cls_name} {conf:.2f} | {w_id}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        return frame

    @staticmethod
    def _box_id(cls_name: str, xyxy, grid: int = 16) -> str:
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        x1 = (x1 // grid) * grid
        y1 = (y1 // grid) * grid
        x2 = (x2 // grid) * grid
        y2 = (y2 // grid) * grid
        return f"{cls_name}_{x1}_{y1}_{x2}_{y2}"

    def run(self, source=0, save_path=None, tracker_cfg="bytetrack.yaml", show=True):
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source {source}")

        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width, height = int(cap.get(3)), int(cap.get(4))
        writer = None
        if save_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_path, fourcc, self.fps, (width, height))

        if show:
            cv2.namedWindow("Abandonment + Object Detection", cv2.WINDOW_NORMAL)

        results_stream = self.obj_model.track(
            source=source, stream=True, conf=self.conf, iou=self.iou,
            tracker=tracker_cfg, persist=True, verbose=False
        )

        for result in results_stream:
            frame = result.orig_img.copy()
            ts = time.time()
            self.frame_buffer.append(frame.copy())  # buffer the frame

            boxes = result.boxes
            person_boxes, obj_boxes = [], []
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().numpy().tolist()
                clss = boxes.cls.int().cpu().numpy().tolist()
                xyxys = boxes.xyxy.cpu().numpy().tolist()
                for xyxy, tid, cls in zip(xyxys, ids, clss):
                    if cls == self.CLS_PERSON:
                        cx, cy = self._centroid(xyxy)
                        self._update_person(tid, cls, "person", cx, cy, ts)
                        person_boxes.append((xyxy, tid))
                    elif cls in self.CLS_OBJECTS:
                        cx, cy = self._centroid(xyxy)
                        st = self._update_object(tid, cls, result.names[int(cls)], cx, cy, ts)
                        self._update_abandon_state(st, ts)
                        obj_boxes.append((xyxy, tid))
                        # Abandoned object logging (dedup per track)
                        if self._is_abandoned(st, st.last_seen_ts):
                            if not hasattr(st, "logged_abandoned") or not st.logged_abandoned:
                                video_filename = save_event_clip(list(self.frame_buffer), self.fps)
                                log_event(
                                    "Abandoned Object",
                                    f"Object ID {tid} ({st.label})",
                                    video_filename=video_filename,
                                    event_id=f"obj_{tid}"
                                )
                                st.logged_abandoned = True
                        else:
                            st.logged_abandoned = False

            # Weapon detection (on same frame)
            weapon_results = self.weapon_model(frame, conf=0.75, verbose=False)
            weapon_boxes = []
            for det in weapon_results[0].boxes:
                xyxy = det.xyxy.cpu().numpy().flatten().tolist()
                conf = float(det.conf.cpu().numpy())
                cls_id = int(det.cls.cpu().numpy())
                cls_name = self.weapon_model.names[cls_id]

                # Stable ID and cooldown-based dedup
                w_id = self._box_id(cls_name, xyxy, grid=16)
                last_ts = self.weapon_last_logged.get(w_id, 0.0)
                if ts - last_ts >= self.weapon_cooldown_s:
                    # --- Collect a few frames after detection ---
                    post_frames = []
                    # NOTE: don't advance the main cap here; we only use the model's stream frames.
                    # Just save buffered frames to ensure we have a valid clip.
                    
                    # frames_to_save = list(self.frame_buffer)
                    # video_filename = save_event_clip(frames_to_save, self.fps)
                    # log_event(
                    #     "Weapon Detected",
                    #     f"{cls_name} ({conf:.2f})",
                    #     video_filename=video_filename,
                    #     event_id=w_id
                    # )
                    snapshot_filename = save_event_snapshot(frame, output_dir=SNAPSHOT_DIR)
                    log_event(
                        "Weapon Detected",
                        f"{cls_name} ({conf:.2f})",
                        snapshot_filename=snapshot_filename,
                        event_id=w_id
                    )

                    self.weapon_last_logged[w_id] = ts

                weapon_boxes.append((xyxy, cls_name, conf, w_id))

            if self.draw:
                frame = self._draw(frame, obj_boxes, person_boxes, weapon_boxes, self.objects, self.persons)

            if writer:
                writer.write(frame)
            if show:
                cv2.imshow("Abandonment + Object Detection", frame)
                if cv2.waitKey(1) & 0xFF in [27, ord("q")]:
                    break

        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()


# ----------------------------
# CLI
# ----------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="Video source (file/webcam index)")
    p.add_argument("--save", default=None, help="Output video file")
    return p.parse_args()


# --- Dashboard Setup ---
dashboard_events = []
dashboard_lock = threading.Lock()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLIPS_DIR = os.path.join(BASE_DIR, "event_clips")
THUMBS_DIR = os.path.join(CLIPS_DIR, "thumbs")
os.makedirs(THUMBS_DIR, exist_ok=True)

# Flask app for dashboard
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

@app.route("/")
def dashboard():
    return render_template("dashboard.html")

@app.route("/events")
def events():
    with dashboard_lock:
        return jsonify(list(dashboard_events))

# Serve video files saved under event_clips/
@app.route("/video/<path:filename>")
def video(filename):
    # Only allow files from event_clips
    safe_path = os.path.join(CLIPS_DIR, filename)
    if not os.path.isfile(safe_path):
        abort(404)
    return send_from_directory(CLIPS_DIR, filename)

# Simple watch page with HTML5 video player
@app.route("/watch/<path:filename>")
def watch(filename):
    # exists?
    if not os.path.isfile(os.path.join(CLIPS_DIR, filename)):
        abort(404)
    return render_template("watch.html", filename=filename)

# Generate/serve thumbnail for a given clip (first frame)
@app.route("/thumb/<path:filename>")
def thumb(filename):
    # filename: e.g., "event_20250101_120000.mp4"
    stem, ext = os.path.splitext(filename)
    thumb_name = f"{stem}.jpg"
    thumb_path = os.path.join(THUMBS_DIR, thumb_name)
    clip_path = os.path.join(CLIPS_DIR, filename)

    if os.path.isfile(thumb_path):
        return send_from_directory(THUMBS_DIR, thumb_name)

    if not os.path.isfile(clip_path):
        abort(404)

    cap = cv2.VideoCapture(clip_path)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        abort(404)

    cv2.imwrite(thumb_path, frame)
    return send_from_directory(THUMBS_DIR, thumb_name)

def run_dashboard():
    # host=0.0.0.0 so you can open from other device if needed; keep debug False.
    app.run(port=5000, debug=False, use_reloader=False, host="0.0.0.0")


# --- Utility: log events ---
# def log_event(event_type, details, video_filename=None, event_id=None):
#     with dashboard_lock:
#         dashboard_events.append({
#             "time": time.strftime("%Y-%m-%d %H:%M:%S"),
#             "type": event_type,
#             "id": event_id,
#             "details": details,
#             # store only the file name (e.g. "event_....mp4")
#             "video": video_filename,
#         })
#         if len(dashboard_events) > 100:
#             dashboard_events.pop(0)
def log_event(event_type, details, video_filename=None, snapshot_filename=None, event_id=None):
    with dashboard_lock:
        dashboard_events.append({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": event_type,
            "id": event_id,
            "details": details,
            "video": video_filename,
            "snapshot": snapshot_filename,
        })
        if len(dashboard_events) > 100:
            dashboard_events.pop(0)


SNAPSHOT_DIR = os.path.join(CLIPS_DIR, "snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

@app.route("/snapshot/<path:filename>")
def snapshot(filename):
    safe_path = os.path.join(SNAPSHOT_DIR, filename)
    if not os.path.isfile(safe_path):
        abort(404)
    return send_from_directory(SNAPSHOT_DIR, filename)

def save_event_snapshot(frame, output_dir="event_clips/snapshots"):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"weapon_{timestamp}.jpg"
    full_path = os.path.join(output_dir, filename)
    cv2.imwrite(full_path, frame)
    return filename


def save_event_clip(frames, fps, output_dir="event_clips"):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"event_{timestamp}.mp4"
    full_path = os.path.join(output_dir, filename)

    if not frames:
        return None

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Keep MP4; widely supported by browsers
    writer = cv2.VideoWriter(full_path, fourcc, fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()

    # Optionally pre-make thumbnail so first load is instant
    try:
        cap = cv2.VideoCapture(full_path)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            os.makedirs(os.path.join(output_dir, "thumbs"), exist_ok=True)
            cv2.imwrite(os.path.join(output_dir, "thumbs", f"event_{timestamp}.jpg"), frame)
    except Exception:
        pass

    # Return only the file name; routes map it under /video and /watch
    return filename


def main():
    # Start dashboard in a background thread
    threading.Thread(target=run_dashboard, daemon=True).start()
    args = parse_args()
    det = AbandonedDetector()
    det.run(source=args.source, save_path=args.save)


if __name__ == "__main__":
    main()
