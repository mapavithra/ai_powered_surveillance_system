#!/usr/bin/env python3
"""
Object Abandonment Detection Only
YOLOv8 + ByteTrack
Input: Video file from laptop path
Output: Displays video with abandonment alerts
"""

import cv2
import time
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, Deque, Tuple, Optional
import numpy as np
from ultralytics import YOLO

# ----------------------------
# Tracking State Classes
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
# Abandonment Detector
# ----------------------------

class AbandonedDetector:
    def __init__(
        self,
        object_model_path="yolov8n.pt",
        conf=0.35,
        iou=0.5,
        speed_static_thresh_px_s=15.0,
        static_min_duration_s=8.0,
        owner_bind_window_s=6.0,
        owner_far_dist_px=180.0,
        owner_far_min_duration_s=5.0,
    ):
        self.obj_model = YOLO(object_model_path)
        self.conf = conf
        self.iou = iou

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

    def run(self, source="D:/video/test_video.mp4", tracker_cfg="bytetrack.yaml"):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source {source}")

        results_stream = self.obj_model.track(
            source=source, stream=True, conf=self.conf, iou=self.iou,
            tracker=tracker_cfg, persist=True, verbose=False
        )

        for result in results_stream:
            frame = result.orig_img.copy()
            ts = time.time()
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

                        # Draw
                        x1, y1, x2, y2 = map(int, xyxy)
                        color, status = (0, 200, 255), "moving"
                        if st.is_static:
                            color, status = (0, 255, 0), "static"
                        if self._is_abandoned(st, st.last_seen_ts):
                            color, status = (0, 0, 255), "ABANDONED"
                        label = f"ID{tid}: {st.label} | {status}"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, label, (x1, y1 - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            # Show output
            cv2.imshow("Object Abandonment Detection", frame)
            if cv2.waitKey(1) & 0xFF in [27, ord("q")]:
                break

        cap.release()
        cv2.destroyAllWindows()


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    video_path = "C:\\Users\\mapav\\Downloads\\Abandoned Object Detection.mp4"  # change to your laptop path
    det = AbandonedDetector()
    det.run(source=video_path)
