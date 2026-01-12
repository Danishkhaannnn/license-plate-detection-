"""
Vehicle Detection and Tracking Module (no predefined line)
"""

import math
from typing import Dict, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


class VehicleTracker:
    def __init__(self, config):
        self.config = config
        self.model = YOLO(self.config.YOLO_MODEL_PATH)
        # {track_id: {"bbox":(x1,y1,x2,y2), "center":(cx,cy), "label":str,
        #             "first_seen_frame":int, "first_seen_s":float, "ocr_done":bool}}
        self.tracks: Dict[int, dict] = {}
        self.next_id = 1
        # tuneable thresholds
        self.max_center_dist = getattr(self.config, "TRACK_MAX_CENTER_DIST", 80)  # px
        self.max_iou_for_new = getattr(self.config, "TRACK_MAX_IOU_FOR_NEW", 0.3)
        self.max_age_frames = getattr(self.config, "TRACK_MAX_AGE_FRAMES", 30)  # delete if not seen for N frames

        # COCO id -> label
        self.id_to_name = self.config.VEHICLE_CLASS_NAMES

    @staticmethod
    def _center_of(box: Tuple[int, int, int, int]):
        x1, y1, x2, y2 = box
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    @staticmethod
    def _iou(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        iw = max(0, inter_x2 - inter_x1)
        ih = max(0, inter_y2 - inter_y1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        return inter / float(area_a + area_b - inter + 1e-6)

    def _assign(self, detections, tracks_alive):
        """
        Greedy nearest-center assign with an IOU sanity check.
        returns: list of (track_id, det)
        """
        assignments = []
        used_dets = set()
        for tid, t in tracks_alive.items():
            # choose nearest detection among unused
            best = None
            best_dist = 1e9
            for i, det in enumerate(detections):
                if i in used_dets:
                    continue
                cx, cy = det["center"]
                tx, ty = t["center"]
                d = math.hypot(cx - tx, cy - ty)
                if d < best_dist:
                    best_dist = d
                    best = (i, det)
            if best is None:
                continue
            i, det = best
            if best_dist <= self.max_center_dist:
                # also allow reassignment if IOU is reasonable (or track box is empty)
                if self._iou(det["bbox"], t["bbox"]) >= 0.01:
                    assignments.append((tid, det))
                    used_dets.add(i)
        # new tracks for remaining detections
        new_tracks = [det for i, det in enumerate(detections) if i not in used_dets]
        return assignments, new_tracks

    def update(self, frame, frame_idx: int, fps: float):
        """
        Run YOLO, update tracks, and return current track dict.
        """
        h, w = frame.shape[:2]
        results = self.model(frame, verbose=False, conf=self.config.YOLO_CONFIDENCE_THRESHOLD)
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for b in r.boxes:
                cls = int(b.cls[0])
                conf = float(b.conf[0])
                if cls not in self.config.VEHICLE_CLASSES:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(w - 1, x2); y2 = min(h - 1, y2)
                box = (x1, y1, x2, y2)
                detections.append({
                    "bbox": box,
                    "center": self._center_of(box),
                    "label": self.id_to_name.get(cls, "Vehicle"),
                    "conf": conf
                })

        # age tracks
        for t in self.tracks.values():
            t["age_since_seen"] = t.get("age_since_seen", 0) + 1

        # keep only alive
        alive = {tid: t for tid, t in self.tracks.items() if t.get("age_since_seen", 0) <= self.max_age_frames}

        # assign
        assigns, new_dets = self._assign(detections, alive)

        # apply assignments
        for tid, det in assigns:
            t = self.tracks[tid]
            t["bbox"] = det["bbox"]
            t["center"] = det["center"]
            t["label"] = det["label"]
            t["conf"] = det["conf"]
            t["age_since_seen"] = 0  # just seen

        # create new tracks
        for det in new_dets:
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                "bbox": det["bbox"],
                "center": det["center"],
                "label": det["label"],
                "conf": det["conf"],
                "first_seen_frame": frame_idx,
                "first_seen_s": (frame_idx / fps) if fps else 0.0,
                "ocr_done": False,
                "age_since_seen": 0
            }

        # drop dead tracks
        self.tracks = {tid: t for tid, t in self.tracks.items() if t.get("age_since_seen", 0) <= self.max_age_frames}
        return self.tracks
