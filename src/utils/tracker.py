# src/utils/tracker.py
"""
A minimal IOU-based tracker with greedy matching.
- Assigns integer IDs to detections per frame.
- Not as robust as SORT/DeepSORT/ByteTrack, but dependency-free and fast.
"""
from typing import List, Tuple, Dict
import numpy as np

def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

class Track:
    __slots__ = ("id", "bbox", "cls", "label", "conf", "ttl")
    def __init__(self, tid: int, bbox: np.ndarray, cls: int, label: str, conf: float, ttl: int = 10):
        self.id = tid
        self.bbox = bbox.copy()
        self.cls = cls
        self.label = label
        self.conf = conf
        self.ttl = ttl  # frames until deletion if not matched

class IOUTracker:
    def __init__(self, iou_thresh: float = 0.3, max_ttl: int = 15):
        self.iou_thresh = iou_thresh
        self.max_ttl = max_ttl
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1

    def update(self, detections: List[Tuple[np.ndarray, int, str, float]]) -> List[Track]:
        """
        detections: list of (bbox(xyxy), cls, label, conf)
        Returns active tracks after update.
        """
        # Decrease TTL for all
        for t in self.tracks.values():
            t.ttl -= 1

        unmatched_dets = set(range(len(detections)))
        # Greedy matching: for each track, find best det of same class with max IOU
        for tid, tr in list(self.tracks.items()):
            best_iou, best_j = 0.0, None
            for j in list(unmatched_dets):
                bbox, cls, label, conf = detections[j]
                if cls != tr.cls:
                    continue
                iou_val = iou(tr.bbox, bbox)
                if iou_val > best_iou:
                    best_iou, best_j = iou_val, j
            if best_j is not None and best_iou >= self.iou_thresh:
                bbox, cls, label, conf = detections[best_j]
                tr.bbox = bbox
                tr.cls = cls
                tr.label = label
                tr.conf = conf
                tr.ttl = self.max_ttl
                unmatched_dets.remove(best_j)

        # Create new tracks for unmatched detections
        for j in unmatched_dets:
            bbox, cls, label, conf = detections[j]
            t = Track(self.next_id, bbox, cls, label, conf, ttl=self.max_ttl)
            self.tracks[self.next_id] = t
            self.next_id += 1

        # Remove expired
        to_delete = [tid for tid, tr in self.tracks.items() if tr.ttl <= 0]
        for tid in to_delete:
            del self.tracks[tid]
        return list(self.tracks.values())
