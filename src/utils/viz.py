# src/utils/viz.py
from typing import Tuple
import cv2
import numpy as np

# Color palette
def color_for_id(i: int) -> Tuple[int, int, int]:
    np.random.seed(i + 12345)
    c = np.random.randint(60, 255, size=3).tolist()
    return int(c[0]), int(c[1]), int(c[2])

def draw_box(frame: np.ndarray, xyxy: np.ndarray, color=(0, 255, 0), thickness=2):
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

def draw_label(frame: np.ndarray, xyxy: np.ndarray, text: str, color=(0, 255, 0)):
    x1, y1, x2, y2 = map(int, xyxy)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y = max(0, y1 - 10)
    cv2.rectangle(frame, (x1, y - th - 6), (x1 + tw + 6, y), color, -1)
    cv2.putText(frame, text, (x1 + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

def draw_hud(frame: np.ndarray, fps: float, count: int, tracking: bool, saving: bool):
    txt = f"FPS: {fps:.1f}  Dets: {count}  Tracking: {'ON' if tracking else 'OFF'}  Rec: {'ON' if saving else 'OFF'}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (10, 10), (10 + tw + 10, 10 + th + 10), (0, 0, 0), -1)
    cv2.putText(frame, txt, (15, 10 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2, cv2.LINE_AA)
