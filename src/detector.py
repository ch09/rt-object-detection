# src/detector.py
from typing import List, Optional
import numpy as np
from ultralytics import YOLO

class Detection:
    """
    A simple container for one detection.
    """
    __slots__ = ("xyxy", "conf", "cls", "label")
    def __init__(self, xyxy: np.ndarray, conf: float, cls: int, label: str):
        self.xyxy = xyxy  # [x1, y1, x2, y2]
        self.conf = conf
        self.cls = cls
        self.label = label

class YoloDetector:
    def __init__(self, model_path: str = "yolov8n.pt", device: Optional[str] = None, imgsz: int = 640):
        """
        model_path: .pt or .onnx (Ultralytics will adapt).
        device: 'cpu', 'cuda', or None (auto).
        imgsz: inference size (square).
        """
        self.model = YOLO(model_path)
        self.device = device
        self.imgsz = imgsz
        self.names = self.model.names if hasattr(self.model, "names") else {}

    def infer(self, frame_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> List[Detection]:
        """Run inference on a single BGR frame. Returns a list of Detection."""
        res = self.model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False
        )
        detections: List[Detection] = []
        if not res:
            return detections
        r = res[0]
        if r.boxes is None:
            return detections
        boxes = r.boxes.xyxy.cpu().numpy()  # (N,4)
        confs = r.boxes.conf.cpu().numpy()  # (N,)
        clss = r.boxes.cls.cpu().numpy().astype(int)  # (N,)
        for i in range(len(boxes)):
            c = int(clss[i])
            label = self.names.get(c, str(c))
            detections.append(Detection(xyxy=boxes[i], conf=float(confs[i]), cls=c, label=label))
        return detections
