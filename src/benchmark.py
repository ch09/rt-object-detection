# src/benchmark.py
import time
import cv2
import argparse
from detector import YoloDetector

def main():
    ap = argparse.ArgumentParser(description="Throughput benchmark (no display)")
    ap.add_argument("--source", type=str, required=True, help="Video file path")
    ap.add_argument("--model", type=str, default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--frames", type=int, default=500)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    det = YoloDetector(model_path=args.model, device=args.device, imgsz=args.imgsz)

    # Warmup
    for _ in range(args.warmup):
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        det.infer(frame, conf=args.conf, iou=args.iou)

    # Measure
    count = 0
    start = time.time()
    while count < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        _ = det.infer(frame, conf=args.conf, iou=args.iou)
        count += 1
    total = time.time() - start
    fps = count / total if total > 0 else 0.0
    print(f"[BENCH] Frames: {count} | Time: {total:.3f}s | FPS: {fps:.1f}")

    cap.release()

if __name__ == "__main__":
    main()
