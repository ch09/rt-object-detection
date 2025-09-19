# src/realtime.py
import cv2
import argparse
from detector import YoloDetector
from utils.viz import draw_box, draw_label, draw_hud, color_for_id
from utils.timer import FpsMeter
from utils.tracker import IOUTracker

def parse_args():
    ap = argparse.ArgumentParser(description="Real-Time Object Detection")
    ap.add_argument("--source", type=str, default="0",
                    help="Camera index (e.g., 0) or path to video file")
    ap.add_argument("--model", type=str, default="yolov8n.pt",
                    help="Model path (.pt or .onnx) or hub name")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference size")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--device", type=str, default=None, help="'cpu', 'cuda', or None(auto)")
    ap.add_argument("--mirror", action="store_true", help="Mirror display (selfie view)")
    ap.add_argument("--noshow", action="store_true", help="No GUI (useful for headless)")
    ap.add_argument("--save", action="store_true", help="Save output video to output.mp4")
    ap.add_argument("--track", action="store_true", help="Enable IOU-based tracking")
    return ap.parse_args()

def open_source(src: str):
    import os
    # If numeric, treat as camera index
    if src.isdigit():
        return cv2.VideoCapture(int(src)), None
    else:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {src}")
        return cap, src

def main():
    args = parse_args()

    cap, _ = open_source(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    det = YoloDetector(model_path=args.model, device=args.device, imgsz=args.imgsz)
    fpsm = FpsMeter(window=30)
    tracker = IOUTracker(iou_thresh=0.3, max_ttl=15)

    writer = None
    saving = args.save
    tracking = args.track
    show_hud = True

    print("[INFO] Press 'q' to quit | 't' toggle tracking | 's' toggle save | 'h' toggle HUD")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)

        fpsm.tick()
        dets = det.infer(frame, conf=args.conf, iou=args.iou)

        if tracking:
            det_pack = [(d.xyxy, d.cls, d.label, d.conf) for d in dets]
            tracks = tracker.update(det_pack)
            for t in tracks:
                color = color_for_id(t.id)
                draw_box(frame, t.bbox, color=color, thickness=2)
                text = f"{t.label}#{t.id} {t.conf*100:.0f}%"
                draw_label(frame, t.bbox, text, color=color)
        else:
            for d in dets:
                color = (0, 200, 0)
                draw_box(frame, d.xyxy, color=color, thickness=2)
                draw_label(frame, d.xyxy, f"{d.label} {d.conf*100:.0f}%", color=color)

        fps = fpsm.fps()
        if show_hud:
            draw_hud(frame, fps=fps, count=len(dets), tracking=tracking, saving=saving)

        if saving and writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(
                "output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h)
            )
        if writer:
            writer.write(frame)

        if not args.noshow:
            cv2.imshow("Real-Time Object Detection", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('t'):
                tracking = not tracking
            elif k == ord('s'):
                saving = not saving
                if not saving and writer:
                    writer.release(); writer = None
            elif k == ord('h'):
                show_hud = not show_hud

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
    print("[DONE] Exited.")

if __name__ == "__main__":
    main()
