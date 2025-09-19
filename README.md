# Real-Time Object Detection (YOLO, Python)

A production-grade, real-time object detection pipeline using **Ultralytics YOLO** and **OpenCV**.  
Plug in a webcam or video file, choose a model (`.pt` or `.onnx`), and go.

> Default model: `yolov8n.pt` auto-downloads. GPU is used automatically if available.

## Features
- Real-time webcam inference (CPU/GPU)
- Works with **.pt** (PyTorch) or **.onnx** models via the same API
- **FPS meter** and **ID tracking** (simple IOU-based)
- Clean code structure for extension

## Quickstart

```bash
git clone https://github.com/<your-username>/rt-object-detection.git
cd rt-object-detection
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scriptsctivate
pip install -r requirements.txt
```

### Webcam
```bash
python src/realtime.py --source 0 --model yolov8n.pt --conf 0.25
```

### Video file
```bash
python src/realtime.py --source path/to/video.mp4 --model yolov8n.pt --conf 0.25
```

### Benchmark (no display, measures throughput)
```bash
python src/benchmark.py --source path/to/video.mp4 --model yolov8n.pt --warmup 20 --frames 500
```

## Controls
- `q` – Quit
- `t` – Toggle tracking on/off
- `s` – Toggle saving output (`output.mp4`)
- `h` – Toggle HUD (stats overlay)

## Notes
- On **CPU**, prefer `yolov8n.pt` or `yolov5n.onnx`
- On **GPU**, `yolov8s.pt` or larger for better accuracy
- You can pass **custom models** stored in `models/` or remote URLs

## Extending
- Swap to OpenVINO / ONNX Runtime backends (add a new backend wrapper)
- Integrate BYTETrack/DeepSORT for stronger tracking
- Add regions of interest or multi-stream input

## License
MIT
