# Real-Time CCTV Object Detection

A real-time CCTV surveillance system built with **YOLOv8** and **OpenCV**.  
Detects and tracks objects across video streams with motion detection, object counting, and JSON event logging.  
Supports webcam, video files, and RTSP network camera streams.

---

## Features

- Real-time object detection and tracking with persistent track IDs
- Motion detection via frame differencing — triggers visual alert
- RTSP stream support for IP/network cameras
- Object count HUD overlay per frame
- Timestamp overlay on every frame
- Snapshot capture during live monitoring (press `s`)
- Optional annotated video recording to disk
- JSON event log export per session

---

## Project Structure

```
realtime-cctv-detection/
├── src/
│   └── cctv_detector.py       # Main detection, tracking, and motion pipeline
├── config/                    # Reserved for future multi-camera config
├── samples/                   # Place test images or video files here
├── output/                    # Annotated outputs, snapshots, and logs saved here
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/yourusername/realtime-cctv-detection.git
cd realtime-cctv-detection
pip install -r requirements.txt
```

YOLOv8 model weights (`yolov8n.pt`) are downloaded automatically on first run.

---

## Usage

### Webcam (real-time)
```bash
python src/cctv_detector.py --mode stream --input 0
```

### Video file
```bash
python src/cctv_detector.py --mode stream --input samples/footage.mp4 --save-video
```

### RTSP network camera
```bash
python src/cctv_detector.py --mode stream --input rtsp://192.168.1.100:554/stream --camera-id CAM-02
```

### Single image
```bash
python src/cctv_detector.py --mode image --input samples/scene.jpg
```

### Use a more accurate model
```bash
python src/cctv_detector.py --mode stream --model yolov8s.pt
```

---

## Keyboard Controls (stream mode)

| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Save snapshot of current frame |

---

## Detection Log Output

A JSON log is saved to the output directory at the end of each session:

```json
[
  {
    "frame": 42,
    "timestamp": "2026-03-13T14:00:00",
    "source": "CAM-01",
    "motion": true,
    "detections": [
      { "track_id": 3, "label": "Person", "confidence": 0.921 },
      { "track_id": 7, "label": "Car", "confidence": 0.874 }
    ]
  }
]
```

---

## Supported Classes

| Class | Label |
|-------|-------|
| 0 | Person |
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| YOLOv8 (Ultralytics) | Object detection |
| OpenCV | Video processing, motion detection, annotation |
| NumPy | Array operations |

---

## License

MIT License — free to use and modify.
