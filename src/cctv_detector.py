"""
Real-Time CCTV Object Detection
=================================
Multi-camera CCTV object detection and tracking system using YOLOv8.
Supports RTSP streams, video files, and webcam input.
Includes object counting, motion detection, and alert logging.
"""

import cv2
import numpy as np
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Default YOLOv8 model (nano=fastest, small/medium=more accurate)
DEFAULT_MODEL = "yolov8n.pt"

# Confidence threshold for detections
CONFIDENCE_THRESHOLD = 0.4

# Target classes from COCO dataset
TARGET_CLASSES = {
    0:  "Person",
    2:  "Car",
    3:  "Motorcycle",
    5:  "Bus",
    7:  "Truck",
    14: "Bird",
    15: "Cat",
    16: "Dog",
    24: "Backpack",
    26: "Handbag",
}

# Bounding box colors per class (BGR)
CLASS_COLORS = {
    0:  (0, 255, 0),     # Person     → green
    2:  (255, 100, 0),   # Car        → blue
    3:  (0, 200, 255),   # Motorcycle → yellow
    5:  (200, 0, 255),   # Bus        → purple
    7:  (0, 100, 255),   # Truck      → orange
}
DEFAULT_COLOR = (200, 200, 200)

# Motion detection sensitivity (lower = more sensitive)
MOTION_THRESHOLD = 500

# Font settings
FONT           = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE     = 0.55
FONT_THICKNESS = 2


# ---------------------------------------------------------------------------
# Motion Detector
# ---------------------------------------------------------------------------

class MotionDetector:
    """
    Frame-differencing based motion detector.
    Compares consecutive frames to identify areas of movement.
    """

    def __init__(self):
        self.prev_frame = None  # Stores the previous frame for comparison

    def detect(self, frame):
        """
        Detect motion by comparing current frame to the previous one.

        Args:
            frame (np.ndarray): Current BGR video frame

        Returns:
            bool: True if significant motion is detected
            np.ndarray: Motion mask showing areas of movement
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_frame is None:
            # First frame — nothing to compare against yet
            self.prev_frame = gray
            return False, np.zeros_like(gray)

        # Absolute difference between current and previous frame
        delta     = cv2.absdiff(self.prev_frame, gray)
        thresh    = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh    = cv2.dilate(thresh, None, iterations=2)

        # Update previous frame
        self.prev_frame = gray

        # Motion is significant if enough pixels changed
        motion_area   = cv2.countNonZero(thresh)
        motion_active = motion_area > MOTION_THRESHOLD

        return motion_active, thresh


# ---------------------------------------------------------------------------
# Object Tracker (Simple IoU-based)
# ---------------------------------------------------------------------------

class SimpleTracker:
    """
    Lightweight object tracker using bounding box IoU matching.
    Assigns persistent IDs to detected objects across frames.
    """

    def __init__(self, iou_threshold=0.3, max_lost=10):
        """
        Args:
            iou_threshold (float): Minimum IoU to match a detection to a track
            max_lost (int): Frames to keep a track alive without a match
        """
        self.tracks       = {}   # track_id → {bbox, class_id, lost_count}
        self.next_id      = 0
        self.iou_threshold = iou_threshold
        self.max_lost     = max_lost

    def _iou(self, boxA, boxB):
        """
        Calculate Intersection over Union between two bounding boxes.

        Args:
            boxA, boxB (tuple): (x1, y1, x2, y2)

        Returns:
            float: IoU score between 0 and 1
        """
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        inter = max(0, xB - xA) * max(0, yB - yA)
        if inter == 0:
            return 0.0

        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return inter / float(areaA + areaB - inter)

    def update(self, detections):
        """
        Match new detections to existing tracks and assign IDs.

        Args:
            detections (list): List of dicts with 'bbox' and 'class_id'

        Returns:
            list: Detections with 'track_id' assigned
        """
        # Increment lost counter for all existing tracks
        for tid in self.tracks:
            self.tracks[tid]["lost"] += 1

        matched_ids = set()

        for det in detections:
            best_iou = self.iou_threshold
            best_tid = None

            # Try to match detection to an existing track
            for tid, track in self.tracks.items():
                if track["class_id"] != det["class_id"]:
                    continue  # Only match same class
                iou = self._iou(det["bbox"], track["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is not None:
                # Update existing track
                self.tracks[best_tid]["bbox"]  = det["bbox"]
                self.tracks[best_tid]["lost"]  = 0
                det["track_id"] = best_tid
                matched_ids.add(best_tid)
            else:
                # Create new track
                self.tracks[self.next_id] = {
                    "bbox":     det["bbox"],
                    "class_id": det["class_id"],
                    "lost":     0
                }
                det["track_id"] = self.next_id
                self.next_id += 1

        # Remove tracks that have been lost too long
        self.tracks = {
            tid: t for tid, t in self.tracks.items()
            if t["lost"] <= self.max_lost
        }

        return detections


# ---------------------------------------------------------------------------
# CCTV Detection System
# ---------------------------------------------------------------------------

class CCTVDetectionSystem:
    """
    Full CCTV detection pipeline combining YOLOv8, motion detection,
    and object tracking. Handles annotation and detection logging.
    """

    def __init__(self, model_path=DEFAULT_MODEL):
        """
        Initialize model, motion detector, tracker, and log.

        Args:
            model_path (str): YOLOv8 model weights path or name
        """
        print(f"[INFO] Loading model: {model_path}")
        self.model          = YOLO(model_path)
        self.motion_detector = MotionDetector()
        self.tracker        = SimpleTracker()
        self.log            = []        # Detection event log
        self.frame_count    = 0
        self.object_counts  = defaultdict(int)  # Total detections per class
        print("[INFO] CCTV Detection System ready.")

    def detect(self, frame):
        """
        Run YOLOv8 detection on a single frame.

        Args:
            frame (np.ndarray): BGR input frame

        Returns:
            list: Detection dicts with bbox, label, confidence, track_id
        """
        results    = self.model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            class_id   = int(box.cls[0])
            confidence = float(box.conf[0])

            if class_id not in TARGET_CLASSES:
                continue
            if confidence < CONFIDENCE_THRESHOLD:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detections.append({
                "class_id":   class_id,
                "label":      TARGET_CLASSES[class_id],
                "confidence": round(confidence, 4),
                "bbox":       (x1, y1, x2, y2),
                "center":     ((x1 + x2) // 2, (y1 + y2) // 2),
                "track_id":   -1  # Will be assigned by tracker
            })

        # Assign tracking IDs
        detections = self.tracker.update(detections)

        # Update global object counts
        for det in detections:
            self.object_counts[det["label"]] += 1

        return detections

    def annotate(self, frame, detections, motion_active=False):
        """
        Draw bounding boxes, track IDs, labels, and HUD onto the frame.

        Args:
            frame (np.ndarray): BGR input frame
            detections (list): Output from self.detect()
            motion_active (bool): Whether motion was detected this frame

        Returns:
            np.ndarray: Annotated frame
        """
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = CLASS_COLORS.get(det["class_id"], DEFAULT_COLOR)

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, FONT_THICKNESS)

            # Label with track ID
            label = f"[{det['track_id']}] {det['label']} {det['confidence']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        FONT, FONT_SCALE, (255, 255, 255), FONT_THICKNESS)

        # Motion alert banner
        if motion_active:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (0, 140, 255), -1)
            cv2.putText(frame, "!! MOTION DETECTED !!",
                        (10, 25), FONT, 0.75, (255, 255, 255), 2)

        # HUD — object count per class
        hud_y = frame.shape[0] - 10
        count_str = "  |  ".join(
            [f"{label}: {cnt}" for label, cnt in
             sorted(self._current_counts(detections).items())]
        )
        cv2.putText(frame, count_str or "No detections",
                    (10, hud_y), FONT, 0.45, (180, 180, 180), 1)

        # Timestamp overlay (top-right)
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        (tw, _), _ = cv2.getTextSize(ts, FONT, 0.45, 1)
        cv2.putText(frame, ts,
                    (frame.shape[1] - tw - 10, 20),
                    FONT, 0.45, (200, 200, 200), 1)

        return frame

    def _current_counts(self, detections):
        """Count detections per class in the current frame."""
        counts = defaultdict(int)
        for det in detections:
            counts[det["label"]] += 1
        return counts

    def log_event(self, detections, source="", motion_active=False):
        """
        Log detection events for the current frame.

        Args:
            detections (list): Output from self.detect()
            source (str): Camera ID or file name
            motion_active (bool): Whether motion was detected
        """
        if not detections and not motion_active:
            return  # Skip empty frames to keep log clean

        self.log.append({
            "frame":        self.frame_count,
            "timestamp":    datetime.now().isoformat(),
            "source":       source,
            "motion":       motion_active,
            "detections": [
                {
                    "track_id":   d["track_id"],
                    "label":      d["label"],
                    "confidence": d["confidence"]
                }
                for d in detections
            ]
        })

    def export_log(self, output_dir):
        """
        Save the detection log to a timestamped JSON file.

        Args:
            output_dir (str): Output directory path
        """
        if not self.log:
            return

        os.makedirs(output_dir, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(output_dir, f"cctv_log_{ts}.json")

        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self.log, f, indent=2, ensure_ascii=False)

        print(f"[INFO] Detection log saved: {log_path}")


# ---------------------------------------------------------------------------
# Processing Modes
# ---------------------------------------------------------------------------

def process_stream(system, source, output_dir, save_video=False, camera_id="CAM-01"):
    """
    Process a video stream (file, RTSP URL, or webcam index).

    Args:
        system (CCTVDetectionSystem): Initialized detection system
        source (str or int): Video file path, RTSP URL, or webcam index (0)
        output_dir (str): Directory to save outputs
        save_video (bool): Whether to write annotated video to disk
        camera_id (str): Camera label shown in logs and overlay
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open stream: {source}")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    if save_video:
        os.makedirs(output_dir, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(output_dir, f"{camera_id}_{ts}.mp4")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        print(f"[INFO] Recording to: {out_path}")

    print(f"[INFO] Stream started — Camera: {camera_id} | Press 'q' to quit, 's' to snapshot")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        system.frame_count += 1

        # Run motion detection
        motion_active, _ = system.motion_detector.detect(frame)

        # Run object detection
        detections = system.detect(frame)

        # Annotate frame
        annotated = system.annotate(frame, detections, motion_active)

        # Add camera ID label (top-left)
        cv2.putText(annotated, camera_id, (10, 22),
                    FONT, 0.65, (0, 255, 200), 2)

        # Log events
        system.log_event(detections, source=camera_id, motion_active=motion_active)

        if writer:
            writer.write(annotated)

        cv2.imshow(f"CCTV — {camera_id}", annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            os.makedirs(output_dir, exist_ok=True)
            snap_ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            snap_path = os.path.join(output_dir, f"snapshot_{camera_id}_{snap_ts}.jpg")
            cv2.imwrite(snap_path, annotated)
            print(f"[INFO] Snapshot saved: {snap_path}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    system.export_log(output_dir)


def process_image(system, image_path, output_dir):
    """
    Run detection on a single image and save annotated result.

    Args:
        system (CCTVDetectionSystem): Initialized detection system
        image_path (str): Input image path
        output_dir (str): Output directory
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return

    detections = system.detect(frame)
    annotated  = system.annotate(frame, detections)

    os.makedirs(output_dir, exist_ok=True)
    stem     = Path(image_path).stem
    out_path = os.path.join(output_dir, f"{stem}_detected.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"[INFO] Saved: {out_path} | Detections: {len(detections)}")

    system.log_event(detections, source=image_path)
    system.export_log(output_dir)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-Time CCTV Object Detection System using YOLOv8"
    )
    parser.add_argument(
        "--mode", choices=["stream", "image"],
        default="stream", help="Processing mode (default: stream)"
    )
    parser.add_argument(
        "--input", default="0",
        help="Webcam index (0), video file path, or RTSP URL (default: 0)"
    )
    parser.add_argument(
        "--output", default="output",
        help="Output directory (default: output)"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="YOLOv8 model weights (default: yolov8n.pt)"
    )
    parser.add_argument(
        "--camera-id", default="CAM-01",
        help="Camera label for logs and overlay (default: CAM-01)"
    )
    parser.add_argument(
        "--save-video", action="store_true",
        help="Save annotated output video to disk"
    )
    return parser.parse_args()


def main():
    args   = parse_args()
    system = CCTVDetectionSystem(model_path=args.model)

    if args.mode == "image":
        process_image(system, args.input, args.output)
    else:
        # Convert webcam index string to int if needed
        source = int(args.input) if args.input.isdigit() else args.input
        process_stream(
            system, source, args.output,
            save_video=args.save_video,
            camera_id=args.camera_id
        )


if __name__ == "__main__":
    main()
