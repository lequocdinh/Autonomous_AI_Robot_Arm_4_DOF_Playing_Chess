"""
Test_Chess_Pieces_Detection.py
==============================
Chess pieces detection using YOLOv11 with CUDA optimization.

Features:
- CUDA/GPU acceleration with FP16
- Logitech C920 optimized camera settings (via shared module)
- REALTIME camera calibration with trackbars
- Save/Load camera settings
- Two modes: Camera and Image input

Usage:
    python Test_Chess_Pieces_Detection.py --mode camera
    python Test_Chess_Pieces_Detection.py --mode image path/to/image.jpg

Camera Controls:
    Q - Quit
    S - Save camera settings
    L - Load camera settings
    A - Toggle autofocus
    R - Reset camera settings
    P - Save screenshot
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import argparse
import time
import os
import sys
import platform


# =============================================================================
# IMPORT SHARED CAMERA SETTINGS MODULE
# =============================================================================

from path_config import PROJECT_PATH

platform
CAMERA_SETTINGS_MODULE_PATH = f"{PROJECT_PATH}/Test_Computer_Vision/Camera_Setting"
sys.path.append(CAMERA_SETTINGS_MODULE_PATH)

PARENT_PROJECT_PATH = os.path.dirname(PROJECT_PATH)

try:
    from Camera_Settings_Manager import EnhancedCameraHandler, CAMERA_PARAMS

    USING_SHARED_MODULE = True
    print("✅ Using shared Camera_Settings_Manager module")
except ImportError:
    USING_SHARED_MODULE = False
    print("⚠️ Camera_Settings_Manager not found, using built-in camera handler")


# =============================================================================
# CONFIGURATION - MODIFY THESE AS NEEDED
# =============================================================================

# Model path

if platform.system() == "Windows":
    YOLO_MODEL_PATH = f"{PROJECT_PATH}/YOLO_Model/best_v8.pt"
else:
    YOLO_MODEL_PATH = f"{PROJECT_PATH}/YOLO_Model/best_v8.engine"

# Test image path (used when mode='image' without path argument)
TEST_IMAGE_PATH = "./test_pieces.jpg"

# Camera hardware settings (used if shared module not available)
CAMERA_ID = 0
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30

# Detection parameters
CONF_THRESHOLD = 0.85
IOU_THRESHOLD = 0.5
MAX_DETECTIONS = 500
INPUT_SIZE = 1280

# Class names
CLASSES = [
    "B-bishop",
    "B-king",
    "B-knight",
    "B-pawn",
    "B-queen",
    "B-rook",
    "W-bishop",
    "W-king",
    "W-knight",
    "W-pawn",
    "W-queen",
    "W-rook",
]

# Colors for each class (BGR format)
COLORS = [
    (255, 0, 0),
    (255, 255, 0),
    (255, 0, 255),
    (128, 0, 255),
    (0, 0, 255),
    (0, 128, 255),
    (0, 255, 255),
    (0, 255, 0),
    (255, 255, 255),
    (128, 128, 128),
    (45, 82, 160),
    (255, 128, 0),
]

# Mapping class name to FEN piece symbol
CLASS_TO_FEN = {
    "B-bishop": "b",
    "B-king": "k",
    "B-knight": "n",
    "B-pawn": "p",
    "B-queen": "q",
    "B-rook": "r",
    "W-bishop": "B",
    "W-king": "K",
    "W-knight": "N",
    "W-pawn": "P",
    "W-queen": "Q",
    "W-rook": "R",
}


# =============================================================================
# DATA STRUCTURES
# =============================================================================


@dataclass
class PieceDetection:
    """Represents a detected chess piece."""

    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    color: Tuple[int, int, int]

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def bottom_center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)

    @property
    def bottom_region(self) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.bbox
        height = y2 - y1
        new_y1 = y2 - int(height * 0.3)
        return (x1, new_y1, x2, y2)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def fen_symbol(self) -> str:
        return CLASS_TO_FEN.get(self.class_name, "?")

    @property
    def is_white(self) -> bool:
        return self.class_name.startswith("W-")

    @property
    def piece_type(self) -> str:
        return (
            self.class_name.split("-")[1] if "-" in self.class_name else self.class_name
        )


# =============================================================================
# CHESS PIECE DETECTOR CLASS
# =============================================================================


class ChessPieceDetector:
    """Chess piece detector using YOLOv11 with CUDA optimization."""

    def __init__(
        self,
        model_path: str = YOLO_MODEL_PATH,
        conf_threshold: float = CONF_THRESHOLD,
        iou_threshold: float = IOU_THRESHOLD,
        max_detections: int = MAX_DETECTIONS,
        input_size: int = INPUT_SIZE,
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.input_size = input_size

        self.model = None
        self.device = None
        self._is_initialized = False

    def initialize(self) -> bool:
        print("=" * 60)
        print("CHESS PIECES DETECTION - INITIALIZATION")
        print("=" * 60)

        # Auto-detect backend từ file extension
        self._is_tensorrt = self.model_path.endswith(".engine")

        if self._is_tensorrt:
            # TensorRT: luôn chạy GPU, chỉ cần device index
            self.device = 0
            print("🔧 Backend: TensorRT FP16")
            print(f"   Engine: {self.model_path}")
        else:
            # PyTorch: cần torch để check CUDA
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"🔧 Backend: PyTorch")
            print(f"   Device: {self.device.upper()}")
            if self.device == "cuda":
                print(f"   GPU: {torch.cuda.get_device_name(0)}")
                print(f"   CUDA: {torch.version.cuda}")

        print(f"\\n📦 Loading model: {self.model_path}")
        try:
            from ultralytics import YOLO

            self.model = YOLO(self.model_path, task="detect")

            # TensorRT engine đã bind GPU sẵn, không cần .to()
            if not self._is_tensorrt:
                self.model.to(self.device)

            print("✅ Model loaded successfully")

            # Warmup — TensorRT cần nhiều hơn để stabilize latency
            warmup_runs = 5 if self._is_tensorrt else 3
            print(f"🔥 Warming up ({warmup_runs} runs)...")
            dummy = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            for _ in range(warmup_runs):
                self.model(
                    dummy, device=self.device, verbose=False, imgsz=self.input_size
                )
            print("✅ Warmup completed")

            self._is_initialized = True
            print("=" * 60)
            return True

        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            import traceback

            traceback.print_exc()
            return False

    def detect(self, frame: np.ndarray) -> List[PieceDetection]:
        if not self._is_initialized:
            raise RuntimeError("Detector not initialized")

        # TensorRT: imgsz và half đã baked vào engine lúc export,
        #           truyền vào sẽ gây conflict hoặc bị ignore
        # PyTorch:  cần imgsz và half như cũ
        if self._is_tensorrt:
            results = self.model(
                source=frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                max_det=self.max_detections,
                device=self.device,
                verbose=False,
                imgsz=self.input_size,
            )
        else:
            results = self.model(
                source=frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                max_det=self.max_detections,
                device=self.device,
                verbose=False,
                imgsz=self.input_size,
                half=(self.device == "cuda"),
            )

        pieces = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                class_idx = int(box.cls[0])

                class_name = (
                    CLASSES[class_idx] if class_idx < len(CLASSES) else "Unknown"
                )
                color = COLORS[class_idx] if class_idx < len(COLORS) else (0, 255, 0)

                pieces.append(
                    PieceDetection(class_idx, class_name, conf, (x1, y1, x2, y2), color)
                )

        return pieces

    def get_pieces_by_color(self, pieces):
        white = [p for p in pieces if p.is_white]
        black = [p for p in pieces if not p.is_white]
        return white, black

    @property
    def is_initialized(self) -> bool:
        return self._is_initialized


# =============================================================================
# VISUALIZATION CLASS
# =============================================================================


class PieceVisualizer:

    @staticmethod
    def draw_detections(frame, pieces, show_confidence=True):
        output = frame.copy()

        for piece in pieces:
            x1, y1, x2, y2 = piece.bbox
            color = piece.color

            l, rt = 9, 2
            cv2.line(output, (x1, y1), (x1 + l, y1), color, rt)
            cv2.line(output, (x1, y1), (x1, y1 + l), color, rt)
            cv2.line(output, (x2, y1), (x2 - l, y1), color, rt)
            cv2.line(output, (x2, y1), (x2, y1 + l), color, rt)
            cv2.line(output, (x1, y2), (x1 + l, y2), color, rt)
            cv2.line(output, (x1, y2), (x1, y2 - l), color, rt)
            cv2.line(output, (x2, y2), (x2 - l, y2), color, rt)
            cv2.line(output, (x2, y2), (x2, y2 - l), color, rt)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 1)

            label = (
                f"{piece.class_name}: {piece.confidence:.2f}"
                if show_confidence
                else piece.class_name
            )
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(output, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
            cv2.putText(
                output, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2
            )

        return output

    @staticmethod
    def draw_info_panel(
        frame,
        fps=0,
        device="cpu",
        detection_count=0,
        camera_settings=None,
        autofocus=False,
    ):
        output = frame.copy()

        panel_height = 160 if camera_settings else 120
        cv2.rectangle(output, (0, 0), (280, panel_height), (0, 0, 0), -1)
        cv2.rectangle(output, (0, 0), (280, panel_height), (0, 255, 0), 2)

        y = 25
        cv2.putText(
            output,
            f"FPS: {fps:.1f}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        y += 25
        cv2.putText(
            output,
            f"Device: {device.upper()}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        y += 22
        cv2.putText(
            output,
            f"Detections: {detection_count}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
        )

        if camera_settings:
            y += 25
            f, e, s, g = (
                camera_settings.get("focus", 0),
                camera_settings.get("exposure", 0),
                camera_settings.get("sharpness", 0),
                camera_settings.get("gain", 0),
            )
            cv2.putText(
                output,
                f"F:{f} E:{e} S:{s} G:{g}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
            )
            y += 20
            af_color = (0, 255, 0) if autofocus else (100, 100, 100)
            cv2.putText(
                output,
                f"Autofocus: {'ON' if autofocus else 'OFF'}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                af_color,
                1,
            )

        y += 22
        cv2.putText(
            output,
            "Q:quit S:save L:load A:AF R:reset",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1,
        )

        return output

    @staticmethod
    def draw_piece_counts(frame, pieces):
        output = frame.copy()
        counts = {}
        for p in pieces:
            counts[p.class_name] = counts.get(p.class_name, 0) + 1

        h, w = frame.shape[:2]
        start_x, start_y = w - 150, 30
        cv2.rectangle(
            output,
            (start_x - 10, 10),
            (w - 10, start_y + len(counts) * 20 + 10),
            (0, 0, 0),
            -1,
        )

        for i, (name, count) in enumerate(sorted(counts.items())):
            color_idx = CLASSES.index(name) if name in CLASSES else 0
            cv2.putText(
                output,
                f"{name}: {count}",
                (start_x, start_y + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                COLORS[color_idx],
                1,
            )

        return output


# =============================================================================
# FALLBACK CAMERA HANDLER
# =============================================================================

if not USING_SHARED_MODULE:

    class EnhancedCameraHandler:
        def __init__(
            self,
            camera_id=CAMERA_ID,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            fps=CAMERA_FPS,
        ):
            self.camera_id, self.width, self.height, self.fps = (
                camera_id,
                width,
                height,
                fps,
            )
            self.cap = None

        def open(self, with_settings_control=True):
            self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                return False
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            for _ in range(10):
                self.cap.read()
            print(f"✅ Camera opened: {self.width}x{self.height}")
            return True

        def read(self):
            return self.cap.read() if self.cap else (False, None)

        def handle_key(self, key):
            return None

        def get_settings(self):
            return {}

        def is_autofocus_enabled(self):
            return False

        def release(self):
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()


# =============================================================================
# TEST FUNCTIONS
# =============================================================================


def test_with_camera():
    print("=" * 60)
    print("CHESS PIECES DETECTION TEST - CAMERA MODE")
    print("=" * 60)

    detector = ChessPieceDetector()
    visualizer = PieceVisualizer()
    camera = EnhancedCameraHandler(width=CAMERA_WIDTH, height=CAMERA_HEIGHT)

    if not detector.initialize():
        return
    if not camera.open(with_settings_control=True):
        return

    print("\n🎮 Controls: Q-Quit S-Save L-Load A-AutoFocus R-Reset P-Screenshot")
    print("=" * 60)

    frame_count, fps, fps_start = 0, 0, time.time()

    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                continue

            frame_count += 1
            if frame_count % 30 == 0:
                fps = (
                    30 / (time.time() - fps_start)
                    if (time.time() - fps_start) > 0
                    else 0
                )
                fps_start = time.time()

            pieces = detector.detect(frame)
            output = visualizer.draw_detections(frame, pieces)
            output = visualizer.draw_info_panel(
                output,
                fps,
                detector.device,
                len(pieces),
                camera.get_settings(),
                camera.is_autofocus_enabled(),
            )
            output = visualizer.draw_piece_counts(output, pieces)

            cv2.imshow("Chess Pieces Detection - Q to quit", output)

            key = cv2.waitKey(1) & 0xFF
            camera.handle_key(key)

            if key == ord("q"):
                break
            elif key == ord("p"):
                cv2.imwrite(f"capture_{frame_count}.jpg", output)
                print(f"✅ Saved: capture_{frame_count}.jpg")

    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        print(f"📊 Frames: {frame_count}")
        print("👋 Goodbye!")


def test_with_image(image_path):
    print("=" * 60)
    print("CHESS PIECES DETECTION - IMAGE MODE")
    print("=" * 60)

    if not os.path.isfile(image_path):
        print(f"❌ File not found: {image_path}")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"❌ Failed to load: {image_path}")
        return

    print(f"✅ Image: {frame.shape[1]}x{frame.shape[0]}")

    detector = ChessPieceDetector()
    visualizer = PieceVisualizer()

    if not detector.initialize():
        return

    pieces = detector.detect(frame)
    print(f"📊 Found {len(pieces)} pieces")

    white, black = detector.get_pieces_by_color(pieces)
    print(f"  White: {len(white)}, Black: {len(black)}")

    output = visualizer.draw_detections(frame, pieces)
    output = visualizer.draw_info_panel(output, 0, detector.device, len(pieces))
    output = visualizer.draw_piece_counts(output, pieces)

    cv2.imshow("Detection Result", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    result_path = image_path.rsplit(".", 1)[0] + "_result.jpg"
    cv2.imwrite(result_path, output)
    print(f"✅ Saved: {result_path}")


# =============================================================================
# MAIN
# =============================================================================


def main():
    global YOLO_MODEL_PATH

    parser = argparse.ArgumentParser(description="Chess Pieces Detection")
    parser.add_argument("--mode", required=True, choices=["camera", "image"])
    parser.add_argument("image_path", nargs="?", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    if args.model:
        YOLO_MODEL_PATH = args.model

    if args.mode == "camera":
        test_with_camera()
    else:
        path = args.image_path or TEST_IMAGE_PATH
        if not os.path.isfile(path):
            print(f"❌ File not found: {path}")
            return
        test_with_image(path)


if __name__ == "__main__":
    main()
