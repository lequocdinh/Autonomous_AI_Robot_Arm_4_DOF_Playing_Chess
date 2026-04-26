"""
AruCo_Execution.py
==================
ArUco marker detection and board corner extraction.

Marker Contact Points (which marker corner touches the board):
- ID 0 (board top-left):     marker's TOP-RIGHT (index 1)
- ID 1 (board top-right):    marker's TOP-LEFT (index 0)
- ID 2 (board bottom-right): marker's BOTTOM-LEFT (index 3)
- ID 3 (board bottom-left):  marker's BOTTOM-RIGHT (index 2)

Usage:
    python AruCo_Execution.py --mode camera
    python AruCo_Execution.py --mode image path/to/image.jpg
    python AruCo_Execution.py --mode image  # Uses TEST_IMAGE_PATH
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
import argparse
import os


# =============================================================================
# CONFIGURATION - MODIFY THESE AS NEEDED
# =============================================================================

# Test image path (used when mode='image' without path argument)
TEST_IMAGE_PATH = "./test_board.jpg"

# Camera settings (Logitech C920 optimized)
CAMERA_ID = 0
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30

# ArUco settings
DICTIONARY_TYPE = cv2.aruco.DICT_4X4_50

# Visualization colors (BGR)
COLOR_MARKER_OUTLINE = (0, 255, 0)  # Green
COLOR_BOARD_CORNER = (0, 0, 255)  # Red
COLOR_BOARD_OUTLINE = (255, 0, 0)  # Blue
COLOR_GRID_LINE = (255, 255, 0)  # Cyan
COLOR_EXTRAPOLATED = (0, 255, 255)  # Yellow


# =============================================================================
# DATA STRUCTURES
# =============================================================================


@dataclass
class MarkerDetection:
    """Represents a detected ArUco marker."""

    marker_id: int
    corners: (
        np.ndarray
    )  # 4 corner points [top-left, top-right, bottom-right, bottom-left]
    center: Tuple[float, float]

    @property
    def top_left(self) -> np.ndarray:
        return self.corners[0]

    @property
    def top_right(self) -> np.ndarray:
        return self.corners[1]

    @property
    def bottom_right(self) -> np.ndarray:
        return self.corners[2]

    @property
    def bottom_left(self) -> np.ndarray:
        return self.corners[3]


@dataclass
class BoardCorners:
    """Represents the 4 corners of the chess board."""

    top_left: np.ndarray  # From marker ID 0's top-right
    top_right: np.ndarray  # From marker ID 1's top-left
    bottom_right: np.ndarray  # From marker ID 2's bottom-left
    bottom_left: np.ndarray  # From marker ID 3's bottom-right

    def as_array(self) -> np.ndarray:
        """Return corners as numpy array [TL, TR, BR, BL]."""
        return np.array(
            [self.top_left, self.top_right, self.bottom_right, self.bottom_left],
            dtype=np.float32,
        )

    def is_valid(self) -> bool:
        """Check if all corners are detected."""
        return all(
            [
                self.top_left is not None,
                self.top_right is not None,
                self.bottom_right is not None,
                self.bottom_left is not None,
            ]
        )


# =============================================================================
# ARUCO DETECTOR CLASS
# =============================================================================


class ArUcoDetector:
    """
    Detects ArUco markers and extracts chess board corners.

    Handles partial occlusion by using marker geometry to extrapolate
    the board corner point when the contact corner is not visible.
    """

    # Mapping: marker_id -> corner index that touches the board
    # ArUco corner order: [top-left=0, top-right=1, bottom-right=2, bottom-left=3]
    CONTACT_CORNER_INDEX = {
        0: 1,  # ID 0 (board top-left):     marker's TOP-RIGHT (index 1)
        1: 0,  # ID 1 (board top-right):    marker's TOP-LEFT (index 0)
        2: 3,  # ID 2 (board bottom-right): marker's BOTTOM-LEFT (index 3)
        3: 2,  # ID 3 (board bottom-left):  marker's BOTTOM-RIGHT (index 2)
    }

    def __init__(self, dictionary_type: int = DICTIONARY_TYPE):
        """
        Args:
            dictionary_type: ArUco dictionary type
        """
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_type)
        self.detector_params = cv2.aruco.DetectorParameters()

        # Optimize detection parameters
        self.detector_params.adaptiveThreshConstant = 7
        self.detector_params.adaptiveThreshWinSizeMin = 3
        self.detector_params.adaptiveThreshWinSizeMax = 23
        self.detector_params.adaptiveThreshWinSizeStep = 10
        self.detector_params.minMarkerPerimeterRate = 0.03
        self.detector_params.maxMarkerPerimeterRate = 4.0
        self.detector_params.polygonalApproxAccuracyRate = 0.03
        self.detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.detector_params)

        # Cache for last valid corners (for stability)
        self._last_valid_corners: Optional[BoardCorners] = None

    def detect_markers(self, frame: np.ndarray) -> Dict[int, MarkerDetection]:
        """
        Detect all ArUco markers in frame.

        Args:
            frame: Input BGR image

        Returns:
            Dictionary mapping marker_id to MarkerDetection
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = self.detector.detectMarkers(gray)

        markers = {}

        if ids is not None:
            for i, marker_id in enumerate(ids.flatten()):
                if marker_id < 4:  # Only process IDs 0-3
                    marker_corners = corners[i][0]  # Shape: (4, 2)
                    center = marker_corners.mean(axis=0)

                    markers[marker_id] = MarkerDetection(
                        marker_id=marker_id,
                        corners=marker_corners,
                        center=tuple(center),
                    )

        return markers

    def get_board_corner_from_marker(self, marker: MarkerDetection) -> np.ndarray:
        """
        Extract the board corner point from a detected marker.

        Args:
            marker: Detected marker

        Returns:
            Board corner point as [x, y]
        """
        corner_idx = self.CONTACT_CORNER_INDEX[marker.marker_id]
        return marker.corners[corner_idx]

    def extrapolate_board_corner(
        self, marker: MarkerDetection, visible_corner_indices: List[int]
    ) -> Optional[np.ndarray]:
        """
        Extrapolate board corner when contact corner is occluded.

        Uses the marker's geometry and visible corners to estimate
        where the contact corner should be.

        Args:
            marker: Detected marker (possibly with occluded corner)
            visible_corner_indices: Indices of visible corners

        Returns:
            Extrapolated board corner point or None
        """
        target_idx = self.CONTACT_CORNER_INDEX[marker.marker_id]

        # If target corner is visible, use it directly
        if target_idx in visible_corner_indices:
            return marker.corners[target_idx]

        # Need at least 3 corners to extrapolate
        if len(visible_corner_indices) < 3:
            return None

        # Use marker center and geometry to extrapolate
        center = np.array(marker.center)

        # Calculate average radius from center to corners
        radii = []
        for idx in visible_corner_indices:
            r = np.linalg.norm(marker.corners[idx] - center)
            radii.append(r)
        avg_radius = np.mean(radii)

        # Calculate angle to target corner based on marker geometry
        # Corners are at approximately 45°, 135°, 225°, 315° from center
        corner_angles = {
            0: -135,  # top-left
            1: -45,  # top-right
            2: 45,  # bottom-right
            3: 135,  # bottom-left
        }

        # Estimate marker rotation from visible corners
        if len(visible_corner_indices) >= 2:
            idx1, idx2 = visible_corner_indices[0], visible_corner_indices[1]
            vec = marker.corners[idx2] - marker.corners[idx1]
            base_angle = np.arctan2(vec[1], vec[0]) * 180 / np.pi
            expected_diff = corner_angles[idx2] - corner_angles[idx1]
            rotation = base_angle - expected_diff
        else:
            rotation = 0

        # Calculate target corner position
        target_angle = (corner_angles[target_idx] + rotation) * np.pi / 180
        extrapolated = center + avg_radius * np.array(
            [np.cos(target_angle), np.sin(target_angle)]
        )

        return extrapolated

    def detect_board_corners(
        self, frame: np.ndarray, use_cache: bool = True
    ) -> Optional[BoardCorners]:
        """
        Detect chess board corners from ArUco markers.

        Args:
            frame: Input BGR image
            use_cache: Use last valid corners if detection fails

        Returns:
            BoardCorners object or None if detection fails
        """
        markers = self.detect_markers(frame)

        corners = {
            "top_left": None,
            "top_right": None,
            "bottom_right": None,
            "bottom_left": None,
        }

        corner_names = {
            0: "top_left",
            1: "top_right",
            2: "bottom_right",
            3: "bottom_left",
        }

        for marker_id, marker in markers.items():
            corner_name = corner_names[marker_id]
            board_corner = self.get_board_corner_from_marker(marker)
            corners[corner_name] = board_corner

        # Create BoardCorners object
        if all(c is not None for c in corners.values()):
            board_corners = BoardCorners(
                top_left=corners["top_left"],
                top_right=corners["top_right"],
                bottom_right=corners["bottom_right"],
                bottom_left=corners["bottom_left"],
            )
            self._last_valid_corners = board_corners
            return board_corners

        # Try to use cache
        if use_cache and self._last_valid_corners is not None:
            return self._last_valid_corners

        return None

    def get_detection_status(
        self, markers: Dict[int, MarkerDetection]
    ) -> Dict[int, bool]:
        """Get detection status for each marker ID."""
        return {i: i in markers for i in range(4)}


# =============================================================================
# VISUALIZATION CLASS
# =============================================================================


class ArUcoVisualizer:
    """Visualization utilities for ArUco detection."""

    @staticmethod
    def draw_markers(
        frame: np.ndarray,
        markers: Dict[int, MarkerDetection],
        color: Tuple[int, int, int] = COLOR_MARKER_OUTLINE,
    ) -> np.ndarray:
        """Draw detected markers on frame."""
        output = frame.copy()

        for marker_id, marker in markers.items():
            # Draw marker outline
            pts = marker.corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(output, [pts], True, color, 2)

            # Draw marker ID
            center = tuple(map(int, marker.center))
            cv2.putText(
                output,
                f"ID:{marker_id}",
                (center[0] - 20, center[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

            # Draw center point
            cv2.circle(output, center, 5, color, -1)

            # Draw contact corner (the corner that touches board)
            contact_idx = ArUcoDetector.CONTACT_CORNER_INDEX[marker_id]
            contact_pt = tuple(map(int, marker.corners[contact_idx]))
            cv2.circle(output, contact_pt, 8, COLOR_BOARD_CORNER, -1)

        return output

    @staticmethod
    def draw_board_corners(
        frame: np.ndarray,
        board_corners: BoardCorners,
        color: Tuple[int, int, int] = COLOR_BOARD_CORNER,
    ) -> np.ndarray:
        """Draw board corner points."""
        output = frame.copy()

        corner_names = ["TL", "TR", "BR", "BL"]
        corners = [
            board_corners.top_left,
            board_corners.top_right,
            board_corners.bottom_right,
            board_corners.bottom_left,
        ]

        for name, corner in zip(corner_names, corners):
            if corner is not None:
                pt = tuple(map(int, corner))
                cv2.circle(output, pt, 10, color, -1)
                cv2.putText(
                    output,
                    name,
                    (pt[0] + 12, pt[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

        return output

    @staticmethod
    def draw_board_outline(
        frame: np.ndarray,
        board_corners: BoardCorners,
        color: Tuple[int, int, int] = COLOR_BOARD_OUTLINE,
    ) -> np.ndarray:
        """Draw board outline connecting corners."""
        output = frame.copy()

        if board_corners.is_valid():
            pts = board_corners.as_array().astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(output, [pts], True, color, 3)

        return output

    @staticmethod
    def draw_detection_status(frame: np.ndarray, status: Dict[int, bool]) -> np.ndarray:
        """Draw detection status panel."""
        output = frame.copy()

        # Draw status panel background
        cv2.rectangle(output, (10, 10), (220, 140), (0, 0, 0), -1)
        cv2.rectangle(output, (10, 10), (220, 140), (0, 255, 0), 2)

        cv2.putText(
            output,
            "ArUco Status:",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

        positions = {0: "TL", 1: "TR", 2: "BR", 3: "BL"}
        contact_corners = {0: "m.TR", 1: "m.TL", 2: "m.BL", 3: "m.BR"}

        for i, detected in status.items():
            color = (0, 255, 0) if detected else (0, 0, 255)
            symbol = "OK" if detected else "X"
            text = f"ID{i}({positions[i]})->{contact_corners[i]}: {symbol}"
            cv2.putText(
                output, text, (20, 55 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
            )

        return output


# =============================================================================
# CAMERA HANDLER
# =============================================================================


class CameraHandler:
    """Camera handling with Logitech C920 optimization."""

    def __init__(
        self,
        camera_id: int = CAMERA_ID,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        fps: int = CAMERA_FPS,
    ):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None

    def open(self) -> bool:
        """Open camera with optimized settings."""
        print(f"📷 Opening camera {self.camera_id}...")

        # Use DirectShow backend on Windows for lower latency
        self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            print("❌ Failed to open camera")
            return False

        # Configure camera
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

        # Warmup - discard initial frames
        for _ in range(5):
            self.cap.read()

        print(f"✅ Camera opened: {self.width}x{self.height} @ {self.fps}fps")
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from camera."""
        if self.cap is None:
            return False, None
        return self.cap.read()

    def release(self):
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# =============================================================================
# TEST FUNCTIONS
# =============================================================================


def test_with_camera():
    """Test ArUco detection with live camera feed."""
    print("=" * 60)
    print("ARUCO DETECTION TEST - CAMERA MODE")
    print("=" * 60)

    # Initialize components
    camera = CameraHandler()
    detector = ArUcoDetector()
    visualizer = ArUcoVisualizer()

    if not camera.open():
        return

    print("\nControls:")
    print("  q - Quit")
    print("  s - Save current frame")
    print("=" * 60)

    frame_count = 0

    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                print("⚠️ Failed to read frame")
                continue

            # Detect markers
            markers = detector.detect_markers(frame)
            status = detector.get_detection_status(markers)

            # Detect board corners
            board_corners = detector.detect_board_corners(frame)

            # Visualize
            output = visualizer.draw_markers(frame, markers)
            output = visualizer.draw_detection_status(output, status)

            if board_corners is not None and board_corners.is_valid():
                output = visualizer.draw_board_corners(output, board_corners)
                output = visualizer.draw_board_outline(output, board_corners)

                cv2.putText(
                    output,
                    "BOARD DETECTED",
                    (10, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    output,
                    "Board not detected",
                    (10, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            # Display
            cv2.imshow("ArUco Detection Test", output)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                filename = f"aruco_capture_{frame_count}.jpg"
                cv2.imwrite(filename, frame)
                print(f"✅ Saved: {filename}")

            frame_count += 1

    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("✅ Resources released")


def test_with_image(image_path: str):
    """Test ArUco detection with a static image."""
    print("=" * 60)
    print("ARUCO DETECTION TEST - IMAGE MODE")
    print("=" * 60)
    print(f"Image: {image_path}")

    # Check if file exists
    if not os.path.isfile(image_path):
        print(f"❌ Error: Image file not found: {image_path}")
        return

    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"❌ Error: Failed to load image: {image_path}")
        return

    print(f"✅ Image loaded: {frame.shape[1]}x{frame.shape[0]}")

    # Initialize components
    detector = ArUcoDetector()
    visualizer = ArUcoVisualizer()

    # Detect markers
    markers = detector.detect_markers(frame)
    status = detector.get_detection_status(markers)

    print(f"\nDetected markers: {list(markers.keys())}")
    positions = {0: "Board TL", 1: "Board TR", 2: "Board BR", 3: "Board BL"}
    contact = {0: "marker TR", 1: "marker TL", 2: "marker BL", 3: "marker BR"}

    for marker_id, detected in status.items():
        status_str = "✅ Detected" if detected else "❌ Not found"
        print(
            f"  ID {marker_id} ({positions[marker_id]}) -> {contact[marker_id]}: {status_str}"
        )

    # Detect board corners
    board_corners = detector.detect_board_corners(frame, use_cache=False)

    if board_corners is not None and board_corners.is_valid():
        print("\n✅ Board corners detected:")
        print(
            f"  Top-Left:     ({board_corners.top_left[0]:.1f}, {board_corners.top_left[1]:.1f})"
        )
        print(
            f"  Top-Right:    ({board_corners.top_right[0]:.1f}, {board_corners.top_right[1]:.1f})"
        )
        print(
            f"  Bottom-Right: ({board_corners.bottom_right[0]:.1f}, {board_corners.bottom_right[1]:.1f})"
        )
        print(
            f"  Bottom-Left:  ({board_corners.bottom_left[0]:.1f}, {board_corners.bottom_left[1]:.1f})"
        )
    else:
        print("\n❌ Could not detect all board corners")

    # Visualize
    output = visualizer.draw_markers(frame, markers)
    output = visualizer.draw_detection_status(output, status)

    if board_corners is not None and board_corners.is_valid():
        output = visualizer.draw_board_corners(output, board_corners)
        output = visualizer.draw_board_outline(output, board_corners)

    # Display
    print("\nPress any key to close...")
    cv2.imshow("ArUco Detection Test - Image", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Save result
    base, ext = os.path.splitext(image_path)
    result_path = f"{base}_aruco_result{ext}"
    cv2.imwrite(result_path, output)
    print(f"✅ Result saved: {result_path}")


# =============================================================================
# MAIN
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="ArUco Detection Test",
        usage="%(prog)s --mode {camera,image} [image_path]",
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["camera", "image"],
        help="Test mode: camera or image",
    )
    parser.add_argument(
        "image_path",
        type=str,
        nargs="?",
        default=None,
        help="Image path (for image mode)",
    )

    args = parser.parse_args()

    if args.mode == "camera":
        test_with_camera()
    else:
        # Determine image path
        image_path = args.image_path if args.image_path else TEST_IMAGE_PATH

        if not os.path.isfile(image_path):
            print(f"❌ Error: Image file not found: {image_path}")
            print(
                f"   Please provide a valid image path or set TEST_IMAGE_PATH in the script."
            )
            return

        test_with_image(image_path)


if __name__ == "__main__":
    main()
