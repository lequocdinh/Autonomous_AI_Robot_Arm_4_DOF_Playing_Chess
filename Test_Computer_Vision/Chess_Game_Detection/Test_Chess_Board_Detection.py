"""
Test_Chess_Board_Detection.py
=============================
Chess board detection and 8x8 grid mapping using ArUco markers.

Features:
- Detect board from ArUco markers
- Compute perspective transformation (homography)
- Generate 8x8 grid overlay

Usage:
    python Test_Chess_Board_Detection.py --mode camera
    python Test_Chess_Board_Detection.py --mode image path/to/image.jpg
    python Test_Chess_Board_Detection.py --mode image  # Uses TEST_IMAGE_PATH
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
import argparse
import time
import os

# Import from AruCo_Execution
from AruCo_Execution import (
    ArUcoDetector, 
    ArUcoVisualizer, 
    CameraHandler, 
    BoardCorners,
    MarkerDetection,
    CAMERA_ID, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS
)


# =============================================================================
# CONFIGURATION - MODIFY THESE AS NEEDED
# =============================================================================

# Test image path (used when mode='image' without path argument)
TEST_IMAGE_PATH = "./test_board.jpg"

# Grid visualization colors (BGR)
COLOR_GRID_LINE = (0, 255, 255)          # Cyan
COLOR_GRID_CELL_LIGHT = (200, 200, 150)  # Light
COLOR_GRID_CELL_DARK = (100, 130, 80)    # Dark
COLOR_CELL_LABEL = (255, 255, 255)       # White
COLOR_INFO_PANEL = (0, 0, 0)             # Black


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class GridCell:
    """Represents a single cell in the 8x8 grid."""
    row: int  # 0-7 (0 = rank 8, 7 = rank 1)
    col: int  # 0-7 (0 = file a, 7 = file h)
    corners: np.ndarray  # 4 corner points in image space [TL, TR, BR, BL]
    
    @property
    def algebraic(self) -> str:
        """Convert to algebraic notation (e.g., 'e4')."""
        file = chr(ord('a') + self.col)
        rank = str(8 - self.row)
        return f"{file}{rank}"
    
    @property
    def center(self) -> Tuple[int, int]:
        """Get center point of cell."""
        return tuple(self.corners.mean(axis=0).astype(int))
    
    def contains_point(self, point: Tuple[int, int]) -> bool:
        """Check if a point is inside this cell."""
        return cv2.pointPolygonTest(
            self.corners.astype(np.float32), 
            point, 
            False
        ) >= 0
    
    def overlap_area(self, bbox: Tuple[int, int, int, int]) -> float:
        """Calculate overlap area between cell and bounding box."""
        x1, y1, x2, y2 = bbox
        bbox_poly = np.array([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2]
        ], dtype=np.float32)
        
        try:
            result = cv2.intersectConvexConvex(
                self.corners.astype(np.float32),
                bbox_poly
            )
            if result[0] > 0:
                return cv2.contourArea(result[1])
        except:
            pass
        return 0.0


# =============================================================================
# GRID MAPPER CLASS
# =============================================================================

class ChessBoardGridMapper:
    """
    Computes homography and generates 8x8 grid mapping.
    """
    
    BOARD_SIZE = 8  # 8x8 grid
    
    def __init__(self, normalized_size: int = 800):
        """
        Args:
            normalized_size: Size of normalized board space in pixels
        """
        self.normalized_size = normalized_size
        self.cell_size = normalized_size / self.BOARD_SIZE
        
        self.homography: Optional[np.ndarray] = None
        self.inv_homography: Optional[np.ndarray] = None
        self.grid_cells: List[GridCell] = []
        
        self._is_calibrated = False
        
    def compute_homography(self, board_corners: BoardCorners) -> bool:
        """
        Compute homography matrix from board corners.
        
        Args:
            board_corners: Detected board corners
            
        Returns:
            True if successful
        """
        if not board_corners.is_valid():
            return False
        
        # Source points (image space) - [TL, TR, BR, BL]
        src_points = board_corners.as_array()
        
        # Destination points (normalized top-down view)
        dst_points = np.array([
            [0, 0],
            [self.normalized_size, 0],
            [self.normalized_size, self.normalized_size],
            [0, self.normalized_size]
        ], dtype=np.float32)
        
        # Compute homography with RANSAC for robustness
        self.homography, mask = cv2.findHomography(
            src_points.reshape(-1, 1, 2),
            dst_points.reshape(-1, 1, 2),
            cv2.RANSAC, 5.0
        )
        
        if self.homography is None:
            return False
        
        # Compute inverse for mapping back to image space
        self.inv_homography = np.linalg.inv(self.homography)
        
        self._is_calibrated = True
        return True
    
    def generate_grid(self) -> List[GridCell]:
        """
        Generate 8x8 grid cells in image space.
        
        Returns:
            List of 64 GridCell objects
        """
        if not self._is_calibrated:
            raise RuntimeError("Must compute homography first")
        
        self.grid_cells = []
        
        for row in range(self.BOARD_SIZE):
            for col in range(self.BOARD_SIZE):
                # Cell corners in normalized board space
                board_corners = np.array([
                    [col * self.cell_size, row * self.cell_size],           # TL
                    [(col + 1) * self.cell_size, row * self.cell_size],     # TR
                    [(col + 1) * self.cell_size, (row + 1) * self.cell_size], # BR
                    [col * self.cell_size, (row + 1) * self.cell_size]      # BL
                ], dtype=np.float32)
                
                # Transform to image space
                image_corners = cv2.perspectiveTransform(
                    board_corners.reshape(-1, 1, 2),
                    self.inv_homography
                ).reshape(-1, 2)
                
                cell = GridCell(
                    row=row,
                    col=col,
                    corners=image_corners
                )
                self.grid_cells.append(cell)
        
        return self.grid_cells
    
    def get_cell_at_point(self, point: Tuple[int, int]) -> Optional[GridCell]:
        """Find which grid cell contains a given point."""
        for cell in self.grid_cells:
            if cell.contains_point(point):
                return cell
        return None
    
    def get_cell_by_algebraic(self, notation: str) -> Optional[GridCell]:
        """Get cell by algebraic notation (e.g., 'e4')."""
        if len(notation) != 2:
            return None
        
        file = notation[0].lower()
        rank = notation[1]
        
        if file < 'a' or file > 'h' or rank < '1' or rank > '8':
            return None
        
        col = ord(file) - ord('a')
        row = 8 - int(rank)
        
        idx = row * 8 + col
        if 0 <= idx < len(self.grid_cells):
            return self.grid_cells[idx]
        return None
    
    def transform_point_to_board(self, point: Tuple[int, int]) -> Tuple[float, float]:
        """Transform a point from image space to normalized board space."""
        if self.homography is None:
            return point
        
        pt = np.array([[point]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.homography)
        return tuple(transformed[0, 0])
    
    def transform_point_to_image(self, point: Tuple[float, float]) -> Tuple[int, int]:
        """Transform a point from board space to image space."""
        if self.inv_homography is None:
            return tuple(map(int, point))
        
        pt = np.array([[point]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.inv_homography)
        return tuple(map(int, transformed[0, 0]))
    
    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated


# =============================================================================
# BOARD DETECTOR CLASS
# =============================================================================

class ChessBoardDetector:
    """
    Complete chess board detection and grid generation.
    """
    
    def __init__(self):
        """Initialize detector components."""
        self.aruco_detector = ArUcoDetector()
        self.grid_mapper = ChessBoardGridMapper()
        
        self._board_corners: Optional[BoardCorners] = None
        self._is_calibrated = False
        
    def detect_and_calibrate(self, frame: np.ndarray) -> bool:
        """
        Detect board and calibrate grid mapping.
        
        Args:
            frame: Input BGR image
            
        Returns:
            True if calibration successful
        """
        # Detect board corners
        self._board_corners = self.aruco_detector.detect_board_corners(frame)
        
        if self._board_corners is None or not self._board_corners.is_valid():
            return False
        
        # Compute homography and generate grid
        if not self.grid_mapper.compute_homography(self._board_corners):
            return False
        
        self.grid_mapper.generate_grid()
        self._is_calibrated = True
        
        return True
    
    def update_detection(self, frame: np.ndarray) -> bool:
        """
        Update board detection for a new frame.
        """
        board_corners = self.aruco_detector.detect_board_corners(frame, use_cache=True)
        
        if board_corners is not None and board_corners.is_valid():
            if self._board_corners is None or not self._corners_similar(
                self._board_corners, board_corners, threshold=10
            ):
                self._board_corners = board_corners
                self.grid_mapper.compute_homography(board_corners)
                self.grid_mapper.generate_grid()
            
            return True
        
        return self._is_calibrated
    
    def _corners_similar(self, 
                         corners1: BoardCorners, 
                         corners2: BoardCorners,
                         threshold: float = 10) -> bool:
        """Check if two corner sets are similar."""
        arr1 = corners1.as_array()
        arr2 = corners2.as_array()
        diff = np.linalg.norm(arr1 - arr2)
        return diff < threshold
    
    def get_grid_cells(self) -> List[GridCell]:
        """Get all grid cells."""
        return self.grid_mapper.grid_cells
    
    def get_cell_at_point(self, point: Tuple[int, int]) -> Optional[GridCell]:
        """Get grid cell at a specific point."""
        return self.grid_mapper.get_cell_at_point(point)
    
    def get_board_corners(self) -> Optional[BoardCorners]:
        """Get current board corners."""
        return self._board_corners
    
    def get_marker_status(self, frame: np.ndarray) -> Dict[int, bool]:
        """Get detection status for each ArUco marker."""
        markers = self.aruco_detector.detect_markers(frame)
        return self.aruco_detector.get_detection_status(markers)
    
    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated and self.grid_mapper.is_calibrated


# =============================================================================
# VISUALIZATION CLASS
# =============================================================================

class BoardVisualizer:
    """Visualization utilities for board detection and grid."""
    
    @staticmethod
    def draw_grid(frame: np.ndarray,
                  grid_cells: List[GridCell],
                  line_color: Tuple[int, int, int] = COLOR_GRID_LINE,
                  line_thickness: int = 1,
                  show_labels: bool = True,
                  show_checkerboard: bool = False) -> np.ndarray:
        """Draw 8x8 grid overlay on frame."""
        output = frame.copy()
        
        if show_checkerboard:
            overlay = output.copy()
            for cell in grid_cells:
                is_light = (cell.row + cell.col) % 2 == 0
                color = COLOR_GRID_CELL_LIGHT if is_light else COLOR_GRID_CELL_DARK
                pts = cell.corners.astype(np.int32)
                cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.3, output, 0.7, 0, output)
        
        # Draw grid lines
        for cell in grid_cells:
            pts = cell.corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(output, [pts], True, line_color, line_thickness)
            
            if show_labels:
                center = cell.center
                label = cell.algebraic
                
                font_scale = 0.35
                thickness = 1
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 
                                           font_scale, thickness)
                
                text_x = center[0] - w // 2
                text_y = center[1] + h // 2
                
                cv2.rectangle(output, 
                             (text_x - 2, text_y - h - 2),
                             (text_x + w + 2, text_y + 2),
                             (0, 0, 0), -1)
                
                cv2.putText(output, label, (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, 
                           COLOR_CELL_LABEL, thickness)
        
        return output
    
    @staticmethod
    def draw_board_outline(frame: np.ndarray,
                           board_corners: BoardCorners,
                           color: Tuple[int, int, int] = (255, 0, 0),
                           thickness: int = 3) -> np.ndarray:
        """Draw board outline from corners."""
        output = frame.copy()
        
        if board_corners.is_valid():
            pts = board_corners.as_array().astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(output, [pts], True, color, thickness)
        
        return output
    
    @staticmethod
    def draw_info_panel(frame: np.ndarray,
                        fps: float = 0,
                        is_calibrated: bool = False,
                        marker_status: Dict[int, bool] = None) -> np.ndarray:
        """Draw information panel."""
        output = frame.copy()
        
        # Panel background
        panel_height = 160
        cv2.rectangle(output, (10, 10), (260, panel_height), COLOR_INFO_PANEL, -1)
        cv2.rectangle(output, (10, 10), (260, panel_height), (0, 255, 0), 2)
        
        # FPS
        cv2.putText(output, f"FPS: {fps:.1f}", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Calibration status
        status_color = (0, 255, 0) if is_calibrated else (0, 0, 255)
        status_text = "CALIBRATED" if is_calibrated else "NOT CALIBRATED"
        cv2.putText(output, status_text, (20, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
        
        # Marker status
        if marker_status is not None:
            cv2.putText(output, "Markers:", (20, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            
            positions = {0: "TL", 1: "TR", 2: "BR", 3: "BL"}
            for i, detected in marker_status.items():
                color = (0, 255, 0) if detected else (0, 0, 255)
                symbol = "●" if detected else "○"
                text = f"{positions[i]}:{symbol}"
                x = 20 + (i % 2) * 70
                y = 105 + (i // 2) * 20
                cv2.putText(output, text, (x, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Instructions
        cv2.putText(output, "q:quit c:calibrate l:labels", (20, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        return output
    
    @staticmethod
    def draw_rank_file_labels(frame: np.ndarray,
                              grid_cells: List[GridCell]) -> np.ndarray:
        """Draw rank (1-8) and file (a-h) labels on board edges."""
        output = frame.copy()
        
        if not grid_cells:
            return output
        
        # Draw file labels (a-h) at bottom
        for col in range(8):
            cell = grid_cells[7 * 8 + col]  # Bottom row
            bottom_center = (cell.corners[2] + cell.corners[3]) / 2
            label = chr(ord('a') + col)
            
            pt = tuple(map(int, bottom_center + [0, 20]))
            cv2.putText(output, label, pt,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Draw rank labels (1-8) on left
        for row in range(8):
            cell = grid_cells[row * 8]  # Left column
            left_center = (cell.corners[0] + cell.corners[3]) / 2
            label = str(8 - row)
            
            pt = tuple(map(int, left_center + [-25, 5]))
            cv2.putText(output, label, pt,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        return output


# =============================================================================
# TEST FUNCTIONS
# =============================================================================

def test_with_camera():
    """Test board detection with live camera feed."""
    print("=" * 60)
    print("CHESS BOARD DETECTION TEST - CAMERA MODE")
    print("=" * 60)
    
    # Initialize components
    camera = CameraHandler()
    detector = ChessBoardDetector()
    aruco_viz = ArUcoVisualizer()
    board_viz = BoardVisualizer()
    
    if not camera.open():
        return
    
    print("\nControls:")
    print("  q - Quit")
    print("  c - Force recalibration")
    print("  l - Toggle cell labels")
    print("  g - Toggle checkerboard pattern")
    print("  s - Save current frame")
    print("=" * 60)
    
    # State
    show_labels = True
    show_checkerboard = False
    frame_count = 0
    fps = 0
    fps_start = time.time()
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                print("⚠️ Failed to read frame")
                continue
            
            # FPS calculation
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.time() - fps_start
                fps = 30 / elapsed if elapsed > 0 else 0
                fps_start = time.time()
            
            # Detect markers and get status
            markers = detector.aruco_detector.detect_markers(frame)
            marker_status = detector.aruco_detector.get_detection_status(markers)
            
            # Update board detection
            if not detector.is_calibrated:
                detector.detect_and_calibrate(frame)
            else:
                detector.update_detection(frame)
            
            # Start visualization
            output = frame.copy()
            
            # Draw ArUco markers
            output = aruco_viz.draw_markers(output, markers)
            
            # Draw grid if calibrated
            if detector.is_calibrated:
                grid_cells = detector.get_grid_cells()
                board_corners = detector.get_board_corners()
                
                if board_corners is not None:
                    output = board_viz.draw_board_outline(output, board_corners)
                
                output = board_viz.draw_grid(
                    output, grid_cells,
                    show_labels=show_labels,
                    show_checkerboard=show_checkerboard
                )
                
                output = board_viz.draw_rank_file_labels(output, grid_cells)
            
            # Draw info panel
            output = board_viz.draw_info_panel(
                output, fps, detector.is_calibrated, marker_status
            )
            
            # Display
            cv2.imshow("Chess Board Detection", output)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                detector._is_calibrated = False
                print("🔄 Forcing recalibration...")
            elif key == ord('l'):
                show_labels = not show_labels
                print(f"Labels: {'ON' if show_labels else 'OFF'}")
            elif key == ord('g'):
                show_checkerboard = not show_checkerboard
                print(f"Checkerboard: {'ON' if show_checkerboard else 'OFF'}")
            elif key == ord('s'):
                filename = f"board_capture_{frame_count}.jpg"
                cv2.imwrite(filename, frame)
                cv2.imwrite(f"board_capture_{frame_count}_viz.jpg", output)
                print(f"✅ Saved: {filename}")
            
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("✅ Resources released")


def test_with_image(image_path: str):
    """Test board detection with a static image."""
    print("=" * 60)
    print("CHESS BOARD DETECTION TEST - IMAGE MODE")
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
    detector = ChessBoardDetector()
    aruco_viz = ArUcoVisualizer()
    board_viz = BoardVisualizer()
    
    # Detect markers
    markers = detector.aruco_detector.detect_markers(frame)
    marker_status = detector.aruco_detector.get_detection_status(markers)
    
    print(f"\nMarker detection status:")
    positions = {0: "Board TL", 1: "Board TR", 2: "Board BR", 3: "Board BL"}
    for i, detected in marker_status.items():
        status = "✅ Detected" if detected else "❌ Not found"
        print(f"  ID {i} ({positions[i]}): {status}")
    
    # Calibrate
    success = detector.detect_and_calibrate(frame)
    
    if success:
        print("\n✅ Board calibration successful!")
        board_corners = detector.get_board_corners()
        print(f"\nBoard corners:")
        print(f"  Top-Left:     ({board_corners.top_left[0]:.1f}, {board_corners.top_left[1]:.1f})")
        print(f"  Top-Right:    ({board_corners.top_right[0]:.1f}, {board_corners.top_right[1]:.1f})")
        print(f"  Bottom-Right: ({board_corners.bottom_right[0]:.1f}, {board_corners.bottom_right[1]:.1f})")
        print(f"  Bottom-Left:  ({board_corners.bottom_left[0]:.1f}, {board_corners.bottom_left[1]:.1f})")
        
        print(f"\nGenerated {len(detector.get_grid_cells())} grid cells")
    else:
        print("\n❌ Board calibration failed - not all markers detected")
    
    # Visualize
    output = frame.copy()
    output = aruco_viz.draw_markers(output, markers)
    
    if detector.is_calibrated:
        grid_cells = detector.get_grid_cells()
        board_corners = detector.get_board_corners()
        
        output = board_viz.draw_board_outline(output, board_corners)
        output = board_viz.draw_grid(output, grid_cells, show_labels=True, show_checkerboard=True)
        output = board_viz.draw_rank_file_labels(output, grid_cells)
    
    output = board_viz.draw_info_panel(output, 0, detector.is_calibrated, marker_status)
    
    # Display
    print("\nPress any key to close...")
    cv2.imshow("Chess Board Detection - Image", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save result
    base, ext = os.path.splitext(image_path)
    result_path = f"{base}_grid_result{ext}"
    cv2.imwrite(result_path, output)
    print(f"✅ Result saved: {result_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Chess Board Detection Test",
        usage="%(prog)s --mode {camera,image} [image_path]"
    )
    parser.add_argument('--mode', type=str, required=True,
                       choices=['camera', 'image'],
                       help='Test mode: camera or image')
    parser.add_argument('image_path', type=str, nargs='?', default=None,
                       help='Image path (for image mode)')
    
    args = parser.parse_args()
    
    if args.mode == 'camera':
        test_with_camera()
    else:
        # Determine image path
        image_path = args.image_path if args.image_path else TEST_IMAGE_PATH
        
        if not os.path.isfile(image_path):
            print(f"❌ Error: Image file not found: {image_path}")
            print(f"   Please provide a valid image path or set TEST_IMAGE_PATH in the script.")
            return
        
        test_with_image(image_path)


if __name__ == "__main__":
    main()
