"""
Test_13_Camera_Realtime_Integration.py
======================================
Chess Game with Robot Arm + Camera Realtime Mode Integration

Features:
- Full Chess Game UI with Stockfish Engine
- Robot Arm Control via Arduino (4-DOF)
- TWO PLAY MODES:
  1. App Mode: Player clicks on UI to make moves (original)
  2. Camera Mode: Player physically moves pieces, camera detects the move
- Support for both White and Black player colors
- Move validation with backup for detection failures

Based on:
- Test_12_Update_Servo_Joint.py (main game + robot arm)
- Test_Chess_Game_Integration.py (camera vision system)

Author: Integrated Version
"""

import chess
import chess.engine
import pygame
import threading
import os
import sys
import time
import serial
import traceback
import cv2
import platform
import numpy as np
import atexit

import queue
import tkinter
from tkinter import *
from tkinter import font
from ctypes import sizeof
from typing import Mapping, Sized, List, Dict, Optional, Tuple

import Kinematic_v2

from path_config import PROJECT_PATH

# =============================================================================
# CAMERA VISION IMPORTS (from Test_Chess_Game_Integration.py)
# =============================================================================

# Add path to vision modules
VISION_MODULES_PATH = f"{PROJECT_PATH}/Test_Computer_Vision/Chess_Game_Detection"
sys.path.append(VISION_MODULES_PATH)

PARENT_PROJECT_PATH = os.path.dirname(PROJECT_PATH)

# Enhanced Perception System (với Camera Window)
try:
    from Chess_Perception_System import (
        CameraWindowManager,
        ChessPerceptionStateMachine,
        EnhancedCameraVisionSystem,
        SimpleHandDetector,
    )

    ENHANCED_PERCEPTION_AVAILABLE = True
    print("✅ Enhanced Perception System loaded (with Camera Window)")
except ImportError as e:
    ENHANCED_PERCEPTION_AVAILABLE = False
    print(f"⚠️ Enhanced Perception System not available: {e}")

# Try to import vision modules - if not available, camera mode will be disabled
CAMERA_VISION_AVAILABLE = False
try:
    from AruCo_Execution import (
        ArUcoDetector,
        ArUcoVisualizer,
        BoardCorners,
        CAMERA_ID,
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        CAMERA_FPS,
    )
    from Test_Chess_Board_Detection import (
        ChessBoardGridMapper,
        ChessBoardDetector,
        BoardVisualizer,
        GridCell,
    )
    from Test_Chess_Pieces_Detection import (
        ChessPieceDetector,
        PieceDetection,
        PieceVisualizer,
        CLASSES,
        COLORS,
        CLASS_TO_FEN,
    )

    CAMERA_VISION_AVAILABLE = True
    print("✅ Camera Vision modules loaded successfully")
except ImportError as e:
    print(f"⚠️ Camera Vision modules not available: {e}")
    print("   Camera Mode will be disabled")

# =============================================================================
# CONFIGURATION PATHS
# =============================================================================

if platform.system() == "Windows":
    STOCKFISH_PATH = (
        f"{PARENT_PROJECT_PATH}/stockfish/stockfish-windows-x86-64-avx2.exe"
    )
    YOLO_MODEL_PATH = f"{PROJECT_PATH}/YOLO_Model/best_v9.pt"
else:
    STOCKFISH_PATH = f"{PARENT_PROJECT_PATH}/stockfish/stockfish-android-armv8-dotprod"
    YOLO_MODEL_PATH = f"{PROJECT_PATH}/YOLO_Model/best_v9.engine"

# Camera settings
CAMERA_SETTINGS_MODULE_PATH = f"{PROJECT_PATH}/Test_Computer_Vision/Camera_Setting"
sys.path.append(CAMERA_SETTINGS_MODULE_PATH)

try:
    from Camera_Settings_Manager import EnhancedCameraHandler, CAMERA_PARAMS

    USING_SHARED_CAMERA_MODULE = True
    print("✅ Using shared Camera_Settings_Manager module")
except ImportError:
    USING_SHARED_CAMERA_MODULE = False
    print("⚠️ Camera_Settings_Manager not found, using built-in camera handler")

# =============================================================================
# PIECE TYPE MAPPING
# =============================================================================

# Center crop config
CROP_SIZE = 1056

PIECE_TYPE_MAP = {
    "bishop": chess.BISHOP,
    "king": chess.KING,
    "knight": chess.KNIGHT,
    "pawn": chess.PAWN,
    "queen": chess.QUEEN,
    "rook": chess.ROOK,
}

# =============================================================================
# FALLBACK CAMERA HANDLER
# =============================================================================

if not USING_SHARED_CAMERA_MODULE:
    print("⚠️ Using fallback EnhancedCameraHandler")

    class EnhancedCameraHandler:
        """Fallback camera handler if shared module not available"""

        def __init__(self, camera_id=0, width=1280, height=720, fps=30):
            self.camera_id = camera_id
            self.width = width
            self.height = height
            self.fps = fps
            self.cap = None

        def open(self, with_settings_control=True):
            if platform.system() == "Windows":
                self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_V4L2)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                return False
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            for _ in range(10):
                self.cap.read()
            print(f"✅ Camera: {self.width}x{self.height}")
            return True

        def read(self):
            return self.cap.read() if self.cap else (False, None)

        def handle_key(self, key):
            return None

        def get_settings(self):
            return {}

        def is_autofocus_enabled(self):
            return False

        def save_settings(self):
            pass

        def load_settings(self):
            pass

        def release(self):
            if self.cap:
                self.cap.release()


# =============================================================================
# PIECE-TO-GRID MAPPER (from Test_Chess_Game_Integration.py)
# =============================================================================

if CAMERA_VISION_AVAILABLE:

    class PieceGridMapper:
        """Maps detected pieces to grid cells and generates board state."""

        TALL_PIECES = {"king", "queen", "bishop", "rook", "knight"}

        def __init__(self, grid_mapper: ChessBoardGridMapper):
            self.grid_mapper = grid_mapper
            self.board_state: List[List[Optional[str]]] = [[None] * 8 for _ in range(8)]
            self._piece_to_cell_map: Dict[int, GridCell] = {}

        def is_tall_piece(self, piece: PieceDetection) -> bool:
            return piece.piece_type.lower() in self.TALL_PIECES

        def map_piece_to_cell(self, piece: PieceDetection) -> Optional[GridCell]:
            if self.is_tall_piece(piece):
                return self._map_by_bottom_overlap(piece)
            return self._map_by_bottom_center(piece)

        def _map_by_bottom_center(self, piece: PieceDetection) -> Optional[GridCell]:
            return self.grid_mapper.get_cell_at_point(piece.bottom_center)

        def _map_by_bottom_overlap(self, piece: PieceDetection) -> Optional[GridCell]:
            bottom_bbox = piece.bottom_region
            max_overlap, best_cell = 0, None

            for cell in self.grid_mapper.grid_cells:
                overlap = cell.overlap_area(bottom_bbox)
                if overlap > max_overlap:
                    max_overlap, best_cell = overlap, cell

            return (
                best_cell
                if best_cell and max_overlap >= 10
                else self._map_by_bottom_center(piece)
            )

        def update_board_state(
            self, pieces: List[PieceDetection]
        ) -> List[List[Optional[str]]]:
            self.board_state = [[None] * 8 for _ in range(8)]
            self._piece_to_cell_map = {}

            for i, piece in enumerate(pieces):
                cell = self.map_piece_to_cell(piece)
                if cell and self.board_state[cell.row][cell.col] is None:
                    self.board_state[cell.row][cell.col] = piece.fen_symbol
                    self._piece_to_cell_map[i] = cell

            return self.board_state

        def generate_fen_position(self) -> str:
            fen_rows = []
            for row in self.board_state:
                fen_row, empty = "", 0
                for cell in row:
                    if cell is None:
                        empty += 1
                    else:
                        if empty > 0:
                            fen_row += str(empty)
                            empty = 0
                        fen_row += cell
                if empty > 0:
                    fen_row += str(empty)
                fen_rows.append(fen_row)
            return "/".join(fen_rows)

        def generate_full_fen(
            self, active_color="w", castling="-", en_passant="-", halfmove=0, fullmove=1
        ) -> str:
            return f"{self.generate_fen_position()} {active_color} {castling} {en_passant} {halfmove} {fullmove}"


# =============================================================================
# CAMERA VISION SYSTEM FOR REALTIME DETECTION
# =============================================================================


class CameraVisionSystem:
    """
    Complete camera vision system for detecting chess board state.
    Integrates ArUco markers, board grid mapping, and YOLO piece detection.
    """

    def __init__(self, yolo_model_path=YOLO_MODEL_PATH):
        self.yolo_model_path = yolo_model_path
        self.camera = None
        self.board_detector = None
        self.piece_detector = None
        self.piece_mapper = None

        self._is_initialized = False
        self._is_board_calibrated = False
        self._detected_pieces = []

        # Store last valid board state for comparison
        self.last_board_state = None
        self.current_board_state = None

        # Crop offset (updated mỗi frame, dùng cho display mapping nếu cần)
        self._crop_offset = (0, 0)

    def initialize(self) -> bool:
        """Initialize all vision components."""
        if not CAMERA_VISION_AVAILABLE:
            print("❌ Camera Vision modules not available")
            return False

        print("=" * 60)
        print("CAMERA VISION SYSTEM - INITIALIZATION")
        print("=" * 60)

        try:
            # Initialize board detector
            self.board_detector = ChessBoardDetector()
            print("✅ Board detector initialized")

            # Initialize piece detector
            self.piece_detector = ChessPieceDetector(model_path=self.yolo_model_path)
            if not self.piece_detector.initialize():
                print("❌ Failed to initialize piece detector")
                return False
            print("✅ Piece detector initialized")

            # Initialize camera
            self.camera = EnhancedCameraHandler(
                camera_id=CAMERA_ID if CAMERA_VISION_AVAILABLE else 0,
                width=CAMERA_WIDTH if CAMERA_VISION_AVAILABLE else 1280,
                height=CAMERA_HEIGHT if CAMERA_VISION_AVAILABLE else 720,
            )
            if not self.camera.open(with_settings_control=False):
                print("❌ Failed to open camera")
                return False
            print("✅ Camera initialized")

            self._is_initialized = True
            print("=" * 60)
            print("✅ Camera Vision System ready")
            print("=" * 60)
            return True

        except Exception as e:
            print(f"❌ Failed to initialize vision system: {e}")
            traceback.print_exc()
            return False

    @staticmethod
    def center_crop(frame, crop_size=CROP_SIZE):
        h, w = frame.shape[:2]
        if w < crop_size or h < crop_size:
            return frame, 0, 0
        x1 = (w - crop_size) // 2
        y1 = (h - crop_size) // 2
        return frame[y1 : y1 + crop_size, x1 : x1 + crop_size], x1, y1

    @staticmethod
    def draw_crop_overlay(frame, crop_size=CROP_SIZE):
        output = frame.copy()
        h, w = output.shape[:2]
        x1 = (w - crop_size) // 2
        y1 = (h - crop_size) // 2
        x2, y2 = x1 + crop_size, y1 + crop_size

        # Tối vùng ngoài
        overlay = output.copy()
        overlay[:y1, :] = (overlay[:y1, :] * 0.3).astype(np.uint8)
        overlay[y2:, :] = (overlay[y2:, :] * 0.3).astype(np.uint8)
        overlay[y1:y2, :x1] = (overlay[y1:y2, :x1] * 0.3).astype(np.uint8)
        overlay[y1:y2, x2:] = (overlay[y1:y2, x2:] * 0.3).astype(np.uint8)
        output = overlay

        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cx, cy = w // 2, h // 2
        cv2.line(output, (cx - 30, cy), (cx + 30, cy), (0, 255, 0), 1)
        cv2.line(output, (cx, cy - 30), (cx, cy + 30), (0, 255, 0), 1)
        cv2.putText(
            output,
            f"CROP: {crop_size}x{crop_size} - Press O to close",
            (x1 + 10, y1 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        return output

    def calibrate_board(self, frame=None) -> bool:
        """Calibrate board detection using current camera frame."""
        if not self._is_initialized:
            return False

        try:
            if frame is None:
                ret, frame = self.camera.read()
                if not ret:
                    print("❌ Failed to read frame for calibration")
                    return False

            # Crop trước khi calibrate (tất cả processing trên crop space)
            crop, ox, oy = self.center_crop(frame, CROP_SIZE)
            self._crop_offset = (ox, oy)
            success = self.board_detector.detect_and_calibrate(crop)

            if success:
                self.piece_mapper = PieceGridMapper(self.board_detector.grid_mapper)
                self._is_board_calibrated = True
                print("✅ Board calibration successful")
                return True
            else:
                print("❌ Board calibration failed")
                return False

        except Exception as e:
            print(f"❌ Calibration error: {e}")
            return False

    def capture_board_state(self) -> Optional[List[List[Optional[str]]]]:
        """
        Capture current board state from camera.
        Returns 8x8 grid with FEN symbols or None for empty squares.
        """
        if not self._is_initialized or not self._is_board_calibrated:
            return None

        try:
            ret, frame = self.camera.read()
            if not ret:
                return None

            # Center crop — all processing on crop space
            crop, ox, oy = self.center_crop(frame, CROP_SIZE)
            self._crop_offset = (ox, oy)

            # Update board detection on crop
            self.board_detector.update_detection(crop)

            # Detect pieces on crop
            self._detected_pieces = self.piece_detector.detect(crop)

            # Map pieces to grid (tọa độ đều trong crop space → khớp nhau)
            self.current_board_state = self.piece_mapper.update_board_state(
                self._detected_pieces
            )

            return self.current_board_state

        except Exception as e:
            print(f"❌ Error capturing board state: {e}")
            return None

    def get_fen_position(self) -> Optional[str]:
        """Get FEN position string from current board state."""
        if not self._is_board_calibrated or self.piece_mapper is None:
            return None
        return self.piece_mapper.generate_fen_position()

    def save_current_state_as_reference(self):
        """Save current board state as reference for move detection."""
        self.last_board_state = (
            self.current_board_state.copy() if self.current_board_state else None
        )

    def detect_move_from_state_change(
        self, player_color: chess.Color
    ) -> Optional[chess.Move]:
        """
        Detect player's move by comparing current state with last saved state.

        Args:
            player_color: The color of the player who made the move (chess.WHITE or chess.BLACK)

        Returns:
            chess.Move if a valid move is detected, None otherwise
        """
        if self.last_board_state is None or self.current_board_state is None:
            return None

        # Find differences between states
        from_square = None
        to_square = None
        captured_square = None

        for row in range(8):
            for col in range(8):
                old_piece = self.last_board_state[row][col]
                new_piece = self.current_board_state[row][col]

                if old_piece != new_piece:
                    square = chess.square(col, 7 - row)  # Convert to chess square

                    # Piece disappeared from this square
                    if old_piece is not None and new_piece is None:
                        # Check if it's player's piece (potential from_square)
                        is_white_piece = old_piece.isupper()
                        if (player_color == chess.WHITE and is_white_piece) or (
                            player_color == chess.BLACK and not is_white_piece
                        ):
                            from_square = square
                        else:
                            # Opponent's piece captured
                            captured_square = square

                    # Piece appeared at this square
                    elif new_piece is not None and old_piece is None:
                        to_square = square

                    # Piece changed (capture)
                    elif old_piece is not None and new_piece is not None:
                        # Check if new piece is player's
                        is_new_white = new_piece.isupper()
                        if (player_color == chess.WHITE and is_new_white) or (
                            player_color == chess.BLACK and not is_new_white
                        ):
                            from_square = None  # We need to find where it came from
                            to_square = square

        # Handle capture case where to_square is also the captured_square
        if captured_square is not None and to_square is None:
            to_square = captured_square

        if from_square is not None and to_square is not None:
            # Check for promotion (pawn reaching last rank)
            promotion = None
            if from_square is not None:
                from_row = 7 - (chess.square_rank(from_square))
                to_row = 7 - (chess.square_rank(to_square))
                old_piece = self.last_board_state[from_row][
                    chess.square_file(from_square)
                ]

                if old_piece and old_piece.lower() == "p":
                    if (
                        player_color == chess.WHITE
                        and chess.square_rank(to_square) == 7
                    ) or (
                        player_color == chess.BLACK
                        and chess.square_rank(to_square) == 0
                    ):
                        # Default to queen promotion
                        promotion = chess.QUEEN

            try:
                move = chess.Move(from_square, to_square, promotion=promotion)
                return move
            except:
                return None

        return None

    def get_visualization_frame(self) -> Optional[np.ndarray]:
        """Get current camera frame with visualization overlays."""
        if not self._is_initialized:
            return None

        try:
            ret, frame = self.camera.read()
            if not ret:
                return None

            output = frame.copy()

            # Draw ArUco markers
            if self._is_board_calibrated:
                markers = self.board_detector.aruco_detector.detect_markers(frame)
                aruco_viz = ArUcoVisualizer()
                output = aruco_viz.draw_markers(output, markers)

                # Draw grid
                grid_cells = self.board_detector.get_grid_cells()
                board_viz = BoardVisualizer()
                output = board_viz.draw_grid(
                    output, grid_cells, show_labels=True, show_checkerboard=False
                )

            # Draw piece detections
            if self._detected_pieces:
                piece_viz = PieceVisualizer()
                output = piece_viz.draw_detections(output, self._detected_pieces)

            return output

        except Exception as e:
            print(f"❌ Error getting visualization: {e}")
            return None

    def shutdown(self):
        """Release all resources."""
        if self.camera:
            self.camera.release()
        print("✅ Camera Vision System shutdown")


# =============================================================================
# SAFETY AND CLEANUP FUNCTIONS
# =============================================================================


def safe_pygame_quit():
    """Safely quit pygame only if it's initialized"""
    try:
        if pygame.get_init():
            pygame.quit()
            print("Pygame quit successfully")
    except:
        pass


# Register cleanup function to run on exit:
def emergency_cleanup():
    """Emergency cleanup function registered with atexit"""
    print("Running emergency cleanup...")

    # Try to close serial
    try:
        if "data_serial" in globals() and data_serial and data_serial.is_open:
            data_serial.close()
    except:
        pass

    # Try to quit pygame
    try:
        safe_pygame_quit()
    except:
        pass

    print("Emergency cleanup complete")


# Register the emergency cleanup
atexit.register(emergency_cleanup)


def cleanup_serial():
    """Safely close serial connection"""
    global data_serial
    try:
        if data_serial and data_serial.is_open:
            print("Closing serial port...")
            data_serial.close()
            print("Serial port closed.")
    except Exception as e:
        print(f"Error closing serial port: {e}")


# Serial port - will be connected via ARDUINO INTEGRATION UI
data_serial = None

# ---------------------------------------- Theta Calculation ---------------------------------- #

# Previous angle values for each joint
Joint_1_Theta_OLD = 0.0  # Base (Motor A)
Joint_2_Theta_OLD = 0.0  # Shoulder (Motors B - 2&3 together)
Joint_3_Theta_OLD = 0.0  # Elbow (Motor C)
Joint_4_Theta_OLD = 0.0  # Wrist (Motor D)

# Previous direction values
Direction_Joint_1_OLD = "+"  # Base
Direction_Joint_2_OLD = "+"  # Shoulder
Direction_Joint_3_OLD = "+"  # Elbow
Direction_Joint_4_OLD = "+"  # Wrist

# Motor settings
MicroSteps = 16
Pulley_Ratio_Joint_1 = 5  # Base: pulley 16/80
Pulley_Ratio_Joint_2 = 4  # Shoulder: pulley 20/80
Pulley_Ratio_Joint_3 = 4  # Elbow: pulley 20/80
Pulley_Ratio_Joint_4 = 3.75  # Wrist: pulley 16/60

Step_Pulley_Ratio_1 = MicroSteps * Pulley_Ratio_Joint_1  # = 80
Step_Pulley_Ratio_2 = MicroSteps * Pulley_Ratio_Joint_2  # = 64
Step_Pulley_Ratio_3 = MicroSteps * Pulley_Ratio_Joint_3  # = 64
Step_Pulley_Ratio_4 = MicroSteps * Pulley_Ratio_Joint_4  # = 60

Angle_Moving_One_Step = 360.0 / 200.0  # = 1.8 degrees per step

MAX_SAFE_PULSES = 14000  # Safety / config


def Theta_Calculation_Transformed(
    Joint_1_Theta_NEW, Joint_2_Theta_NEW, Joint_3_Theta_NEW, Joint_4_Theta_NEW
):
    """Calculate pulse steps and directions for each joint.
    Joint 1: Base (Motor A - motor 1)
    Joint 2: Shoulder (Motors B - both motor 2 & 3)
    Joint 3: Elbow (Motor C - motor 4)
    Joint 4: Wrist (Motor D - motor 5)
    """
    global Joint_1_Theta_OLD, Joint_2_Theta_OLD, Joint_3_Theta_OLD, Joint_4_Theta_OLD
    global Direction_Joint_1_OLD, Direction_Joint_2_OLD, Direction_Joint_3_OLD, Direction_Joint_4_OLD

    # Calculate angle differences for stepper joints (1, 2, 3)
    Angle_Diff_Joint_1 = abs(float(Joint_1_Theta_NEW) - float(Joint_1_Theta_OLD))
    Angle_Diff_Joint_2 = abs(float(Joint_2_Theta_NEW) - float(Joint_2_Theta_OLD))
    Angle_Diff_Joint_3 = abs(float(Joint_3_Theta_NEW) - float(Joint_3_Theta_OLD))
    Angle_Diff_Joint_4 = abs(float(Joint_4_Theta_NEW) - float(Joint_4_Theta_OLD))

    # Calculate pulse steps for stepper motors only (Joints 1, 2, 3)
    Pulse_Step_Joint_1 = round(
        (Angle_Diff_Joint_1 / Angle_Moving_One_Step) * Step_Pulley_Ratio_1
    )
    Pulse_Step_Joint_2 = round(
        (Angle_Diff_Joint_2 / Angle_Moving_One_Step) * Step_Pulley_Ratio_2
    )
    Pulse_Step_Joint_3 = round(
        (Angle_Diff_Joint_3 / Angle_Moving_One_Step) * Step_Pulley_Ratio_3
    )
    Pulse_Step_Joint_4 = round(
        (Angle_Diff_Joint_4 / Angle_Moving_One_Step) * Step_Pulley_Ratio_4
    )

    # Safety clamp
    Pulse_Step_Joint_1 = max(min(Pulse_Step_Joint_1, MAX_SAFE_PULSES), 0)
    Pulse_Step_Joint_2 = max(min(Pulse_Step_Joint_2, MAX_SAFE_PULSES), 0)
    Pulse_Step_Joint_3 = max(min(Pulse_Step_Joint_3, MAX_SAFE_PULSES), 0)
    Pulse_Step_Joint_4 = max(min(Pulse_Step_Joint_4, MAX_SAFE_PULSES), 0)

    # Update directions only if angle changed
    if float(Joint_1_Theta_NEW) != float(Joint_1_Theta_OLD):
        Direction_Joint_1_OLD = (
            "-" if float(Joint_1_Theta_NEW) > float(Joint_1_Theta_OLD) else "+"
        )
    Direction_Joint_1 = Direction_Joint_1_OLD

    if float(Joint_2_Theta_NEW) != float(Joint_2_Theta_OLD):
        Direction_Joint_2_OLD = (
            "-" if float(Joint_2_Theta_NEW) > float(Joint_2_Theta_OLD) else "+"
        )
    Direction_Joint_2 = Direction_Joint_2_OLD

    if float(Joint_3_Theta_NEW) != float(Joint_3_Theta_OLD):
        Direction_Joint_3_OLD = (
            "+" if float(Joint_3_Theta_NEW) > float(Joint_3_Theta_OLD) else "-"
        )
    Direction_Joint_3 = Direction_Joint_3_OLD

    if float(Joint_4_Theta_NEW) != float(Joint_4_Theta_OLD):
        Direction_Joint_4_OLD = (
            "+" if float(Joint_4_Theta_NEW) > float(Joint_4_Theta_OLD) else "-"
        )
    Direction_Joint_4 = Direction_Joint_4_OLD

    # Create list of motor commands
    # A = Joint 1 (Base)
    # B = Joint 2 (Shoulder - controls BOTH motor 2 & 3 in Arduino)
    # C = Joint 3 (Elbow)
    # D = Joint 4 (Wrist)

    # Build list for **steppers only** Joints (A, B, C, D)
    # B will be applied to both stepper motors (2 & 3) on Arduino
    steppermotor_commands = [
        (Pulse_Step_Joint_1, Direction_Joint_1, "A"),
        (Pulse_Step_Joint_2, Direction_Joint_2, "B"),
        (Pulse_Step_Joint_3, Direction_Joint_3, "C"),
        (Pulse_Step_Joint_4, Direction_Joint_4, "D"),
    ]

    # Sort by pulse step (descending)
    steppermotor_commands_sorted = sorted(
        steppermotor_commands, key=lambda x: x[0], reverse=True
    )

    # Build command string with prefix "M" for stepper batch
    commandsend_joints = "M" + "".join(
        f"{joint_pulse_step}{joint_direction}{joint_id}"
        for joint_pulse_step, joint_direction, joint_id in steppermotor_commands_sorted
        if joint_pulse_step > 0
    )

    # Debug prints
    print(
        f"\n[DEBUG] Pulses: J1={Pulse_Step_Joint_1}, J2={Pulse_Step_Joint_2}, J3={Pulse_Step_Joint_3}, J4={Pulse_Step_Joint_4}"
    )
    print(f"[DEBUG] Serial Send Command: {commandsend_joints}")

    # IMPORTANT: Return command and new angles (do NOT update OLD here)
    return commandsend_joints, (
        Joint_1_Theta_NEW,
        Joint_2_Theta_NEW,
        Joint_3_Theta_NEW,
        Joint_4_Theta_NEW,
    )


# --- Serial handshaking and moves - Communication with Arduino ---

SERIAL_TIMEOUT_SEC = 40.0
START_CALIB_TIMEOUT_SEC = 90.0  # Arduino cần ~35s, đặt 90s để có buffer

ACK_STRING = [
    "PONG",
    "DONE_MOTOR_MOVING_ACTION",
    "DONE_MOTOR_NOT_MOVING_ACTION",
    "DONE_START_ACTION",
    "DONE_STOP_ACTION",
    "ARM_ALREADY_STARTED",
    "ARM_ALREADY_STOPPED",
    "DONE_GRIPPED_ACTION",
    "DONE_RELEASED_ACTION",
    "GRIPPER_ALREADY_OPEN",
    "GRIPPER_ALREADY_CLOSED",
    "PLEASE_START_CALIBRATING_THE_ARM_FIRST",
]  # what Arduino sends when a command batch completes


def send_and_wait(commandsend: str, timeout: float = SERIAL_TIMEOUT_SEC):
    """
    Write 'commandsend' to serial, then block until Arduino echoes ACK_STRING
    (or timeout expires). Raises TimeoutError on timeout.
    """
    try:
        if not data_serial or not data_serial.is_open:
            print("Serial port not open, skipping command")
            return False

        data_serial.write((commandsend + "\n").encode())

        start = time.time()

        while True:
            # Non-blocking read with timeout
            if data_serial.in_waiting > 0:
                line = data_serial.readline().decode().strip()
                if line:
                    print(f"Arduino says: {line}")
                    print()
                    if line in ACK_STRING:  # Check in list
                        return True

            # Check timeout
            if time.time() - start > timeout:
                print(f"[TIMEOUT] No ACK for: {commandsend}")
                # Ngăn ACK đến muộn bị đọc nhầm bởi lệnh tiếp theo
                try:
                    time.sleep(0.3)  # chờ brief phòng ACK đang mid-transmission
                    data_serial.reset_input_buffer()
                    print("[TIMEOUT] Input buffer flushed after timeout")
                except Exception:
                    pass
                return False

            # Small delay to prevent CPU spinning
            time.sleep(0.01)

    except Exception as e:
        print(f"Error in send_and_wait: {e}")
        return False


def confirm_update_old_angles(a1, a2, a3, a4):
    """Update OLD angles only after Arduino confirms movement"""
    global Joint_1_Theta_OLD, Joint_2_Theta_OLD, Joint_3_Theta_OLD, Joint_4_Theta_OLD
    Joint_1_Theta_OLD = float(a1)
    Joint_2_Theta_OLD = float(a2)
    Joint_3_Theta_OLD = float(a3)
    Joint_4_Theta_OLD = float(a4)
    print(f"[CONFIRM] Updated OLD: {a1}, {a2}, {a3}, {a4} \n")


def move_arm(command_data, timeout=SERIAL_TIMEOUT_SEC):
    """
    Send command and update OLD only on success.
    Accepts:
      - list/tuple of 4 numbers [t1, t2, t3, t4]: raw angles,
        pulse computed NOW against current OLD (correct delta from current position)
      - plain string: direct serial command (G, R, S, T, etc.)
    """
    try:
        if not data_serial or not data_serial.is_open:
            print("Serial port not available, skipping arm movement")
            return False

        # Raw angles [t1, t2, t3, t4] — compute pulse at call time
        if (
            isinstance(command_data, (list, tuple))
            and len(command_data) == 4
            and isinstance(command_data[0], (int, float))
        ):
            pulse_str, new_angles = Theta_Calculation_Transformed(*command_data)
            if send_and_wait(pulse_str):
                confirm_update_old_angles(*new_angles)
                return True
            else:
                print("[move_arm] Failed - OLD not updated")
                return False
        else:
            # Plain string command (G, R, S, T, etc.)
            return send_and_wait(command_data)

    except Exception as e:
        print(f"Error moving arm: {e}")
        return False


# ─── ARM WORKER — single serial thread, FIFO queue ─────────────────────────
class ArmWorker:
    """
    Single background thread that serialises all Arduino commands.
    Callers submit via submit_angles() or submit_raw(); the worker
    dequeues one item at a time, sends it, waits for ACK, then proceeds.
    This guarantees:
      - No concurrent serial access (no lock needed anywhere else).
      - Pulse deltas are computed AFTER the previous move confirms OLD angles.
      - UI never freezes (all blocking is off the main thread).
    """

    def __init__(self):
        self._q = queue.Queue()
        self._busy = False
        self._busy_lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ── public API ──────────────────────────────────────────────────────────

    def submit_angles(self, t1, t2, t3, t4, on_done=None):
        """Queue a joint-angle move.  on_done(success: bool) called after ACK."""
        self._q.put(("move", t1, t2, t3, t4, on_done))

    def submit_raw(self, cmd: str, on_done=None, timeout=SERIAL_TIMEOUT_SEC):
        """Queue a raw serial command (S/T/G/R).  on_done(success) after ACK."""
        self._q.put(("raw", cmd, on_done, timeout))

    def cancel_pending(self):
        """
        Drain all queued (not yet started) items.
        Fires on_done(False) for each so callers can restore UI state.
        """
        while True:
            try:
                item = self._q.get_nowait()
                on_done = item[-1]
                if on_done:
                    try:
                        on_done(False)
                    except Exception:
                        pass
            except queue.Empty:
                break

    def is_busy(self) -> bool:
        with self._busy_lock:
            return self._busy

    # ── internal ────────────────────────────────────────────────────────────

    def _set_busy(self, val: bool):
        with self._busy_lock:
            self._busy = val

    def _loop(self):
        while self._running:
            try:
                item = self._q.get(timeout=0.1)
            except queue.Empty:
                self._set_busy(False)  # nothing queued → truly idle
                continue

            self._set_busy(True)
            on_done = item[-1]
            success = False
            try:
                kind = item[0]
                if kind == "move":
                    _, t1, t2, t3, t4, _ = item
                    # Pass raw angles → move_arm calls Theta_Calculation_Transformed
                    # internally after OLD is confirmed current (same path as chess game)
                    success = move_arm([t1, t2, t3, t4])
                elif kind == "raw":
                    _, cmd_str, _, t = item
                    success = move_arm(cmd_str, timeout=t)
            except Exception as e:
                print(f"[ArmWorker] Error: {e}")
            finally:
                if on_done:
                    try:
                        on_done(success)
                    except Exception:
                        pass
                self._q.task_done()


arm_worker = ArmWorker()
print("[ArmWorker] Started — single serial worker thread ready")


def gripper_released():
    """Gripper release with safety check"""
    try:
        if not data_serial or not data_serial.is_open:
            print("Serial port not available, skipping gripper release")
            return False
        return send_and_wait("R")
    except Exception as e:
        print(f"Error releasing gripper: {e}")
        return False


def gripper_gripped():
    """Gripper grip with safety check"""
    try:
        if not data_serial or not data_serial.is_open:
            print("Serial port not available, skipping gripper grip")
            return False
        return send_and_wait("G")
    except Exception as e:
        print(f"Error gripping: {e}")
        return False


# def move_piece(from_pulse, to_pulse):
#     """Full pick_and_place with safety checks"""
#     try:
#         if not data_serial or not data_serial.is_open:
#             print("Serial port not available, skipping piece movement")
#             return False
#         gripper_released()
#         move_arm(from_pulse)
#         gripper_gripped()
#         move_arm(to_pulse)
#         gripper_released()
#         return True
#     except Exception as e:
#         print(f"Error moving piece: {e}")
#         return False


def move_piece_with_sub(
    from_angles, to_angles, sub_from_angles=None, sub_to_angles=None
):
    """Pick-and-place with sub-coordinate approach path:
    sub_A → A (grip) → sub_A → sub_B → B (release) → sub_B
    Mỗi bước đều được kiểm tra — nếu thất bại thì dừng ngay,
    không để arm tiếp tục với OLD sai.
    """
    try:
        if not data_serial or not data_serial.is_open:
            print("Serial port not available, skipping piece movement")
            return False

        # 0. Release gripper trước khi bắt đầu
        if not gripper_released():
            print("[move_piece_with_sub] FAIL: gripper_released")
            return False

        # 1. Hover above A
        if sub_from_angles is not None:
            if not move_arm(sub_from_angles):
                print("[move_piece_with_sub] FAIL: move to sub_A")
                return False

        # 2. Descend to A
        if not move_arm(from_angles):
            print("[move_piece_with_sub] FAIL: move to A")
            return False

        # 3. Grip
        if not gripper_gripped():
            print("[move_piece_with_sub] FAIL: gripper_gripped")
            return False

        # 4. Rise back to sub_A
        if sub_from_angles is not None:
            if not move_arm(sub_from_angles):
                print("[move_piece_with_sub] FAIL: rise to sub_A")
                return False

        # 5. Move to hover above B
        if sub_to_angles is not None:
            if not move_arm(sub_to_angles):
                print("[move_piece_with_sub] FAIL: move to sub_B")
                return False

        # 6. Descend to B
        if not move_arm(to_angles):
            print("[move_piece_with_sub] FAIL: move to B")
            return False

        # 7. Release at B
        if not gripper_released():
            print("[move_piece_with_sub] FAIL: gripper_released at B")
            return False

        # 8. Rise back to sub_B
        if sub_to_angles is not None:
            if not move_arm(sub_to_angles):
                print("[move_piece_with_sub] FAIL: rise to sub_B")
                return False

        return True

    except Exception as e:
        print(f"Error moving piece with sub: {e}")
        return False


# ---------------------------------------- END Theta Calculation ---------------------------------- #


# ---------------------------------------- Tkinter -------------------------------------------- #


def on_closing():
    """Handle window close event to prevent kernel from hanging"""
    print("Closing application...")

    try:
        game = globals().get("game", None)
        if game:
            game.shutdown()
            pygame.time.wait(200)
    except Exception as e:
        print(f"Error during game shutdown in on_closing: {e}")

    # Close serial port first
    cleanup_serial()

    # Destroy all Tkinter windows
    try:
        if Config_UI:
            Config_UI.quit()
            Config_UI.destroy()
    except:
        pass

    try:
        if ini_UI:
            ini_UI.quit()
            ini_UI.destroy()
    except:
        pass

    # Exit the program
    sys.exit(0)


def Arm_Control_Action():
    """Switch from initial UI to config UI"""
    ini_UI.withdraw()  # Hide initial screen instead of destroying
    Config_UI.deiconify()  # Show config screen


def Chess_Game_Action():
    """Switch from initial UI to chess game"""
    ini_UI.withdraw()  # Hide initial screen instead of destroying
    Chess_Game()


def Home_Action():
    """Switch back from config UI to initial UI"""
    Config_UI.withdraw()  # Hide config screen
    ini_UI.deiconify()  # Show initial screen


def Chess_Home_Action():
    """Switch back from chess game to initial UI"""
    safe_pygame_quit()  # Close pygame window
    ini_UI.deiconify()  # Show initial Tkinter screen


# Create main windows
Config_UI = Tk()  # Main config interface
ini_UI = Toplevel(Config_UI)  # Initial screen as toplevel

# Configure initial UI
ini_UI.title("ROBOT 4 DOF ARM CONTROL INTERFACE")
ini_UI.geometry("900x500")

# Handle window close events
ini_UI.protocol("WM_DELETE_WINDOW", on_closing)
Config_UI.protocol("WM_DELETE_WINDOW", on_closing)

# Load background image (comment out if image file doesn't exist)
try:
    MC = PhotoImage(file=f"{PROJECT_PATH}/assets/robot_child_chess.png")
    Label(ini_UI, image=MC).place(x=0, y=0)
    Label(ini_UI, image=MC).grid()
except:
    print("Background image not found, continuing without image")

Label(
    ini_UI,
    text="Thesis : Autonomous robot arm playing chess \nLê Quốc Định - 10221009 - ECE2021 - VGU",
    font=("Arial", 18, "bold"),
    fg="black",
    bg="#e4e263",
    border="10.0",
    borderwidth="5.0",
).place(x=160, y=120)

# Initial UI buttons
Button(
    ini_UI,
    text="ARM CONTROL INTERFACE",
    font="Times 15 bold",
    bg="#11b4dd",
    fg="black",
    command=lambda: Arm_Control_Action(),
).place(x=280, y=230)

Button(
    ini_UI,
    text="CHESS GAME INTERFACE",
    font="Times 15 bold",
    bg="#11b4dd",
    fg="black",
    command=lambda: Chess_Game_Action(),
).place(x=290, y=280)

# Hide config UI initially
Config_UI.withdraw()

# Global variables
x_axis = 15
y_axis = 30
y_lable_IK = 350
value1 = 0
value2 = 0
value3 = 0
value4 = 0
x = 0

background_color = "#FFEBCD"

# Configure main UI
Config_UI.geometry("1265x740")
Config_UI.title("ARM CONTROL INTERFACE")
Config_UI.configure(bg=background_color)


# Function definitions
def slider_theta1_value(x):
    """Get and display theta1 slider value"""
    value1 = slider_theta1.get()
    txb_slider_theta1.delete(0, END)
    txb_slider_theta1.insert(0, value1)
    return value1


def slider_theta2_value(x):
    """Get and display theta2 slider value"""
    txb_slider_theta2.delete(0, END)
    value2 = slider_theta2.get()
    txb_slider_theta2.insert(0, value2)
    return value2


def slider_theta3_value(x):
    """Get and display theta3 slider value"""
    txb_slider_theta3.delete(0, END)
    value3 = slider_theta3.get()
    txb_slider_theta3.insert(0, value3)
    return value3


def slider_theta4_value(x):
    """Get and display theta4 slider value"""
    txb_slider_theta4.delete(0, END)
    value4 = slider_theta4.get()
    txb_slider_theta4.insert(0, value4)
    return value4


def FK(x):
    """Calculate and display forward kinematics"""
    # Clear previous data
    txb_Px_FK.delete(0, END)
    txb_Py_FK.delete(0, END)
    txb_Pz_FK.delete(0, END)
    txb_Theta_FK.delete(0, END)

    # Get current slider values
    value1 = slider_theta1_value(x)
    value2 = slider_theta2_value(x)
    value3 = slider_theta3_value(x)
    value4 = slider_theta4_value(x)

    # Calculate forward kinematics
    result = Kinematic_v2.Forward_Kinematic(value1, value2, value3, value4)
    Px, Py, Pz, theta = result[0], result[1], result[2], result[3]

    # Display results
    txb_Px_FK.insert(0, Px)
    txb_Py_FK.insert(0, Py)
    txb_Pz_FK.insert(0, Pz)
    txb_Theta_FK.insert(0, theta)


def IK():
    """Calculate and display inverse kinematic + Submit move to arm_worker (non-blocking on main thread)"""
    # Clear previous results
    txb_theta1_IK.delete(0, END)
    txb_theta2_IK.delete(0, END)
    txb_theta3_IK.delete(0, END)
    txb_theta4_IK.delete(0, END)

    try:
        # Get input values
        Px = float(txb_Px_IK.get())
        Py = float(txb_Py_IK.get())
        Pz = float(txb_Pz_IK.get())
        # Theta: optional, default = GRIPPER_DOWN_PHI (100°)
        theta_str = txb_Theta.get().strip()
        theta = float(theta_str) if theta_str else Kinematic_v2.GRIPPER_DOWN_PHI

        # SIMPLIFIED: No more theta_special parameter needed!
        print(
            f"IK Calculation - Input: Px={Px}, Py={Py}, Pz={Pz}, Theta={theta} (phi default={Kinematic_v2.GRIPPER_DOWN_PHI})"
        )

        # Calculate inverse kinematics (no theta_special parameter)
        result = Kinematic_v2.Inverse_Kinematic(Px, Py, Pz)
        theta1, theta2, theta3, theta4 = (
            result[0],
            result[1],
            result[2],
            result[3],
        )

        # Display results
        txb_theta1_IK.insert(0, theta1)
        txb_theta2_IK.insert(0, theta2)
        txb_theta3_IK.insert(0, theta3)
        txb_theta4_IK.insert(0, theta4)  # Display UI angle

        # Send to serial
        commandsend = f"{theta1}A{theta2}B{theta3}C{theta4}D"
        print(commandsend)
        print()

        # Submit to worker — UI stays responsive while arm moves
        btn_Solve.config(state="disabled")

        def _done(success):
            Config_UI.after(0, lambda: btn_Solve.config(state="normal"))

        arm_worker.submit_angles(theta1, theta2, theta3, theta4, on_done=_done)

    except ValueError:
        print("Error: Please enter valid numerical values")
    except Exception as e:
        print(f"Error in inverse kinematics calculation: {e}")


def Reset_Slider():
    """Reset all sliders to zero"""
    txb_slider_theta1.delete(0, END)
    txb_slider_theta2.delete(0, END)
    txb_slider_theta3.delete(0, END)
    txb_slider_theta4.delete(0, END)
    txb_slider_theta1.insert(0, 0)
    txb_slider_theta2.insert(0, 0)
    txb_slider_theta3.insert(0, 0)
    txb_slider_theta4.insert(0, 0)
    slider_theta1.set("0")
    slider_theta2.set("0")
    slider_theta3.set("0")
    slider_theta4.set("0")


def Reset_lable_Slider():
    """Reset sliders and update forward kinematics display"""

    Reset_Slider()

    # Calculate forward kinematics for zero position
    result = Kinematic_v2.Forward_Kinematic(0, 0, 0, 0)  # home = kinematic 0°
    Px, Py, Pz, theta = result[0], result[1], result[2], result[3]

    # Clear and update displays
    txb_Px_FK.delete(0, END)
    txb_Py_FK.delete(0, END)
    txb_Pz_FK.delete(0, END)
    txb_Theta_FK.delete(0, END)
    txb_Px_FK.insert(0, Px)
    txb_Py_FK.insert(0, Py)
    txb_Pz_FK.insert(0, Pz)
    txb_Theta_FK.insert(0, theta)


def ReSet_btn():
    """Reset sliders to zero and submit home move to arm_worker (non-blocking)."""
    Reset_lable_Slider()  # UI update — safe on main thread
    print("[RESET] Submitting home move (0, 0, 0, 0)")
    arm_worker.submit_angles(0, 0, 0, 0)


def theta_set_btn():
    """Set theta from text boxes and submit move to arm_worker (non-blocking)."""
    try:
        slider_theta1.set(float(txb_slider_theta1.get()))
        slider_theta2.set(float(txb_slider_theta2.get()))
        slider_theta3.set(float(txb_slider_theta3.get()))
        slider_theta4.set(float(txb_slider_theta4.get()))

        # Get current values
        value1 = slider_theta1_value(x)
        value2 = slider_theta2_value(x)
        value3 = slider_theta3_value(x)
        value4 = slider_theta4_value(x)

        # Update forward kinematics
        txb_Px_FK.delete(0, END)
        txb_Py_FK.delete(0, END)
        txb_Pz_FK.delete(0, END)
        txb_Theta_FK.delete(0, END)

        result = Kinematic_v2.Forward_Kinematic(value1, value2, value3, value4)
        Px, Py, Pz, theta = result[0], result[1], result[2], result[3]

        txb_Px_FK.insert(0, Px)
        txb_Py_FK.insert(0, Py)
        txb_Pz_FK.insert(0, Pz)
        txb_Theta_FK.insert(0, theta)

        commandsend = f"{value1}A{value2}B{value3}C{value4}D"
        print(commandsend, type(commandsend))
        print()

        btn_Set_Theta.config(state="disabled")

        def _done(_):
            Config_UI.after(0, lambda: btn_Set_Theta.config(state="normal"))

        arm_worker.submit_angles(value1, value2, value3, value4, on_done=_done)

    except ValueError:
        print("Error: Please enter valid numerical values")


# ─── CHESS BOARD COORDINATES (Kinematic convention) ──────────────────
FILES = "abcdefgh"

# Pre-compute IK cho 64 ô, lưu sẵn angles để không tính lại mỗi lần bấm
# CHESS_SQUARE_IK = {}  # sq → (t1, t2, t3, t4_kinematic)  hoặc None nếu unreachable
# CHESS_SQUARE_COORDS = {}  # sq → (Px, Py, Pz)

# TOOL_Y_OFFSET = 3.5

# for _rank in range(1, 9):
#     for _fidx, _f in enumerate(FILES):
#         _sq = f"{_f}{_rank}"
#         _Px = 12.5 + (_rank - 1) * 5.0
#         _Py_target = (-3.5 + _fidx) * 5.0
#         _Py_cmd = _Py_target - TOOL_Y_OFFSET  # ← bù offset
#         _Pz = 3.0
#         CHESS_SQUARE_COORDS[_sq] = (_Px, _Py_target, _Pz)
#         try:
#             _res = Kinematic_v2.Inverse_Kinematic(_Px, _Py_cmd, _Pz)
#             CHESS_SQUARE_IK[_sq] = _res  # (t1, t2, t3, t4_kinematic)
#         except Exception as _e:
#             CHESS_SQUARE_IK[_sq] = None
#             print(f"[CHESS INIT] ⚠️ {_sq} unreachable: {_e}")

# _ok = sum(1 for v in CHESS_SQUARE_IK.values() if v is not None)
# print(f"[CHESS INIT] {_ok}/64 squares reachable")

CHESS_SQUARE_ORDER = [f"{f}{r}" for r in range(1, 9) for f in FILES]

_test_all_running = False


def move_to_square(sq_name: str) -> bool:
    """
    Move arm to chess square.  Blocking wrapper around arm_worker —
    submits the move to the single worker queue and waits for ACK.
    Safe to call from any background thread (e.g. test_all loop).
    Pulse deltas are computed inside the worker AFTER OLD is updated.
    """
    angles = CHESS_SQUARE_THETA.get(sq_name)

    if angles is None:
        print(f"[CHESS] ❌ {sq_name} unreachable — skipping")
        return False

    t1, t2, t3, t4 = angles

    print(f"[CHESS] {sq_name} → θ1={t1}  θ2={t2}  θ3={t3}  θ4={t4}")

    done_evt = threading.Event()
    result = [False]

    def _cb(ok):
        result[0] = ok
        done_evt.set()

    arm_worker.submit_angles(t1, t2, t3, t4, on_done=_cb)
    done_evt.wait()  # block caller until worker ACKs
    return result[0]


def _ui_set_btn_bg(sq: str, color: str):
    """Schedule button background change on main Tkinter thread."""
    Config_UI.after(0, lambda: chess_buttons[sq].config(bg=color))


def _ui_set_all_chess_btns_state(state: str):
    """Schedule enable/disable of all chess square buttons on main thread."""

    def _apply():
        for btn in chess_buttons.values():
            btn.config(state=state)

    Config_UI.after(0, _apply)


def stop_test_all():
    """Signal the running TEST ALL loop to stop after current move."""
    global _test_all_running
    _test_all_running = False
    arm_worker.cancel_pending()  # drain any already-queued moves immediately
    time.sleep(0.1)  # cho worker settle

    # 🔥 reset UI immediately
    Config_UI.after(0, lambda: btn_test_all.config(state="normal", text="TEST ALL"))
    Config_UI.after(0, lambda: btn_stop_all.config(state="disabled"))
    _ui_set_all_chess_btns_state("normal")

    print("[TEST ALL] Stop requested — current move finishes, queue drained")


def test_all_squares():
    global _test_all_running

    if _test_all_running:
        print("[TEST ALL] Already running")
        return

    # 🔥 check worker
    if arm_worker.is_busy():
        print("[TEST ALL] Worker still busy → cannot start")
        return

    def _run():
        global _test_all_running
        _test_all_running = True

        # Disable all square buttons + switch TEST ALL button + enable STOP
        _ui_set_all_chess_btns_state("disabled")
        Config_UI.after(
            0, lambda: btn_test_all.config(state="disabled", text="RUNNING...")
        )
        Config_UI.after(0, lambda: btn_stop_all.config(state="normal"))

        try:
            for sq in CHESS_SQUARE_ORDER:
                if not _test_all_running:
                    print("[TEST ALL] Stopped by user")
                    break

                angles = CHESS_SQUARE_THETA.get(sq)
                if angles is None:
                    print(f"[TEST ALL] ⚠️ {sq} unreachable — skip")
                    _ui_set_btn_bg(sq, "#FF6B6B")
                    continue

                # Highlight ô đang chạy (thread-safe via after)
                _ui_set_btn_bg(sq, "#FFD700")

                # Block cho đến khi Arduino ACK (send_and_wait bên trong)
                success = move_to_square(sq)

                # Cập nhật màu kết quả
                _ui_set_btn_bg(sq, "#90EE90" if success else "#FF6B6B")

                if not success:
                    print(f"[TEST ALL] ❌ {sq} move failed (timeout or serial error)")

        finally:
            _test_all_running = False
            Config_UI.after(
                0, lambda: btn_test_all.config(state="normal", text="TEST ALL")
            )
            Config_UI.after(0, lambda: btn_stop_all.config(state="disabled"))
            _ui_set_all_chess_btns_state("normal")

    threading.Thread(target=_run, daemon=True).start()


def _square_color(sq: str) -> str:
    """Checkerboard color for a square name."""
    f_idx = FILES.index(sq[0])
    r_idx = int(sq[1]) - 1
    return "#F0D9B5" if (f_idx + r_idx) % 2 == 0 else "#B58863"


def Start_btn():
    """Start arm: send 'S', then submit home move to arm_worker (non-blocking)."""
    global Joint_1_Theta_OLD, Joint_2_Theta_OLD, Joint_3_Theta_OLD, Joint_4_Theta_OLD

    # Reset OLD angles on main thread (safe — just reading slider values)
    try:
        # Reset OLD to current slider values (safety)
        Joint_1_Theta_OLD = float(slider_theta1.get())
        Joint_2_Theta_OLD = float(slider_theta2.get())
        Joint_3_Theta_OLD = float(slider_theta3.get())
        Joint_4_Theta_OLD = float(slider_theta4.get())
        print(
            f"[START] Reset OLD: {Joint_1_Theta_OLD}, {Joint_2_Theta_OLD}, {Joint_3_Theta_OLD}, {Joint_4_Theta_OLD}"
        )
    except Exception as e:
        print(f"[START] Failed to read slider values: {e}")

    btn_Start.config(state="disabled")

    def _home_done(_):
        set_arm_calib_state("ready")
        Config_UI.after(0, Reset_lable_Slider)
        Config_UI.after(0, lambda: btn_Start.config(state="normal"))
        print("[START] Home position reached.")

    def _start_done(success):
        if success:
            print("[START] Moving to HOME (0, 0, 0, 0)")
            arm_worker.submit_angles(0, 0, 0, 0, on_done=_home_done)
        else:
            set_arm_calib_state("failed")
            print("[START] Start command failed — check serial/Arduino")
            Config_UI.after(0, lambda: btn_Start.config(state="normal"))

    # Route 'S' through worker so it queues behind any in-flight command
    arm_worker.submit_raw("S", on_done=_start_done, timeout=START_CALIB_TIMEOUT_SEC)


def Stop_btn():
    """Cancel pending moves, then send 'T' to disable motors (non-blocking)."""
    arm_worker.cancel_pending()  # drop any queued moves immediately
    time.sleep(0.1)  # cho worker settle

    set_arm_calib_state("failed")
    arm_worker.submit_raw("T", on_done=None)
    print("[STOP] Pending moves cancelled, stop command queued")


def Gripped_btn():
    """Queue gripper-close command through arm_worker."""
    print("[GRIPPER] Grip command queued")
    arm_worker.submit_raw("G")


def Released_btn():
    """Queue gripper-release command through arm_worker."""
    print("[GRIPPER] Release command queued")
    arm_worker.submit_raw("R")


# Create UI elements
lbl_title = Label(
    Config_UI,
    text="CONTROL INTERFACE",
    font=("Arial", 22, font.BOLD),
    bg=background_color,
)

lbl_FK = Label(
    Config_UI,
    text="FORWARD KINEMATIC",
    fg="blue",
    font=("Arial", 14, font.BOLD),
    bg=background_color,
)

lbl_IK = Label(
    Config_UI,
    text="INVERSE KINEMATIC",
    fg="blue",
    font=("Arial", 14, font.BOLD),
    bg=background_color,
)

# Theta labels for FK
lbl_theta1_FK = Label(
    Config_UI,
    text="Theta1",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)
lbl_theta2_FK = Label(
    Config_UI,
    text="Theta2",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)
lbl_theta3_FK = Label(
    Config_UI,
    text="Theta3",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)
lbl_theta4_FK = Label(
    Config_UI,
    text="Theta4",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)

# Theta labels for IK
lbl_theta1_IK = Label(
    Config_UI,
    text="Theta1",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)
lbl_theta2_IK = Label(
    Config_UI,
    text="Theta2",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)
lbl_theta3_IK = Label(
    Config_UI,
    text="Theta3",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)
lbl_theta4_IK = Label(
    Config_UI,
    text="Theta4",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)

# Position labels
lbl_Px_IK = Label(
    Config_UI, text="Px", fg="black", font=("Arial", 12, font.BOLD), bg=background_color
)
lbl_Py_IK = Label(
    Config_UI, text="Py", fg="black", font=("Arial", 12, font.BOLD), bg=background_color
)
lbl_Pz_IK = Label(
    Config_UI, text="Pz", fg="black", font=("Arial", 12, font.BOLD), bg=background_color
)
lbl_Px_FK = Label(
    Config_UI, text="Px", fg="black", font=("Arial", 12, font.BOLD), bg=background_color
)
lbl_Py_FK = Label(
    Config_UI, text="Py", fg="black", font=("Arial", 12, font.BOLD), bg=background_color
)
lbl_Pz_FK = Label(
    Config_UI, text="Pz", fg="black", font=("Arial", 12, font.BOLD), bg=background_color
)
lbl_Theta = Label(
    Config_UI,
    text="Theta",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)
lbl_PresentTheta = Label(
    Config_UI,
    text="Theta",
    fg="black",
    font=("Arial", 12, font.BOLD),
    bg=background_color,
)

# Text entry boxes
txb_slider_theta1 = Entry(Config_UI, width=6, font=("Arial", 12, font.BOLD))
txb_slider_theta1.insert(0, value1)

txb_slider_theta2 = Entry(Config_UI, width=6, font=("Arial", 12, font.BOLD))
txb_slider_theta2.insert(0, value2)

txb_slider_theta3 = Entry(Config_UI, width=6, font=("Arial", 12, font.BOLD))
txb_slider_theta3.insert(0, value3)

txb_slider_theta4 = Entry(Config_UI, width=6, font=("Arial", 12, font.BOLD))
txb_slider_theta4.insert(0, value4)

# IK input boxes
txb_Px_IK = Entry(Config_UI, width=10, font=("Arial", 12, font.BOLD))
txb_Py_IK = Entry(Config_UI, width=10, font=("Arial", 12, font.BOLD))
txb_Pz_IK = Entry(Config_UI, width=10, font=("Arial", 12, font.BOLD))
txb_Theta = Entry(Config_UI, width=9, font=("Arial", 12, font.BOLD))

# FK output boxes
txb_Px_FK = Entry(Config_UI, width=7, font=("Arial", 12, font.BOLD))
txb_Py_FK = Entry(Config_UI, width=7, font=("Arial", 12, font.BOLD))
txb_Pz_FK = Entry(Config_UI, width=7, font=("Arial", 12, font.BOLD))
txb_Theta_FK = Entry(Config_UI, width=9, font=("Arial", 12, font.BOLD))

# IK output boxes
txb_theta1_IK = Entry(Config_UI, width=9, font=("Arial", 12, font.BOLD))
txb_theta2_IK = Entry(Config_UI, width=9, font=("Arial", 12, font.BOLD))
txb_theta3_IK = Entry(Config_UI, width=9, font=("Arial", 12, font.BOLD))
txb_theta4_IK = Entry(Config_UI, width=9, font=("Arial", 12, font.BOLD))

# Sliders
slider_theta1 = Scale(
    Config_UI,
    from_=-120,
    to_=120,
    orient=HORIZONTAL,
    width=15,
    resolution=0.5,
    length=350,
    command=FK,
)
slider_theta1.set(value1)

slider_theta2 = Scale(
    Config_UI,
    from_=-110,
    to_=110,
    orient=HORIZONTAL,
    width=15,
    resolution=0.5,
    length=350,
    command=FK,
)
slider_theta2.set(value2)

slider_theta3 = Scale(
    Config_UI,
    from_=-155,
    to_=155,
    orient=HORIZONTAL,
    width=15,
    resolution=0.5,
    length=350,
    command=FK,
)
slider_theta3.set(value3)

slider_theta4 = Scale(
    Config_UI,
    from_=-100,
    to_=100,
    orient=HORIZONTAL,
    width=15,
    resolution=0.5,
    length=350,
    command=FK,
)
slider_theta4.set(value4)

# Buttons
btn_Start = Button(
    Config_UI,
    text="Start",
    font=("Arial", 12, font.BOLD),
    width=10,
    height=2,
    bg="#FF1493",
    command=Start_btn,
)
btn_Stop = Button(
    Config_UI,
    text="Stop",
    font=("Arial", 12, font.BOLD),
    width=10,
    height=2,
    bg="#FF0000",
    command=Stop_btn,
)
btn_Solve = Button(
    Config_UI,
    text="Solve",
    font=("Arial", 12, font.BOLD),
    width=10,
    height=2,
    bg="#98FB98",
    command=IK,
)
btn_ReSet = Button(
    Config_UI,
    text="Reset",
    font=("Arial", 12, font.BOLD),
    width=10,
    height=2,
    bg="#98FB98",
    command=ReSet_btn,
)
btn_Set_Theta = Button(
    Config_UI,
    text="Set Theta",
    font=("Arial", 10, font.BOLD),
    width=15,
    height=5,
    bg="#98FB98",
    command=theta_set_btn,
)
btn_Gripped = Button(
    Config_UI,
    text="Gripped",
    font=("Arial", 10, font.BOLD),
    width=8,
    height=2,
    bg="#98FB98",
    command=Gripped_btn,
)
btn_Released = Button(
    Config_UI,
    text="Released",
    font=("Arial", 10, font.BOLD),
    width=8,
    height=2,
    bg="#98FB98",
    command=Released_btn,
)

# NEW: Home button
btn_Home = Button(
    Config_UI,
    text="Home",
    font=("Arial", 12, font.BOLD),
    width=10,
    height=2,
    bg="#FFD700",
    command=Home_Action,
)

# Position all elements
lbl_title.place(relx=0.5, y=20, anchor="n")
lbl_FK.place(x=x_axis, y=y_axis + 10)
lbl_IK.place(x=x_axis, y=y_axis + y_lable_IK)

# FK labels
lbl_theta1_FK.place(x=x_axis, y=y_axis + 60)
lbl_theta2_FK.place(x=15, y=y_axis + 105)
lbl_theta3_FK.place(x=15, y=y_axis + 150)
lbl_theta4_FK.place(x=15, y=y_axis + 195)

# IK labels
lbl_theta1_IK.place(x=200, y=y_axis + y_lable_IK + 50)
lbl_theta2_IK.place(x=200, y=y_axis + y_lable_IK + 100)
lbl_theta3_IK.place(x=200, y=y_axis + y_lable_IK + 150)
lbl_theta4_IK.place(x=200, y=y_axis + y_lable_IK + 200)

# FK position labels
lbl_Px_FK.place(x=x_axis + 40, y=y_axis + 250)
lbl_Py_FK.place(x=x_axis + 140, y=y_axis + 250)
lbl_Pz_FK.place(x=x_axis + 240, y=y_axis + 250)
lbl_PresentTheta.place(x=x_axis + 335, y=y_axis + 250)

# IK position labels
lbl_Px_IK.place(x=x_axis + 20, y=y_axis + y_lable_IK + 50)
lbl_Py_IK.place(x=x_axis + 20, y=y_axis + y_lable_IK + 100)
lbl_Pz_IK.place(x=x_axis + 20, y=y_axis + y_lable_IK + 150)
lbl_Theta.place(x=x_axis, y=y_axis + y_lable_IK + 200)

# Sliders
slider_theta1.place(x=x_axis + 60, y=y_axis + 50)
slider_theta2.place(x=x_axis + 60, y=y_axis + 95)
slider_theta3.place(x=x_axis + 60, y=y_axis + 140)
slider_theta4.place(x=x_axis + 60, y=y_axis + 185)

# FK text boxes
txb_slider_theta1.place(x=x_axis + 420, y=y_axis + 60)
txb_slider_theta2.place(x=x_axis + 420, y=y_axis + 105)
txb_slider_theta3.place(x=x_axis + 420, y=y_axis + 150)
txb_slider_theta4.place(x=x_axis + 420, y=y_axis + 195)

txb_Px_FK.place(x=x_axis + 20, y=y_axis + 280)
txb_Py_FK.place(x=x_axis + 120, y=y_axis + 280)
txb_Pz_FK.place(x=x_axis + 220, y=y_axis + 280)
txb_Theta_FK.place(x=x_axis + 320, y=y_axis + 280)

# IK text boxes
txb_Px_IK.place(x=x_axis + 50, y=y_axis + y_lable_IK + 50)
txb_Py_IK.place(x=x_axis + 50, y=y_axis + y_lable_IK + 100)
txb_Pz_IK.place(x=x_axis + 50, y=y_axis + y_lable_IK + 150)
txb_Theta.place(x=x_axis + 58, y=y_axis + y_lable_IK + 200)

txb_theta1_IK.place(x=270, y=y_axis + y_lable_IK + 50)
txb_theta2_IK.place(x=270, y=y_axis + y_lable_IK + 100)
txb_theta3_IK.place(x=270, y=y_axis + y_lable_IK + 150)
txb_theta4_IK.place(x=270, y=y_axis + y_lable_IK + 200)

# Buttons
btn_Start.place(x=x_axis + 50, y=y_axis + y_lable_IK + 260)
btn_Stop.place(x=x_axis + 450, y=y_axis + y_lable_IK + 260)
btn_Solve.place(x=x_axis + 450, y=y_axis + y_lable_IK + 70)
btn_ReSet.place(x=x_axis + 450, y=y_axis + 265)
btn_Set_Theta.place(x=x_axis + 515, y=y_axis + 95)
btn_Gripped.place(x=x_axis + 420, y=y_axis + y_lable_IK + 150)
btn_Released.place(x=x_axis + 520, y=y_axis + y_lable_IK + 150)

# Home button placement
btn_Home.place(x=x_axis + 200, y=y_axis + y_lable_IK + 260)

# ─── CHESS BOARD PANEL ───────────────────────────────────────────────
chess_panel = Frame(Config_UI, bg="#2C2C2C", padx=8, pady=8)
chess_panel.place(x=710, y=80)

Label(
    chess_panel,
    text="CHESS BOARD COORDINATE",
    font=("Arial", 14, "bold"),
    bg="#2C2C2C",
    fg="white",
).grid(row=0, column=0, columnspan=8, pady=(0, 8))

SQUARE_BTN_SIZE = 42
chess_buttons = {}

for r_idx in range(8):  # row 0 = rank 8 (far), row 7 = rank 1 (near)
    rank = 8 - r_idx
    for f_idx, f in enumerate(FILES):
        sq = f"{f}{rank}"
        bg = _square_color(sq)

        # Button click handler — submit to arm_worker queue (no extra thread needed)
        def _on_square_click(s=sq):
            angles = CHESS_SQUARE_THETA.get(s)
            if angles is None:
                return
            t1, t2, t3, t4 = angles

            btn = chess_buttons[s]
            orig_bg = _square_color(s)
            btn.config(state="disabled", bg="#FFD700")  # highlight immediately

            def _done(success):
                result_bg = "#90EE90" if success else "#FF6B6B"
                Config_UI.after(
                    0, lambda b=btn, c=result_bg: b.config(state="normal", bg=c)
                )
                if success:
                    Config_UI.after(2000, lambda b=btn, c=orig_bg: b.config(bg=c))

            arm_worker.submit_angles(t1, t2, t3, t4, on_done=_done)

        btn = Button(
            chess_panel,
            text=sq,
            font=("Arial", 9, "bold"),
            bg=bg,
            fg="black",
            width=7,
            height=3,
            relief="raised",
            command=_on_square_click,
        )
        btn.grid(row=r_idx + 1, column=f_idx, padx=1, pady=1)
        chess_buttons[sq] = btn

# TEST ALL button (left half) + STOP button (right half)
btn_test_all = Button(
    chess_panel,
    text="TEST ALL",
    font=("Arial", 10, "bold"),
    bg="#FF6B35",
    fg="black",
    disabledforeground="#FFFFFF",
    width=13,
    height=2,
    command=test_all_squares,
)
btn_test_all.grid(row=9, column=0, columnspan=4, pady=(10, 0))

btn_stop_all = Button(
    chess_panel,
    text="STOP",
    font=("Arial", 10, "bold"),
    bg="#CC0000",
    fg="black",
    disabledforeground="#FFFFFF",
    width=13,
    height=2,
    state="disabled",  # chỉ active khi TEST ALL đang chạy
    command=stop_test_all,
)
btn_stop_all.grid(row=9, column=4, columnspan=4, pady=(10, 0))


def _cancel_all_pending():
    """Drain arm_worker queue and restore all chess buttons to normal state."""
    arm_worker.cancel_pending()
    time.sleep(0.1)  # cho worker settle

    # Re-enable any chess buttons that were waiting for their on_done callback
    def _restore():
        for sq, btn in chess_buttons.items():
            btn.config(state="normal", bg=_square_color(sq))

    Config_UI.after(0, _restore)
    print("[CANCEL] All pending moves cancelled, buttons restored")


btn_cancel_moves = Button(
    chess_panel,
    text="CANCEL",
    font=("Arial", 10, "bold"),
    bg="#FF8C00",
    fg="black",
    disabledforeground="#FFFFFF",
    width=13,
    height=2,
    command=_cancel_all_pending,
)
btn_cancel_moves.grid(row=10, column=0, columnspan=4, pady=(4, 0))

lbl_arm_status = Label(
    chess_panel,
    text="ARM: IDLE",
    font=("Arial", 11, "bold"),
    bg="#2C2C2C",
    fg="#90EE90",
    width=14,
    anchor="center",
)
lbl_arm_status.grid(row=10, column=4, columnspan=4, pady=(4, 0))


def _poll_arm_status():
    """Update ARM BUSY/IDLE label every 300 ms — runs on main Tkinter thread."""
    if arm_worker.is_busy():
        lbl_arm_status.config(text="ARM: BUSY", fg="#FF6B35")
    else:
        lbl_arm_status.config(text="ARM: IDLE", fg="#90EE90")
    Config_UI.after(300, _poll_arm_status)


Config_UI.after(300, _poll_arm_status)


# Initialize default state
try:
    # Calculate and display forward kinematics for zero position
    result = Kinematic_v2.Forward_Kinematic(0, 0, 0, 0)
    Px, Py, Pz, theta = result[0], result[1], result[2], result[3]
    txb_Px_FK.insert(0, Px)
    txb_Py_FK.insert(0, Py)
    txb_Pz_FK.insert(0, Pz)
    txb_Theta_FK.insert(0, theta)
except:
    print("Error initializing forward kinematics")

# Initialize OLD angles to match slider defaults
try:
    Joint_1_Theta_OLD = float(slider_theta1.get())
    Joint_2_Theta_OLD = float(slider_theta2.get())
    Joint_3_Theta_OLD = float(slider_theta3.get())
    Joint_4_Theta_OLD = float(slider_theta4.get())
    print(
        f"[INIT] OLD angles: {Joint_1_Theta_OLD}, {Joint_2_Theta_OLD}, {Joint_3_Theta_OLD}, {Joint_4_Theta_OLD}"
    )
except Exception as e:
    print(f"[INIT] Failed to initialize OLD angles: {e}")
    Joint_1_Theta_OLD = 0.0
    Joint_2_Theta_OLD = 0.0
    Joint_3_Theta_OLD = 0.0
    Joint_4_Theta_OLD = 0.0


# ---------------------------------------- End Tkinter -------------------------------------------- #

# ---------------------------------------- Pygame -------------------------------------------- #

# --- Constants ---
SCREEN_WIDTH = SCREEN_HEIGHT = 512
LEFT_BORDER = 120
RIGHT_BORDER = 230
BOARD_SIZE = 8
SQUARE_SIZE = SCREEN_WIDTH // BOARD_SIZE
BOARD_Y_OFFSET = 16  # Board starts at y=16
LABEL_SPACING_EDGE = 25  # Equal spacing from board edges

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
LIGHT_SQUARE = (238, 238, 210)
DARK_SQUARE = (118, 150, 86)
SELECTED_SQUARE_COLOR = (255, 255, 0)
GREEN = (0, 255, 0)
GREEN_120_50 = (0, 120, 50)
GRAY = (200, 200, 200)
WHITE = (255, 255, 255)
LIGHT_BLUE = (8, 247, 247)
LIGHT_GREEN = (180, 238, 180)
ORANGE = (255, 100, 0)
RED = (255, 30, 30)
PURPLE = (150, 100, 220)
YELLOW = (230, 190, 0)
DARK_BORDER = (30, 30, 30)
BLUE_ARDUINO = (0, 120, 255)
GREEN_ARDUINO = (0, 170, 40)
RED_ARDUINO = (200, 30, 30)
BROWN = (160, 100, 50)
PINK = (255, 130, 170)

# Global flags for UI state
CLICK_COLOR = None  # global for color selection
CLICK_LEVEL = 0  # global for difficulty selection
CLICK_CLOCK = 0  # global for clock time selection
CLICK_INCREMENT = 0  # global for increment time selection
CLICK_PLAY_MODE = 0  # 0 = App Mode, 1 = Camera Mode
Tkinter_HOME_REQUESTED = False  # Flag to track home button press

# ARDUINO INTEGRATION UI state
ARDUINO_ENABLED = False  # Toggle: user wants Arduino arm
ARDUINO_PORT_NUMBER = ""  # ARDUINO port number string (e.g. "5")
ARDUINO_INPUT_ACTIVE = False  # ARDUINO PORT input box focused
ARDUINO_CONNECT_STATUS = None  # None / "connecting" / True / False
ARDUINO_CONNECT_BUTTON_PRESS = False
ARDUINO_ARM_ENABLED = False  # Final flag: Arduino connected & ready for game
ARDUINO_CONNECT_ID = 0  # Incremented each new attempt; stale threads ignored
ARDUINO_CONNECT_START_TIME = 0  # Set in MAIN thread before spawn
ARM_CALIB_STATE = "idle"  # idle | starting | homing | ready | failed
ARM_CALIB_LOCK = threading.Lock()
STATUS_MSG = ""


def set_arm_calib_state(state):
    global ARM_CALIB_STATE
    with ARM_CALIB_LOCK:
        ARM_CALIB_STATE = state


if platform.system() == "Windows":
    SERIAL_PORT_TEXT_PREFIX = "COM"
    SERIAL_PORT_CONNECTED_PREFIX = "COM"
    SERIAL_PORT_LABEL = "COM PORT"
else:
    SERIAL_PORT_TEXT_PREFIX = "ACM"
    SERIAL_PORT_CONNECTED_PREFIX = "/dev/ttyACM"
    SERIAL_PORT_LABEL = "ACM PORT"

# --- Image Loading ---
piece_images = {}
pieces = ["r", "n", "b", "q", "k", "p", "R", "N", "B", "Q", "K", "P"]
imgs = {
    "r": "b_rook",
    "n": "b_knight",
    "b": "b_bishop",
    "q": "b_queen",
    "k": "b_king",
    "p": "b_pawn",
    "R": "w_rook",
    "N": "w_knight",
    "B": "w_bishop",
    "Q": "w_queen",
    "K": "w_king",
    "P": "w_pawn",
}
for piece in pieces:
    img_path = f"{PROJECT_PATH}/assets/imgs/{imgs[piece]}.png"
    try:
        piece_images[piece] = pygame.image.load(img_path)
        piece_images[piece] = pygame.transform.smoothscale(
            piece_images[piece], (SQUARE_SIZE - 12, SQUARE_SIZE - 12)
        )
    except:
        print(f"Could not load image for piece {piece}")

PIECE_IMAGES = piece_images

# --- Sound Classes ---

# --- Coordinate ---

theta_coordinates_0 = [70.38, -73.032, 143.8, 29.2]  # a1
theta_coordinates_1 = [60.593, -90.628, 145.266, 45.362]  # b1
theta_coordinates_2 = [45.778, -102.808, 143.967, 58.842]  # c1
theta_coordinates_3 = [25.481, -107.128, 142.731, 64.397]  # d1
theta_coordinates_4 = [1.591, -106.497, 142.949, 63.548]  # e1
theta_coordinates_5 = [-18.546, -100.42, 144.436, 55.985]  # f1
theta_coordinates_6 = [-32.805, -87.243, 145.243, 42.0]  # g1
theta_coordinates_7 = [-42.129, -68.12, 142.95, 25.171]  # h1

theta_coordinates_8 = [58.888, -56.798, 140.311, 16.488]  # a2
theta_coordinates_9 = [49.72, -71.945, 143.922, 28.023]  # b2
theta_coordinates_10 = [36.703, -83.886, 145.362, 38.524]  # c2
theta_coordinates_11 = [20.908, -90.447, 145.558, 44.889]  # d2
theta_coordinates_12 = [4.562, -91.253, 145.548, 45.705]  # e2
theta_coordinates_13 = [-10.928, -83.917, 145.364, 38.553]  # f2
theta_coordinates_14 = [-23.263, -71.516, 143.846, 27.67]  # g2
theta_coordinates_15 = [-32.926, -54.33, 138.82, 15.511]  # h2

theta_coordinates_16 = [50.842, -39.716, 133.74, 5.976]  # a3
theta_coordinates_17 = [42.614, -53.868, 139.381, 14.487]  # b3
theta_coordinates_18 = [32.125, -61.878, 141.741, 20.137]  # c3
theta_coordinates_19 = [19.414, -67.933, 143.156, 24.777]  # d3
theta_coordinates_20 = [6.419, -67.55, 143.076, 24.474]  # e3
theta_coordinates_21 = [-6.077, -56.812, 139.122, 17.69]  # f3
theta_coordinates_22 = [-17.028, -48.766, 136.389, 12.376]  # g3
theta_coordinates_23 = [-25.253, -44.482, 139.421, 5.062]  # h3

theta_coordinates_24 = [45.242, -27.521, 130.781, -3.26]  # a4
theta_coordinates_25 = [37.728, -38.419, 136.696, 1.724]  # b4
theta_coordinates_26 = [28.626, -47.619, 140.687, 6.933]  # c4
theta_coordinates_27 = [18.304, -51.727, 142.205, 9.521]  # d4
theta_coordinates_28 = [6.684, -59.114, 137.868, 21.246]  # e4t
theta_coordinates_29 = [-5.492, -58.373, 140.061, 18.312]  # f4
theta_coordinates_30 = [-16.195, -48.888, 137.146, 11.742]  # g4
theta_coordinates_31 = [-21.529, -23.034, 123.797, -0.763]  # h4

theta_coordinates_32 = [38.437, -7.235, 110.748, -3.513]  # a5
theta_coordinates_33 = [32.005, -14.814, 117.099, -2.285]  # b5
theta_coordinates_34 = [23.523, -17.846, 115.09, 2.756]  # c5
theta_coordinates_35 = [15.945, -19.653, 118.325, 1.328]  # d5
theta_coordinates_36 = [6.203, -18.125, 114.821, 3.305]  # e5
theta_coordinates_37 = [-1.878, -18.374, 119.801, -1.426]  # f5
theta_coordinates_38 = [-10.784, -12.828, 114.303, -1.476]  # g5
theta_coordinates_39 = [-17.663, -7.862, 112.525, -4.663]  # h5

theta_coordinates_40 = [34.207, 0.155, 102.983, -8.138]  # a6
theta_coordinates_41 = [28.056, -5.058, 108.007, -7.948]  # b6
theta_coordinates_42 = [21.801, -13.275, 118.036, -9.762]  # c6
theta_coordinates_43 = [14.335, -17.559, 118.441, -5.882]  # d6
theta_coordinates_44 = [6.137, -15.627, 120.621, -9.995]  # e6
theta_coordinates_45 = [-2.072, -12.362, 115.345, -7.983]  # f6
theta_coordinates_46 = [-9.321, -8.017, 111.896, -8.879]  # g6
theta_coordinates_47 = [-16.04, -3.224, 108.728, -10.504]  # h6

theta_coordinates_48 = [31.47, 10.424, 93.37, -8.795]  # a7
theta_coordinates_49 = [25.48, 6.018, 99.293, -10.311]  # b7
theta_coordinates_50 = [19.131, 3.904, 100.339, -9.243]  # c7
theta_coordinates_51 = [11.942, 3.587, 97.036, -5.623]  # d7
theta_coordinates_52 = [5.49, 1.993, 98.696, -5.689]  # e7
theta_coordinates_53 = [-1.042, 2.892, 100.184, -8.076]  # f7
theta_coordinates_54 = [-7.409, 6.107, 98.461, -9.568]  # g7
theta_coordinates_55 = [-13.34, 9.823, 97.504, -12.327]  # h7

theta_coordinates_56 = [27.723, 28.548, 66.356, 0.096]  # a8
theta_coordinates_57 = [22.628, 23.584, 73.132, -1.716]  # b8
theta_coordinates_58 = [17.036, 20.622, 75.829, -1.451]  # c8
theta_coordinates_59 = [11.085, 18.913, 78.019, -1.932]  # d8
theta_coordinates_60 = [5.237, 14.974, 87.728, -7.702]  # e8
theta_coordinates_61 = [-0.822, 16.666, 85.646, -7.312]  # f8
theta_coordinates_62 = [-6.797, 19.614, 81.923, -6.537]  # g8
theta_coordinates_63 = [-12.686, 24.069, 75.353, -4.422]  # h8

# Sub-theta coordinates
sub_theta_coordinates_0 = [70.38, -54.566, 110.399, 44.167]  # a1
sub_theta_coordinates_1 = [60.593, -64.148, 111.275, 52.873]  # b1
sub_theta_coordinates_2 = [45.778, -71.109, 110.469, 60.64]  # c1
sub_theta_coordinates_3 = [25.481, -73.808, 109.684, 64.124]  # d1
sub_theta_coordinates_4 = [1.591, -73.401, 109.824, 63.578]  # e1
sub_theta_coordinates_5 = [-18.546, -69.685, 110.762, 58.923]  # f1
sub_theta_coordinates_6 = [-32.805, -62.298, 111.26, 51.038]  # g1
sub_theta_coordinates_7 = [-42.129, -51.831, 109.824, 42.007]  # h1

sub_theta_coordinates_8 = [58.888, -45.216, 107.921, 37.295]  # a2
sub_theta_coordinates_9 = [49.72, -53.882, 110.268, 43.614]  # b2
sub_theta_coordinates_10 = [36.703, -60.346, 111.159, 49.188]  # c2
sub_theta_coordinates_11 = [20.908, -63.89, 111.278, 52.613]  # d2
sub_theta_coordinates_12 = [4.562, -63.88, 111.278, 52.602]  # e2
sub_theta_coordinates_13 = [-10.928, -60.363, 111.16, 49.203]  # f2
sub_theta_coordinates_14 = [-23.263, -53.646, 110.22, 43.426]  # g2
sub_theta_coordinates_15 = [-32.926, -43.794, 107.422, 36.372]  # h2

sub_theta_coordinates_16 = [50.842, -34.203, 103.272, 30.931]  # a3
sub_theta_coordinates_17 = [42.614, -43.437, 107.292, 36.145]  # b3
sub_theta_coordinates_18 = [32.125, -48.211, 108.87, 39.342]  # c3
sub_theta_coordinates_19 = [19.414, -51.657, 109.783, 41.874]  # d3
sub_theta_coordinates_20 = [6.419, -51.443, 109.732, 41.71]  # e3
sub_theta_coordinates_21 = [-6.077, -43.975, 104.81, 39.165]  # f3
sub_theta_coordinates_22 = [-17.028, -40.281, 106.059, 34.222]  # g3
sub_theta_coordinates_23 = [-25.253, -37.67, 104.928, 32.742]  # h3

sub_theta_coordinates_24 = [45.242, -26.056, 98.7, 27.355]  # a4
sub_theta_coordinates_25 = [37.728, -33.766, 103.051, 30.714]  # b4
sub_theta_coordinates_26 = [28.626, -39.593, 105.771, 33.822]  # c4
sub_theta_coordinates_27 = [18.304, -42.019, 106.757, 35.263]  # d4
sub_theta_coordinates_28 = [6.684, -47.184, 108.56, 38.624]  # e4
sub_theta_coordinates_29 = [-5.492, -46.268, 108.27, 37.998]  # f4
sub_theta_coordinates_30 = [-16.195, -40.331, 106.08, 34.251]  # g4
sub_theta_coordinates_31 = [-21.529, -21.528, 95.747, 25.781]  # h4

sub_theta_coordinates_32 = [38.173, -6.777, 84.063, 22.714]  # a5
sub_theta_coordinates_33 = [32.005, -14.359, -14.359, 23.894]  # b5
sub_theta_coordinates_34 = [23.523, -14.541, 85.671, 28.87]  # c5
sub_theta_coordinates_35 = [15.945, -16.389, 87.088, 29.301]  # d5
sub_theta_coordinates_36 = [6.203, -14.717, 85.809, 28.909]  # e5
sub_theta_coordinates_37 = [-1.878, -15.795, 86.638, 29.157]  # f5
sub_theta_coordinates_38 = [-10.784, -10.723, 82.58, 28.142]  # g5
sub_theta_coordinates_39 = [-17.663, -6.855, 79.226, 27.629]  # h5

sub_theta_coordinates_40 = [34.207, 1.763, 70.161, 23.077]  # a6
sub_theta_coordinates_41 = [28.056, -3.371, 75.232, 23.139]  # b6
sub_theta_coordinates_42 = [21.801, -12.598, 85.832, 21.767]  # c6
sub_theta_coordinates_43 = [14.335, -14.642, 84.964, 24.678]  # d6
sub_theta_coordinates_44 = [6.137, -15.643, 90.7, 19.943]  # e6
sub_theta_coordinates_45 = [-2.072, -11.247, 84.721, 21.526]  # f6
sub_theta_coordinates_46 = [-9.321, -7.355, 81.37, 20.984]  # g6
sub_theta_coordinates_47 = [-16.04, -3.175, 77.52, 20.655]  # h6

sub_theta_coordinates_48 = [31.47, 10.469, 65.585, 18.946]  # a7
sub_theta_coordinates_49 = [25.48, 5.428, 71.218, 18.354]  # b7
sub_theta_coordinates_50 = [19.131, 3.613, 73.155, 18.232]  # c7
sub_theta_coordinates_51 = [11.942, 5.92, 65.761, 23.319]  # d7
sub_theta_coordinates_52 = [5.49, 4.258, 67.551, 23.191]  # e7
sub_theta_coordinates_53 = [-1.042, 2.926, 73.876, 18.199]  # f7
sub_theta_coordinates_54 = [-7.409, 4.628, 76.901, 13.471]  # g7
sub_theta_coordinates_55 = [-13.34, 7.451, 73.83, 13.719]  # h7

sub_theta_coordinates_56 = [26.811, 33.453, 30.008, 31.539]  # a8
sub_theta_coordinates_57 = [22.628, 30.366, 34.592, 30.042]  # b8
sub_theta_coordinates_58 = [17.036, 26.308, 40.395, 28.297]  # c8
sub_theta_coordinates_59 = [11.085, 23.999, 43.584, 27.417]  # d8
sub_theta_coordinates_60 = [5.237, 16.598, 55.763, 22.639]  # e8
sub_theta_coordinates_61 = [-0.822, 19.855, 49.105, 26.04]  # f8
sub_theta_coordinates_62 = [-6.797, 23.688, 44.007, 27.305]  # g8
sub_theta_coordinates_63 = [-12.686, 30.341, 34.628, 30.03]  # h8

WAIT_POSITION = [0, 0, 0, 0]  # raw angles — pulse computed at call time

# --- Off‐board “holding” position for captured pieces ---
OFFBOARD_POSITION = [
    56.976,
    11.846,
    80.699,
    2.455,
]  # raw angles — pulse computed at call time
SUB_OFFBOARD_POSITION = [
    56.976,
    16.091,
    53.893,
    25.016,
]  # slightly more open for captured pieces

# --- Promotion positions (raw angles — pulse computed at call time) ---
QUEEN_PROMOTION_POS = [-45.0, -22.838, 124.599, -6.761]
SUB_QUEEN_PROMOTION_POS = [-45.0, -19.492, 88.559, 25.932]

ROOK_PROMOTION_POS = [60, 120, 180, 240]
SUB_ROOK_PROMOTION_POS = [60, 120, 180, 240]

BISHOP_PROMOTION_POS = [70, 140, 210, 280]
SUB_BISHOP_PROMOTION_POS = [60, 120, 180, 240]

KNIGHT_PROMOTION_POS = [80, 160, 240, 320]
SUB_KNIGHT_PROMOTION_POS = [60, 120, 180, 240]

# Create a list to store values
white_coordinates = [None] * 64
black_coordinates = [None] * 64

sub_white_coordinates = [None] * 64
sub_black_coordinates = [None] * 64

arm_theta_coordinates = [
    theta_coordinates_0,  # "........." put theta_coordinates in ".." if want to check or debug
    theta_coordinates_1,  # "........."
    theta_coordinates_2,  # "........."
    theta_coordinates_3,  # "........."
    theta_coordinates_4,  # "........."
    theta_coordinates_5,  # "........."
    theta_coordinates_6,  # "........."
    theta_coordinates_7,  # "........."
    theta_coordinates_8,  # "........."
    theta_coordinates_9,  # "........."
    theta_coordinates_10,  # "........."
    theta_coordinates_11,  # "........."
    theta_coordinates_12,  # "........."
    theta_coordinates_13,  # "........."
    theta_coordinates_14,  # "........."
    theta_coordinates_15,  # "........."
    theta_coordinates_16,  # "........."
    theta_coordinates_17,  # "........."
    theta_coordinates_18,  # "........."
    theta_coordinates_19,  # "........."
    theta_coordinates_20,  # "........."
    theta_coordinates_21,  # "........."
    theta_coordinates_22,  # "........."
    theta_coordinates_23,  # "........."
    theta_coordinates_24,  # "........."
    theta_coordinates_25,  # "........."
    theta_coordinates_26,  # "........."
    theta_coordinates_27,  # "........."
    theta_coordinates_28,  # "........."
    theta_coordinates_29,  # "........."
    theta_coordinates_30,  # "........."
    theta_coordinates_31,  # "........."
    theta_coordinates_32,  # "........."
    theta_coordinates_33,  # "........."
    theta_coordinates_34,  # "........."
    theta_coordinates_35,  # "........."
    theta_coordinates_36,  # "........."
    theta_coordinates_37,  # "........."
    theta_coordinates_38,  # "........."
    theta_coordinates_39,  # "........."
    theta_coordinates_40,  # "........."
    theta_coordinates_41,  # "........."
    theta_coordinates_42,  # "........."
    theta_coordinates_43,  # "........."
    theta_coordinates_44,  # "........."
    theta_coordinates_45,  # "........."
    theta_coordinates_46,  # "........."
    theta_coordinates_47,  # "........."
    theta_coordinates_48,  # "........."
    theta_coordinates_49,  # "........."
    theta_coordinates_50,  # "........."
    theta_coordinates_51,  # "........."
    theta_coordinates_52,  # "........."
    theta_coordinates_53,  # "........."
    theta_coordinates_54,  # "........."
    theta_coordinates_55,  # "........."
    theta_coordinates_56,  # "........."
    theta_coordinates_57,  # "........."
    theta_coordinates_58,  # "........."
    theta_coordinates_59,  # "........."
    theta_coordinates_60,  # "........."
    theta_coordinates_61,  # "........."
    theta_coordinates_62,  # "........."
    theta_coordinates_63,  # "........."
]

sub_arm_theta_coordinates = [
    sub_theta_coordinates_0,  # "........." put theta_coordinates in ".." if want to check or debug
    sub_theta_coordinates_1,  # "........."
    sub_theta_coordinates_2,  # "........."
    sub_theta_coordinates_3,  # "........."
    sub_theta_coordinates_4,  # "........."
    sub_theta_coordinates_5,  # "........."
    sub_theta_coordinates_6,  # "........."
    sub_theta_coordinates_7,  # "........."
    sub_theta_coordinates_8,  # "........."
    sub_theta_coordinates_9,  # "........."
    sub_theta_coordinates_10,  # "........."
    sub_theta_coordinates_11,  # "........."
    sub_theta_coordinates_12,  # "........."
    sub_theta_coordinates_13,  # "........."
    sub_theta_coordinates_14,  # "........."
    sub_theta_coordinates_15,  # "........."
    sub_theta_coordinates_16,  # "........."
    sub_theta_coordinates_17,  # "........."
    sub_theta_coordinates_18,  # "........."
    sub_theta_coordinates_19,  # "........."
    sub_theta_coordinates_20,  # "........."
    sub_theta_coordinates_21,  # "........."
    sub_theta_coordinates_22,  # "........."
    sub_theta_coordinates_23,  # "........."
    sub_theta_coordinates_24,  # "........."
    sub_theta_coordinates_25,  # "........."
    sub_theta_coordinates_26,  # "........."
    sub_theta_coordinates_27,  # "........."
    sub_theta_coordinates_28,  # "........."
    sub_theta_coordinates_29,  # "........."
    sub_theta_coordinates_30,  # "........."
    sub_theta_coordinates_31,  # "........."
    sub_theta_coordinates_32,  # "........."
    sub_theta_coordinates_33,  # "........."
    sub_theta_coordinates_34,  # "........."
    sub_theta_coordinates_35,  # "........."
    sub_theta_coordinates_36,  # "........."
    sub_theta_coordinates_37,  # "........."
    sub_theta_coordinates_38,  # "........."
    sub_theta_coordinates_39,  # "........."
    sub_theta_coordinates_40,  # "........."
    sub_theta_coordinates_41,  # "........."
    sub_theta_coordinates_42,  # "........."
    sub_theta_coordinates_43,  # "........."
    sub_theta_coordinates_44,  # "........."
    sub_theta_coordinates_45,  # "........."
    sub_theta_coordinates_46,  # "........."
    sub_theta_coordinates_47,  # "........."
    sub_theta_coordinates_48,  # "........."
    sub_theta_coordinates_49,  # "........."
    sub_theta_coordinates_50,  # "........."
    sub_theta_coordinates_51,  # "........."
    sub_theta_coordinates_52,  # "........."
    sub_theta_coordinates_53,  # "........."
    sub_theta_coordinates_54,  # "........."
    sub_theta_coordinates_55,  # "........."
    sub_theta_coordinates_56,  # "........."
    sub_theta_coordinates_57,  # "........."
    sub_theta_coordinates_58,  # "........."
    sub_theta_coordinates_59,  # "........."
    sub_theta_coordinates_60,  # "........."
    sub_theta_coordinates_61,  # "........."
    sub_theta_coordinates_62,  # "........."
    sub_theta_coordinates_63,  # "........."
]

# Store raw angles directly — pulse computed at call time in move_arm
# so delta is always relative to the arm's CURRENT position (correct)
for i in range(64):
    white_coordinates[i] = arm_theta_coordinates[i]
    black_coordinates[63 - i] = arm_theta_coordinates[i]
    sub_white_coordinates[i] = sub_arm_theta_coordinates[i]
    sub_black_coordinates[63 - i] = sub_arm_theta_coordinates[i]

# ─── CHESS_SQUARE_THETA: sq name → manually-calibrated angles ────────
# Index = (rank-1)*8 + file_idx  →  trùng với chess.square integer
CHESS_SQUARE_THETA = {
    f"{FILES[_fidx]}{_rank}": arm_theta_coordinates[(_rank - 1) * 8 + _fidx]
    for _rank in range(1, 9)
    for _fidx in range(8)
}
print(f"[CHESS INIT] CHESS_SQUARE_THETA built: {len(CHESS_SQUARE_THETA)} squares")

# --- Game Classes ---

difficulty_options = [
    "Easy  -  ELO : 1000",
    "Normal  -  ELO : 1500",
    "Hard  -  ELO : 2000",
    "Grand_Master  -  ELO : 2600",
    "Impossible  -  ELO : 3800",
]

clock_options = [
    "20 seconds",
    "10 minutes",
    "15 minutes",
    "20 minutes",
    "30 minutes",
    "45 minutes",
    "60 minutes - 1h",
    "90 minutes - 1h30",
    "120 minutes - 2h",
]

increment_options = [
    "0 seconds",
    "5 seconds",
    "10 seconds",
    "15 seconds",
    "30 seconds",
]

mode_options = [
    "APP  :  User Interface Play",
    "CAMERA  :  Realtime Play",
]


class Game:
    def __init__(
        self,
        engine_path,
        player_color=chess.WHITE,
        target_elo=1000,
        timer=600,
        increment=0,
        play_mode=0,
        arduino_arm_enabled=False,
    ):  # Default ELO, player color and timer
        """Initializes the game with a chess board, player color, and engine path."""
        # Color for highlighting the last move
        self.LAST_MOVE_COLOR = (255, 255, 0)  # Yellow (0xFFFF00)
        self.last_move = None  # Store the last move made
        # ...existing code...
        self.engine_path = engine_path
        # Engine for AI moves (limited ELO)
        self.engine_elo = chess.engine.SimpleEngine.popen_uci(self.engine_path)
        if target_elo != 1000 and target_elo != 3800:
            self.engine_elo.configure(
                {"UCI_LimitStrength": True, "UCI_Elo": target_elo}
            )
        elif target_elo == 1000:
            self.engine_elo.configure({"UCI_LimitStrength": False, "Skill Level": 0})

        elif target_elo == 3800:
            self.engine_elo = chess.engine.SimpleEngine.popen_uci(self.engine_path)

        # Engine for best move recommendations (full strength)
        self.engine_hint = chess.engine.SimpleEngine.popen_uci(self.engine_path)
        self.board = chess.Board()
        self.board_status_before_move = None
        self.player_color = player_color
        self.flipped = player_color == chess.BLACK  # Flip board if player is black
        self.selected_square = None
        self.game_over = False
        self.game_over_message = None  # Message to display when game is over
        self.checking_first_choice = 0
        self.store_legal_move = []  # List to store legal moves for the selected piece
        self.target_elo = target_elo  # Store ELO for display
        self.max_best_eval_str = None  # Store the best eval string
        self._last_static_bm_turn = None  # Track last static best move turn
        self.last_move = None
        self.last_eval_score = 0.0

        """Store last evaluation score for the evaluation bar."""
        self.max_eval_score = 0.0  # Store max evaluation score for the evaluation bar
        self.max_eval_move = None

        """Store max evaluation move for the evaluation bar."""
        self.static_best_move = None  # Store static best move after AI delay
        self.max_best_move = None  # Store the best move with the highest eval
        self.max_best_eval = None  # Store the highest eval value
        self.quit_requested = False  # Flag to signal quit
        self.home_requested = False  # Flag to signal home action
        self.promotion_active = False  # Flag to track promotion UI

        # Timer variables
        self.ini_timer = timer  # Initial timer value in seconds
        self.player_timer = timer
        self.bot_timer = timer
        self.increment_time = increment  # Increment in seconds
        self.TIMER_PLAYER_DISPLAY = None  # Display for player timer
        self.TIMER_BOT_DISPLAY = None  # Display for bot timer
        self.timer_stopped = False
        # Game state tracking for UI display
        self.bot_thinking = False  # AI is computing move

        # Moving piece state
        self.ai_move_thread = None  # Thread for AI move
        self.ai_move_result = None  # Store AI move result
        self.stop_requested = False  # Tells threads to exit
        self.bot_move_complete = False
        self.arduino_arm_enabled = arduino_arm_enabled  # Arduino arm control flag
        self.bot_move_lock = threading.Lock()
        self.bot_from_square_angles = None
        self.bot_to_square_angles = None
        self.completed_move = None
        self.was_capture = False
        self.coordinates_data = None
        self.PROMOTION_RESERVE_POS = {
            chess.QUEEN: QUEEN_PROMOTION_POS,
            chess.ROOK: ROOK_PROMOTION_POS,
            chess.BISHOP: BISHOP_PROMOTION_POS,
            chess.KNIGHT: KNIGHT_PROMOTION_POS,
        }
        self.PROMOTION_RESERVE_SUB_POS = {
            chess.QUEEN: SUB_QUEEN_PROMOTION_POS,
            chess.ROOK: SUB_ROOK_PROMOTION_POS,
            chess.BISHOP: SUB_BISHOP_PROMOTION_POS,
            chess.KNIGHT: SUB_KNIGHT_PROMOTION_POS,
        }
        # True while arm is physically executing bot move
        self.waiting_for_physical_move = False
        # Thread that performs the physical arm movement
        self.physical_move_thread = None
        # Thread safety
        self.physical_move_lock = threading.Lock()  # Prevent multiple threads

        # Move History panel centralized config (put inside __init__)
        self.move_history_panel = {
            "orig_width": 220,  # original full width
            "height": 180,
            "x": LEFT_BORDER + SCREEN_WIDTH + 5,  # original left coordinate
            "y": SCREEN_HEIGHT // 2 + 192,  # panel vertical position
            "shrink_by": 30,  # total pixels to remove horizontally (left+right)
            "max_visible_lines": 5,  # number of lines shown
            "padding_between_white_black": 70,  # space between white and black moves (kept as you requested)
            "num_x_offset": 10,
            "right_margin_min": 12,
        }

        # Ensure scroll offset and history list exist
        self.move_history = getattr(self, "move_history", [])
        self.move_scroll_offset = getattr(self, "move_scroll_offset", 0)

        # ============ CAMERA MODE ATTRIBUTES ============
        self.camera_mode = False  # Will be set True if camera mode selected
        self.vision_system = None  # CameraVisionSystem instance
        self.waiting_for_camera_move = False  # Flag during player turn in camera mode
        self.camera_detection_attempts = 0  # Counter for retry logic
        self.max_camera_detection_attempts = 10  # Max attempts before reset reference
        self.last_camera_poll_time = 0  # For polling interval
        self.camera_poll_interval = 0.5  # Poll every 0.5 seconds
        self.camera_window = None  # CameraWindowManager

        # ============ ENHANCED PERCEPTION SYSTEM ============
        self.enhanced_perception = None  # EnhancedCameraVisionSystem
        self.camera_window = None  # CameraWindowManager (separate window)
        self.perception_frozen = False
        self.hand_detector = None
        self.hand_in_frame = False
        self.show_perception_status = True

    # ============ ENHANCED PERCEPTION METHODS ============
    def initialize_enhanced_perception(self) -> bool:
        """Initialize enhanced perception WITH camera window."""
        if not ENHANCED_PERCEPTION_AVAILABLE:
            print("❌ Enhanced Perception not available")
            return False

        if not self.vision_system or not self.vision_system._is_initialized:
            print("❌ Vision system not initialized")
            return False

        try:
            # Create enhanced perception
            self.enhanced_perception = EnhancedCameraVisionSystem(
                base_vision_system=self.vision_system,
                board=self.board,
                player_color=self.player_color,
            )

            # Start camera window in separate thread
            self.camera_window = CameraWindowManager(
                self.vision_system, window_name="Chess Camera - Press C to Calibrate"
            )

            # Set up callbacks
            self.camera_window.on_calibration_success = (
                self._on_camera_calibration_success
            )
            self.camera_window.on_calibration_fail = self._on_camera_calibration_fail

            # Start camera window
            if self.camera_window.start():
                print("✅ Camera Window started")
            else:
                print("⚠️ Failed to start camera window")

            # Set up perception callbacks
            self.enhanced_perception.state_machine.on_state_change = (
                self._on_perception_state_change
            )
            self.enhanced_perception.state_machine.debug_mode = True

            self.hand_detector = SimpleHandDetector()

            print("✅ Enhanced Perception System initialized")
            print("   - Camera Window: Running (separate window)")
            print("   - Temporal Voting: 6/10 frames consensus")
            print("   - Press [C] in camera window to calibrate")

            return True

        except Exception as e:
            print(f"❌ Failed to initialize enhanced perception: {e}")
            import traceback

            traceback.print_exc()
            return False

    def _on_camera_calibration_success(self):
        """Called when camera window calibration succeeds."""
        print("✅ Calibration successful from camera window")
        if self.enhanced_perception:
            self.enhanced_perception.recalibrate()
        # Capture initial state
        if self.vision_system:
            self.vision_system.capture_board_state()
            self.vision_system.save_current_state_as_reference()

    def _on_camera_calibration_fail(self):
        """Called when camera window calibration fails."""
        print("❌ Calibration failed - check ArUco markers")

    def _on_perception_state_change(self, old_state, new_state):
        """Callback for perception state changes."""
        if self.show_perception_status:
            try:
                from Chess_Perception_System import PerceptionState

                state_emoji = {
                    PerceptionState.STABLE: "🟢",
                    PerceptionState.HAND_DETECTED: "✋",
                    PerceptionState.CHANGE_DETECTED: "🔄",
                    PerceptionState.VALIDATING: "⏳",
                    PerceptionState.MOVE_CONFIRMED: "✅",
                    PerceptionState.ROBOT_MOVING: "🤖",
                    PerceptionState.WAITING_FOR_PLAYER: "👤",
                    PerceptionState.ERROR_RECOVERY: "⚠️",
                }
                emoji = state_emoji.get(new_state, "❓")
                print(f"{emoji} Perception: {old_state.name} → {new_state.name}")
            except:
                pass

    def process_camera_frame_enhanced(self):
        """Process camera frame using enhanced perception."""
        if not self.enhanced_perception or self.perception_frozen:
            return None

        try:
            self.enhanced_perception.update_board(self.board)
            confirmed_move = self.enhanced_perception.process_frame()

            if hasattr(self.enhanced_perception, "hand_detector"):
                self.hand_in_frame = (
                    self.enhanced_perception.hand_detector.last_detection
                )

            return confirmed_move
        except Exception as e:
            print(f"❌ Error in enhanced perception: {e}")
            return None

    def freeze_perception_for_robot(self):
        # Freeze perception during robot motion.
        if self.enhanced_perception:
            # IMPORTANT: Capture state BEFORE freezing
            self.enhanced_perception.capture_pre_bot_state()
            self.enhanced_perception.freeze_perception()
        self.perception_frozen = True
        print("🔒 Perception FROZEN")

    def unfreeze_perception_after_robot(self, bot_move: chess.Move = None):
        """
        Unfreeze perception after robot finishes.
        Args:
            bot_move: The move bot just made. Player needs to execute this on physical board before they can make their own move.
        """
        if self.enhanced_perception:
            self.enhanced_perception.unfreeze_perception(pending_bot_move=bot_move)

        self.perception_frozen = False
        print("🔓 Perception UNFROZEN")

        if bot_move:
            print(
                f"📌 Waiting for bot move {bot_move} to be executed on physical board"
            )

    def stop_camera_window(self):
        """Stop the camera window."""
        if self.camera_window:
            self.camera_window.stop()
            self.camera_window = None

    def add_move_to_history(self, move, board_before_move):
        """Add a move to the history in algebraic notation and scroll to latest."""
        algebraic_move = self.move_to_algebraic_notation(move, board_before_move)
        self.move_history.append(algebraic_move)

        # Keep scroll showing latest moves (visible moves = lines * 2)
        visible_moves = self.move_history_panel["max_visible_lines"] * 2
        self.move_scroll_offset = max(0, len(self.move_history) - visible_moves)

    def handle_move_history_scroll(self, pos, scroll_direction):
        """Handle scrolling in move history panel (mouse wheel)."""
        move_history_scale = self.move_history_panel
        orig_width = move_history_scale["orig_width"]
        shrink_by = move_history_scale.get("shrink_by", 0)
        panel_width = orig_width - shrink_by
        panel_x = move_history_scale["x"] + shrink_by // 2
        panel_y = move_history_scale["y"]
        panel_height = move_history_scale["height"]

        # If mouse is inside the panel area, adjust scroll offset
        if (
            panel_x <= pos[0] <= panel_x + panel_width
            and panel_y <= pos[1] <= panel_y + panel_height
        ):
            visible_moves = move_history_scale["max_visible_lines"] * 2
            max_scroll = max(0, len(self.move_history) - visible_moves)

            # scroll_direction > 0 : wheel up (older moves) ; < 0 : wheel down (newer moves)
            step = 2  # move by two entries (white+black) per step
            if scroll_direction > 0:
                # scroll up => show earlier moves (decrease offset)
                self.move_scroll_offset = max(0, self.move_scroll_offset - step)
            else:
                # scroll down => show later moves (increase offset)
                self.move_scroll_offset = min(
                    max_scroll, self.move_scroll_offset + step
                )

            return True

        return False

    def move_to_algebraic_notation(self, move, board_before_move):
        """Convert a chess.Move to algebraic notation (e.g., 'Nf3', 'exd5', 'O-O')."""
        try:
            temp_board = board_before_move.copy()
            algebraic_move = temp_board.san(move)
            return algebraic_move
        except Exception as e:
            print(f"Error converting move to algebraic notation: {e}")
            # Fallback to UCI notation
            try:
                return move.uci()
            except:
                return str(move)

    def draw_move_history_panel(self, screen):
        """Draw the move history panel using centralized config in self.move_history_panel with fixed header row 'No. White Black'."""
        move_history_scale = self.move_history_panel
        orig_width = move_history_scale["orig_width"]
        shrink_by = move_history_scale.get("shrink_by", 0)
        panel_width = orig_width - shrink_by
        panel_x = move_history_scale["x"] + shrink_by // 2
        panel_y = move_history_scale["y"]
        panel_height = move_history_scale["height"]

        # Background and border
        pygame.draw.rect(
            screen,
            (240, 240, 240),
            (panel_x, panel_y, panel_width, panel_height),
            border_radius=7,
        )
        pygame.draw.rect(
            screen,
            (0, 0, 0),
            (panel_x, panel_y, panel_width, panel_height),
            3,
            border_radius=7,
        )

        # Fonts
        try:
            title_font = pygame.font.Font(
                f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 20
            )
            content_font = pygame.font.Font(
                f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 16
            )
            content_font_head = pygame.font.Font(
                f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 17
            )
        except:
            title_font = pygame.font.Font(None, 20)
            content_font = pygame.font.Font(None, 16)
            content_font_head = pygame.font.Font(None, 17)

        # Title
        title_text = title_font.render("Move History", True, (0, 0, 0))
        title_rect = title_text.get_rect(
            center=(panel_x + panel_width // 2, panel_y + 19)
        )
        screen.blit(title_text, title_rect)

        # Separator under title
        pygame.draw.line(
            screen,
            (0, 0, 0),
            (panel_x + 8, panel_y + 36),
            (panel_x + panel_width - 8, panel_y + 36),
            2,
        )

        # Separator vertical line 1
        pygame.draw.line(
            screen,
            (0, 0, 0),
            (panel_x + 41, panel_y + 44),
            (panel_x + 41, panel_y + 172),
            2,
        )

        # Separator vertical line 2
        pygame.draw.line(
            screen,
            (0, 0, 0),
            (panel_x + 111, panel_y + 44),
            (panel_x + 111, panel_y + 172),
            2,
        )

        # ---- Fixed header row ----
        header_y = panel_y + 46  # ngay dưới line
        header_surface_no = content_font_head.render("No.", True, GREEN_120_50)
        header_surface_white = content_font_head.render("White", True, GREEN_120_50)
        header_surface_black = content_font_head.render("Black", True, GREEN_120_50)

        num_x = panel_x + move_history_scale.get("num_x_offset", 17)
        padding_after_number = 60
        white_x = panel_x + padding_after_number
        black_x = white_x + move_history_scale.get("padding_between_white_black", 70)

        screen.blit(header_surface_no, (num_x - 1, header_y))
        screen.blit(header_surface_white, (white_x - 7, header_y))
        screen.blit(header_surface_black, (black_x - 7, header_y))

        # ---- Moves ----
        # If no moves, early return (but keep panel drawn)
        if not self.move_history:
            return

        # Render moves
        y_start = panel_y + 68
        line_height = 20
        max_visible_lines = move_history_scale["max_visible_lines"]
        visible_moves = max_visible_lines * 2

        # Clamp scroll offset
        max_scroll = max(0, len(self.move_history) - visible_moves)
        self.move_scroll_offset = min(max_scroll, max(0, self.move_scroll_offset))
        start_move_idx = self.move_scroll_offset

        line_count = 0
        move_idx = start_move_idx

        # Layout from config
        right_margin_min = move_history_scale.get("right_margin_min", 12)

        # black column default scales with panel width to avoid overflow when narrowed
        black_column_default = panel_x + min(110, max(80, panel_width - 90))

        # Draw rows
        while move_idx < len(self.move_history) and line_count < max_visible_lines:
            if move_idx % 2 == 0:
                move_number = (move_idx // 2) + 1
                white_move = self.move_history[move_idx]
                black_move = (
                    self.move_history[move_idx + 1]
                    if (move_idx + 1) < len(self.move_history)
                    else ""
                )

                move_number_text = f"{move_number}."
                number_surface = content_font.render(move_number_text, True, (0, 0, 0))
                y_pos = y_start + line_count * line_height
                screen.blit(number_surface, (num_x, y_pos))

                # White move: fixed column instead of dynamic width
                white_surface = content_font.render(white_move, True, (0, 0, 0))
                screen.blit(white_surface, (white_x, y_pos))

                # Smart black column placement:
                if black_move:
                    black_surface = content_font.render(black_move, True, (0, 0, 0))
                    black_rect = black_surface.get_rect()

                    candidate_x = max(
                        black_column_default,
                        white_x + move_history_scale["padding_between_white_black"],
                    )
                    max_allowed_x = (
                        panel_x + panel_width - right_margin_min - black_rect.width
                    )
                    black_x = min(candidate_x, max_allowed_x)

                    if black_x < black_column_default:
                        black_x = black_column_default
                        black_x = min(black_x, max_allowed_x)

                    screen.blit(black_surface, (black_x, y_pos))

                move_idx += 2 if black_move else 1
                line_count += 1
            else:
                move_idx += 1  # safety

        # Scroll indicators
        if len(self.move_history) > visible_moves:
            if start_move_idx > 0:
                pygame.draw.polygon(
                    screen,
                    (0, 0, 0),
                    [
                        (panel_x + panel_width - 15, panel_y + 44),
                        (panel_x + panel_width - 10, panel_y + 49),
                        (panel_x + panel_width - 5, panel_y + 44),
                    ],
                )
            if start_move_idx < max_scroll:
                pygame.draw.polygon(
                    screen,
                    (0, 0, 0),
                    [
                        (panel_x + panel_width - 15, panel_y + panel_height - 10),
                        (panel_x + panel_width - 10, panel_y + panel_height - 15),
                        (panel_x + panel_width - 5, panel_y + panel_height - 10),
                    ],
                )

    def is_player_input_allowed(self):
        """Comprehensive check if player input should be allowed"""
        # Block if game is over
        if self.game_over:
            return False

        # Block if not logically player's turn
        if self.board.turn != self.player_color:
            return False

        # Block if bot is thinking
        if getattr(self, "bot_thinking", False):
            return False

        # Block if bot is physically moving (KEY FIX)
        if getattr(self, "waiting_for_physical_move", False):
            return False

        # Allow input when all conditions are met
        return True

    def get_current_game_state(self):
        """Get current game state for display"""
        if getattr(self, "bot_thinking", False):
            return "BOT_THINKING"
        elif getattr(self, "waiting_for_physical_move", False) and getattr(
            self, "arduino_arm_enabled", False
        ):
            return "BOT_MOVING"
        elif self.board.turn == self.player_color and self.is_player_input_allowed():
            return "PLAYER_TURN"
        else:
            return "WAITING"

    def draw_best_move_panel(self, screen):
        """Draw the Best Move panel at the top right of the screen."""
        panel_width = 200
        panel_height = 92
        panel_x = LEFT_BORDER + SCREEN_WIDTH + 15
        panel_y = 11

        # Background + border
        pygame.draw.rect(
            screen,
            (80, 245, 240),
            (panel_x, panel_y, panel_width, panel_height),
            border_radius=7,
        )

        pygame.draw.rect(
            screen,
            (0, 0, 0),
            (panel_x, panel_y, panel_width, panel_height),
            3,
            border_radius=7,
        )

        # Fonts
        try:
            title_font = pygame.font.Font(
                f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 20
            )
            content_font = pygame.font.Font(
                f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 17
            )
            content_font_DejaVu = pygame.font.Font(
                f"{PROJECT_PATH}/assets/dejavu_font_ttf/DejaVuSansCondensed-Bold.ttf",
                16,
            )
        except:
            title_font = pygame.font.Font(None, 20)
            content_font = pygame.font.Font(None, 17)
            content_font_DejaVu = pygame.font.Font(None, 17)

        # Title
        title_text = title_font.render("Best Move", True, (0, 0, 0))
        title_rect = title_text.get_rect(
            center=(panel_x + panel_width // 2, panel_y + 18)
        )
        screen.blit(title_text, title_rect)

        # Separator line 1
        pygame.draw.line(
            screen,
            (0, 0, 0),
            (panel_x + 8, panel_y + 32),
            (panel_x + panel_width - 8, panel_y + 32),
            2,
        )

        # Separator line 2
        pygame.draw.line(
            screen,
            (0, 0, 0),
            (panel_x + panel_width // 2, panel_y + 38),
            (panel_x + panel_width // 2, panel_y + 83),
            2,
        )

        # Nội dung
        if (
            self.board.turn == self.player_color
            and self.max_best_move is not None
            and self.max_best_eval_str is not None
        ):
            move_str = self.max_best_move

            # Parse move + piece
            if len(move_str) >= 4:
                from_sq, to_sq = move_str[:2], move_str[2:4]
                arrow_right = "\u2192"  # Unicode for right arrow
                move_display = f"{from_sq} {arrow_right} {to_sq}"
                # Lấy quân cờ
                move_obj = chess.Move.from_uci(move_str)
                piece = self.board.piece_at(move_obj.from_square)
                if piece:
                    mapping = {
                        "P": "Pawn",
                        "N": "Knight",
                        "B": "Bishop",
                        "R": "Rook",
                        "Q": "Queen",
                        "K": "King",
                    }
                    piece_name = mapping.get(
                        piece.symbol().upper(), piece.symbol().upper()
                    )
                else:
                    piece_name = ""
            else:
                move_display, piece_name = move_str, ""

            # Render text: piece trên, move dưới, eval bên phải
            piece_surface = content_font.render(piece_name, True, (0, 0, 0))
            move_surface = content_font_DejaVu.render(move_display, True, (0, 0, 0))
            evaluation_title_surface = content_font.render(f"Rating", True, (0, 0, 0))

            # === Unified, robust eval normalization & sign inversion ===
            eval_raw = self.max_best_eval_str

            display_eval = "--"

            if eval_raw is None or eval_raw == "--":
                display_eval = "--"
            else:
                s = str(eval_raw).strip()

                # Replace unicode minus (nếu có) bằng normal hyphen
                s = s.replace("−", "-")

                # CASE A: user-readable "Mate in N" (normalize)
                if s.lower().startswith("mate"):
                    parts = s.split()
                    try:
                        n = int(parts[-1])
                        if n == 0:
                            n = 1
                        display_eval = f"Mate in {n}"
                    except:
                        display_eval = s  # fallback giữ nguyên

                # CASE B: compact "M3" / "M0" / "M10"
                elif s.startswith("M"):
                    try:
                        n = int(s[1:])
                        if n == 0:
                            n = 1
                        display_eval = f"Mate in {n}"
                    except:
                        display_eval = s  # fallback

                # CASE C: numeric centipawn string, cần đảo dấu
                else:
                    try:
                        val = float(s)
                        # inv = -val
                        display_eval = f"{val:+.2f}"
                    except Exception:
                        display_eval = s  # fallback giữ nguyên nếu parse fail

            # Render the evaluation surface
            evaluation_value_surface = content_font.render(
                display_eval, True, (0, 0, 0)
            )

            # adjust x a bit if it's long (Mate in ...)
            if display_eval.startswith("Mate"):
                eval_x = panel_x + 110
            else:
                eval_x = panel_x + 125

            piece_offsets = {
                "Pawn": 30,
                "Knight": 23,
                "Bishop": 23,
                "Rook": 30,
                "Queen": 25,
                "King": 31,
            }
            x_offset = piece_offsets.get(piece_name, 26)

            # Blit
            screen.blit(piece_surface, (panel_x + x_offset, panel_y + 39))
            screen.blit(move_surface, (panel_x + 21, panel_y + 62))
            screen.blit(evaluation_title_surface, (panel_x + 123, panel_y + 39))
            screen.blit(evaluation_value_surface, (eval_x, panel_y + 62))

    def get_best_move(self):
        """Get the best move for the current position as a string (UCI format) using full-strength engine."""
        try:
            result = self.engine_hint.play(self.board, chess.engine.Limit(time=0.1))
            if result.move:
                return result.move.uci()
            else:
                return "--"
        except Exception:
            return "--"

    def get_best_move_and_eval(self):
        """Get the best move (UCI) and the evaluation for the CURRENT position (not after applying that move)."""
        try:
            # Get best move (UCI)
            result = self.engine_hint.play(self.board, chess.engine.Limit(time=0.1))
            move = result.move.uci() if result.move else "--"

            # Analyse the CURRENT board (khớp với evaluation bar)
            info = self.engine_hint.analyse(self.board, chess.engine.Limit(time=0.1))
            score = info.get("score")
            if score is None:
                return move, "--"
            score = score.relative

            if score.is_mate():
                mate_n = abs(score.mate())
                # guard: nếu engine trả 0 thì sửa thành 1
                if mate_n == 0:
                    mate_n = 1
                eval_str = f"M{mate_n}"

                # === DEBUG: in ra mate distance để so sánh ===
                print(
                    f"[DEBUG] Best move {move}, engine mate distance = {score.mate()}, display = {eval_str}"
                )
            else:
                eval_str = f"{score.cp/100.0:+.2f}"

            return move, eval_str
        except Exception as e:
            print(f"get_best_move_and_eval error: {e}")
            return "--", "--"

    def set_static_best_move(self):
        """Update the best move and its evaluation only once, immediately after the bot made a move (when the turn switches to the player), and not again until the next bot move. Clear the display when it's not the player's turn."""
        if not hasattr(self, "_last_static_bm_turn"):
            self._last_static_bm_turn = None
        if self.board.turn == self.player_color and not self.game_over:
            if self._last_static_bm_turn != self.board.fullmove_number:
                # Remove the old best move before displaying the new one
                self.max_best_eval = None
                self.max_best_move = None
                self.max_best_eval_str = None
                move, eval_str = self.get_best_move_and_eval()
                # Try to parse eval_str as a float or mate
                eval_value = None
                if eval_str and eval_str.startswith("M"):
                    try:
                        mate_val = int(eval_str[1:])
                        eval_value = (
                            10000 - mate_val if mate_val > 0 else -10000 + abs(mate_val)
                        )
                    except Exception:
                        eval_value = None
                else:
                    try:
                        eval_value = float(eval_str)
                    except Exception:
                        eval_value = None
                self.max_best_eval = eval_value
                self.max_best_move = move
                self.max_best_eval_str = eval_str
                self._last_static_bm_turn = self.board.fullmove_number
        else:
            # Not player's turn: clear the best move display
            self.max_best_eval = None
            self.max_best_move = None
            self.max_best_eval_str = None

    def reset(self):
        """Resets the game state and clears last move highlight. Also resets ELO input box to current ELO."""
        self.board.reset()
        self.board_status_before_move = None
        self.selected_square = None
        self.game_over = False
        self.game_over_message = None  # Message to display when game is over
        self.last_move = None  # Clear last move highlight
        self.promotion_active = False  # Reset promotion UI
        self.player_timer = self.ini_timer  # Reset player timer
        self.bot_timer = self.ini_timer  # Reset bot timer
        self.TIMER_PLAYER_DISPLAY = None  # Reset player timer display
        self.TIMER_BOT_DISPLAY = None  # Reset bot timer display
        self.ai_move_thread = None
        self.ai_move_result = None  # Reset AI move result
        self.static_best_move = None  # Reset static best move
        self.max_best_move = None  # Reset max best move
        self.max_best_eval = None  # Reset max best eval
        self.max_best_eval_str = None  # Reset max best eval string
        self._last_static_bm_turn = None
        self.quit_requested = False  # Reset quit flag
        self.home_requested = False  # Reset home flag
        self.stop_requested = False  # Reset stop requested flag
        self.set_static_best_move()  # Reset static best move
        self.coordinates_data = None
        self.bot_from_square_angles = None
        self.bot_to_square_angles = None
        self.completed_move = None
        self.was_capture = False
        # Reset move history
        self.move_history = []
        self.move_scroll_offset = 0
        # Reset state tracking flags
        self.bot_thinking = False
        self.waiting_for_physical_move = False

    def handle_mouse_click(self, pos, screen):
        """Handles mouse clicks to select and move pieces. Prevents out-of-bounds errors."""
        # NEW: Comprehensive input blocking
        if not self.is_player_input_allowed():
            current_state = self.get_current_game_state()
            print(f"DEBUG: Player input blocked - Current state: {current_state}")
            return  # Exit early - block all input

        # Normal mouse click handling (keep unchanged)
        col, row = self.get_square_from_mouse(pos)
        # Ensure row and col are within 0-7
        if not (0 <= row < 8 and 0 <= col < 8):
            return
        # Always store/display selected_square in UI coordinates (flipped for black)
        ui_col, ui_row = col, row
        # Convert to board coordinates for chess engine
        board_col = 7 - col if self.flipped else col
        board_row = 7 - row if self.flipped else row
        square = chess.square(board_col, 7 - board_row)

        if self.selected_square is None:
            # Select a piece if it belongs to the current player
            print("\n + selected a square: ", (board_col, board_row))
            print("self.selected_square: ", self.selected_square)
            if (
                self.board.piece_at(square) is not None
                and self.board.color_at(square) == self.player_color
            ):
                print("self.board.piece_at(square): ", self.board.piece_at(square))
                self.selected_square = (ui_col, ui_row)
        else:
            # Try to make a move
            from_ui_col, from_ui_row = self.selected_square
            from_board_col = 7 - from_ui_col if self.flipped else from_ui_col
            from_board_row = 7 - from_ui_row if self.flipped else from_ui_row
            from_square = chess.square(from_board_col, 7 - from_board_row)
            to_square = square

            # Check for pawn promotion (for both white and black)
            piece = self.board.piece_at(from_square)
            if piece and piece.piece_type == chess.PAWN:
                # For white, promotion if to_square is rank 0; for black, rank 7
                if (
                    self.player_color == chess.WHITE
                    and chess.square_rank(from_square) == 6
                    and chess.square_rank(to_square) == 7
                ) or (
                    self.player_color == chess.BLACK
                    and chess.square_rank(from_square) == 1
                    and chess.square_rank(to_square) == 0
                ):
                    self.promotion_active = True
                    promotion = self.get_promotion_choice(
                        screen=pygame.display.get_surface()
                    )
                    self.promotion_active = False
                    # Use correct case for promotion piece symbol
                    if piece.color == chess.WHITE:
                        promo_piece = chess.Piece.from_symbol(
                            promotion.upper()
                        ).piece_type
                    else:
                        promo_piece = chess.Piece.from_symbol(
                            promotion.lower()
                        ).piece_type
                    # MAKE THE PROMOTION MOVE
                    move = chess.Move(
                        from_square,
                        to_square,
                        promotion=promo_piece,
                    )
                else:
                    move = chess.Move(from_square, to_square)
            else:
                move = chess.Move(from_square, to_square)

            # Debugging output
            print(
                "makemove_selected_square - [from_square]: ",
                (from_board_col, from_board_row),
                " - or: ",
                from_square,
            )
            print("Makemove - [to_square]: ", to_square)
            print(" --> move: ", move, "\n")

            if move in self.board.legal_moves:
                print(
                    " --> Valid move: ",
                    move,
                    " [--------] from_square: ",
                    move.from_square,
                    " ------>  to_square: ",
                    move.to_square,
                    "\n",
                )
                print(f"\n[MOVE] Player move: {move}\n")

                # Store board state before move for algebraic notation
                board_before_move = self.board.copy()
                # Make the move
                self.board.push(move)
                # Add move to history
                self.add_move_to_history(move, board_before_move)
                # Print the initial board state
                self.print_board()
                # Store the last move and After user move, freeze bar: do not update evaluation
                self.last_move = move  # Keep last_eval_score unchanged
                # Add increment time for player after successful move
                print(f"\n[MOVE] Player move: {move}")
                print("[MOVE] Adding increment for player...")
                self.add_increment_time(self.player_color)

            else:
                print(
                    "Invalid move attempt [Fail Move]: ",
                    move,
                    " [--------] from_square: ",
                    move.from_square,
                    " ------>  to_square: ",
                    move.to_square,
                    "\n",
                )

            # Reset promotion screen
            screen.fill(
                (180, 238, 180),
                (LEFT_BORDER + SCREEN_WIDTH, 0, RIGHT_BORDER, SCREEN_HEIGHT),
            )  # Clear right panel
            self.draw(screen)  # Redraw to clear promotion UI
            pygame.display.flip()

            self.selected_square = (
                None  # Deselect after making a move or invalid move attempt
            )

        # Debugging output
        print("\nsquare: ", square)
        print("self.selected_square: ", self.selected_square, "\n")

    def get_promotion_choice(self, screen):
        """Display promotion options graphically and return the user's choice."""
        promotion_options = ["q", "r", "b", "n"]

        # For black, reverse the order for UI
        if self.flipped:
            promotion_options_ui = promotion_options[::-1]
        else:
            promotion_options_ui = promotion_options

        piece_images = [
            PIECE_IMAGES[p.upper() if self.player_color == chess.WHITE else p.lower()]
            for p in promotion_options_ui
        ]

        # Arrange 2x2 grid
        rects = []
        start_x = LEFT_BORDER + SCREEN_WIDTH + 45
        start_y = 230
        for i in range(4):
            dx = (i % 2) * 80
            dy = (i // 2) * 80
            rects.append(pygame.Rect(start_x + dx, start_y + dy, 64, 64))

        # ================================================================
        # CREATE OVERLAY ONCE (outside loop for performance)
        # ================================================================
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((200, 200, 200, 128))  # Gray, half transparent

        selected = None

        while selected is None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    safe_pygame_quit()
                    sys.exit()
                if event.type == pygame.MOUSEBUTTONDOWN:
                    for i, rect in enumerate(rects):
                        if rect.collidepoint(event.pos):
                            # Map UI index back to promotion_options
                            if self.flipped:
                                selected = promotion_options[::-1][i]
                            else:
                                selected = promotion_options[i]
                            break

            # ============================================================
            # REDRAW BOARD EVERY FRAME TO PREVENT OVERLAY STACKING
            # ============================================================

            # 1. Redraw the board (clears previous frame's overlay)
            self.draw_board(screen, offset_x=LEFT_BORDER, offset_y=BOARD_Y_OFFSET)

            # 2. Blit pre-created overlay on FRESH board
            screen.blit(overlay, (LEFT_BORDER, BOARD_Y_OFFSET))

            # 3. Clear right panel (draw options area)
            screen.fill(
                (180, 238, 180),
                (LEFT_BORDER + SCREEN_WIDTH, 0, RIGHT_BORDER, screen.get_height()),
            )

            # 4. Redraw board border AFTER filling right panel (fix border disappearing)
            self.draw_board_border(
                screen, offset_x=LEFT_BORDER, offset_y=BOARD_Y_OFFSET
            )

            # 5. Draw labels above promotion options
            try:
                font = pygame.font.Font(
                    f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 20
                )
            except:
                font = pygame.font.Font(None, 20)

            label_text_1 = "choose type of pieces"
            label_surface_1 = font.render(label_text_1, True, (0, 0, 0))
            label_rect_1 = label_surface_1.get_rect(
                center=(
                    LEFT_BORDER + SCREEN_WIDTH + RIGHT_BORDER // 2,
                    start_y - 60,
                )
            )
            pygame.draw.rect(
                screen,
                (180, 238, 180),
                (
                    label_rect_1.left - 4,
                    label_rect_1.top - 2,
                    label_rect_1.width + 8,
                    label_rect_1.height + 4,
                ),
            )
            screen.blit(label_surface_1, label_rect_1)

            # Draw label for promotion options
            label_text_2 = "for promotion"
            label_surface_2 = font.render(label_text_2, True, (0, 0, 0))
            label_rect_2 = label_surface_2.get_rect(
                center=(
                    LEFT_BORDER + SCREEN_WIDTH + RIGHT_BORDER // 2 + 5,
                    start_y - 30,
                )
            )
            pygame.draw.rect(
                screen,
                (180, 238, 180),
                (
                    label_rect_2.left - 4,
                    label_rect_2.top - 2,
                    label_rect_2.width + 8,
                    label_rect_2.height + 4,
                ),
            )
            screen.blit(label_surface_2, label_rect_2)

            # 6. Draw 2x2 grid of promotion pieces, centered in their squares
            for i, img in enumerate(piece_images):
                rect = rects[i]
                img_rect = img.get_rect(center=rect.center)
                screen.blit(img, img_rect.topleft)
                pygame.draw.rect(screen, (0, 0, 0), rect, 3)  # Border

            pygame.display.flip()

        return selected

    def get_square_from_mouse(self, pos):
        """Converts mouse coordinates to chessboard square coordinates, accounting for left border offset and orientation."""
        x, y = pos
        col = (x - LEFT_BORDER) // SQUARE_SIZE
        row = (y - BOARD_Y_OFFSET) // SQUARE_SIZE
        # Do not flip here, flip is handled in handle_mouse_click
        return col, row

    def calculate_time(self):
        """Calculate the time limit for AI move based on player and bot timers."""
        if self.target_elo == 1000:
            return 0.5
        elif self.target_elo == 1500:
            return 5
        elif self.target_elo == 2000:
            return 10
        elif self.target_elo == 2600:
            return 15
        elif self.target_elo == 3800:
            return 20

    def make_ai_move(self):
        """Initiates an AI move using Stockfish engine without blocking."""
        if (
            not self.game_over
            and self.board.turn != self.player_color
            and self.ai_move_thread is None
        ):
            self.ai_think_start_time = pygame.time.get_ticks()
            # Clear player turn and mark bot as thinking
            self.bot_thinking = True  # Show "Bot is thinking..."
            self.ai_move_thread = threading.Thread(target=self.compute_ai_move)
            self.ai_move_thread.daemon = True  # Makes thread auto-terminate
            self.ai_move_thread.start()

    def compute_ai_move(self):
        try:
            if self.stop_requested:
                return

            # Add timeout protection
            result = self.engine_elo.play(
                self.board,
                chess.engine.Limit(
                    time=min(self.calculate_time(), 30)
                ),  # Max 30 seconds
            )

            if not self.stop_requested:
                end_time = pygame.time.get_ticks()
                duration = end_time - self.ai_think_start_time  # how long AI took

                if duration < 3000:
                    self.ai_move_ready_time = (
                        self.ai_think_start_time + 3000
                    )  # wait longer
                else:
                    self.ai_move_ready_time = end_time  # ready now

                self.ai_move_result = result

        except chess.engine.EngineTerminatedError:
            print("Engine was terminated")
            self.ai_move_result = None

        except Exception as e:
            print(f"AI thread error: {e}")
            self.ai_move_result = None

    def apply_ai_move(self):
        """Applies the AI move if computation is complete."""
        if self.ai_move_thread and self.ai_move_thread.is_alive():
            return  # AI move still computing

        if self.ai_move_result:
            if pygame.time.get_ticks() >= self.ai_move_ready_time:
                # IMPORTANT: Check if it's a capture BEFORE pushing the move
                self.was_capture = self.board.is_capture(self.ai_move_result.move)

                # Store board state before move for algebraic notation
                board_before_move = self.board.copy()
                # physical handler can inspect pre-move position (en-passant / castling)
                self.board_status_before_move = board_before_move

                # Now push the move
                self.board.push(self.ai_move_result.move)

                # Add AI move to history
                self.add_move_to_history(self.ai_move_result.move, board_before_move)
                self.last_move = self.ai_move_result.move  # Store the last move
                self.completed_move = (
                    self.ai_move_result.move
                )  # For handling physical move

                # After computer move, update evaluation
                self.last_eval_score = self.get_evaluation()

                # Add increment time for bot after successful move
                bot_color = (
                    chess.WHITE if self.player_color == chess.BLACK else chess.BLACK
                )

                print("\nAI Bot move thread: ", self.ai_move_thread)
                print("AI Bot move result: ", self.ai_move_result)
                print(
                    "AI Bot move applied [ai_move_result.move]: ",
                    self.ai_move_result.move,
                    " [--------] from_square: ",
                    self.ai_move_result.move.from_square,
                    " ------>  to_square: ",
                    self.ai_move_result.move.to_square,
                    "\n",
                )

                # Update Data coordinate for communication
                if self.player_color != chess.WHITE:
                    self.coordinates_data = f"Move [from_square: {self.ai_move_result.move.from_square} - with {white_coordinates[self.ai_move_result.move.from_square]}] -----> [to_square: {self.ai_move_result.move.to_square} - with {white_coordinates[self.ai_move_result.move.to_square]}]"
                    self.bot_from_square_angles = white_coordinates[
                        self.ai_move_result.move.from_square
                    ]
                    self.bot_to_square_angles = white_coordinates[
                        self.ai_move_result.move.to_square
                    ]
                else:
                    self.coordinates_data = f"Move [from_square: {self.ai_move_result.move.from_square} - with {black_coordinates[self.ai_move_result.move.from_square]}] -----> [to_square: {self.ai_move_result.move.to_square} - with {black_coordinates[self.ai_move_result.move.to_square]}]"
                    self.bot_from_square_angles = black_coordinates[
                        self.ai_move_result.move.from_square
                    ]
                    self.bot_to_square_angles = black_coordinates[
                        self.ai_move_result.move.to_square
                    ]

                # DEBUG: Print angles to verify they're set
                print(f"DEBUG: bot_from_square_angles = {self.bot_from_square_angles}")
                print(f"DEBUG: bot_to_square_angles = {self.bot_to_square_angles}")
                print(f"DEBUG: was_capture = {self.was_capture}")
                print(f"DEBUG: Setting bot_move_complete = True")

                # Transition from thinking to moving
                self.bot_thinking = False  # Hide "thinking"
                # Signal that physical movement must occur — keep bot timer counting

                if self.arduino_arm_enabled:
                    # Arduino mode: signal physical arm movement needed
                    self.waiting_for_physical_move = True
                    with self.bot_move_lock:
                        self.bot_move_complete = True
                        print(f"DEBUG: bot_move_complete set to True inside lock")
                else:
                    # No Arduino arm: skip physical move entirely
                    print("DEBUG: Arduino arm disabled — skipping physical move")
                    self.waiting_for_physical_move = False
                    self.completed_move = None
                    self.was_capture = False
                    self.board_status_before_move = None

                    # Add increment time for bot
                    if not self.game_over:
                        bot_color = (
                            chess.WHITE
                            if self.player_color == chess.BLACK
                            else chess.BLACK
                        )
                        self.add_increment_time(bot_color)

                    # Camera mode: signal waiting for player move
                    if self.camera_mode and self.board.turn == self.player_color:
                        self.waiting_for_camera_move = True
                        self.camera_detection_attempts = 0

                    if self.camera_mode and self.enhanced_perception:
                        self.enhanced_perception.recalibrate()

                # Reset AI state (always)
                self.ai_move_thread = None
                self.ai_move_result = None
                self.ai_move_ready_time = None
                self.ai_think_start_time = None

    def bot_safe_move_piece(
        self, from_angles, to_angles, sub_from_angles=None, sub_to_angles=None
    ):
        """
        Wrapper around move_piece_with_sub using raw theta angles.
        All args are raw angles [t1,t2,t3,t4]. Pulse computed on-the-fly.
        Flow: sub_A → A (grip) → sub_A → sub_B → B (release) → sub_B
        """
        try:
            r = move_piece_with_sub(
                from_angles, to_angles, sub_from_angles, sub_to_angles
            )
            if r is None:
                return True
            return bool(r)
        except Exception as e:
            print(
                f"[ERROR] move_piece_with_sub({from_angles} -> {to_angles}) raised: {e}"
            )
            return False

    def bot_emergency_home(self):
        """Emergency return to home position - best effort, no exceptions."""
        try:
            move_arm(WAIT_POSITION)
            gripper_gripped()
            print("[RECOVERY] Emergency home completed")
        except Exception as e:
            print(f"[RECOVERY] Emergency home failed: {e}")

    def bot_is_castling_move(self, move, board_before):
        """
        Detect if the move is castling.
        Returns: True if castling, False otherwise
        """
        if board_before is None:
            return False

        piece_before = board_before.piece_at(move.from_square)
        if not piece_before or piece_before.piece_type != chess.KING:
            return False

        file_diff = chess.square_file(move.to_square) - chess.square_file(
            move.from_square
        )
        return abs(file_diff) == 2

    def bot_handle_capture_move(
        self, move, board_before, coord_map, sub_coord_map, fallback_to
    ):
        """
        Handle piece capture (normal + en-passant).
        Removes captured piece to OFFBOARD using sub-coordinate approach path.
        Returns: True on success (or if no capture), False on failure
        """
        # No capture - success
        if not getattr(self, "was_capture", False):
            return True

        print("DEBUG: Handling capture...")

        try:
            # Determine captured square
            if board_before is not None and board_before.is_en_passant(move):
                captured_sq = chess.square(
                    chess.square_file(move.to_square),
                    chess.square_rank(move.from_square),
                )
                print(f"DEBUG: En-passant capture at {captured_sq}")
            else:
                captured_sq = move.to_square
                print(f"DEBUG: Normal capture at {captured_sq}")

            # Get angles with fallback
            try:
                captured_angles = coord_map[captured_sq]
            except (KeyError, IndexError):
                print(
                    f"[WARN] Captured square {captured_sq} not in coord_map, using fallback"
                )
                captured_angles = fallback_to

            if not captured_angles:
                print("[ERROR] No angles for captured square")
                self.physical_move_error = "No angles for captured piece"
                return False

            # Get sub-coordinate for captured square
            sub_captured_angles = None
            if sub_coord_map is not None:
                try:
                    sub_captured_angles = sub_coord_map[captured_sq]
                except (KeyError, IndexError, TypeError):
                    pass

            # Execute removal: sub_captured → captured (grip) → sub_captured → OFFBOARD (release)
            print(f"Removing captured piece from {captured_sq} to OFFBOARD")
            if not self.bot_safe_move_piece(
                captured_angles,
                OFFBOARD_POSITION,
                sub_captured_angles,
                SUB_OFFBOARD_POSITION,
            ):
                print("[ERROR] Failed to remove captured piece")
                self.physical_move_error = "Capture removal failed"
                return False

            time.sleep(0.15)
            print("DEBUG: Capture handled successfully")
            return True

        except Exception as e:
            print(f"[ERROR] bot_handle_capture_move failed: {e}")
            self.physical_move_error = f"Capture error: {e}"
            return False

    def bot_execute_castling_move(self, move, board_before, coord_map, sub_coord_map):
        """
        Execute castling move (king + rook) with sub-coordinate approach paths.
        Assumes castling has already been detected.
        Returns: True on success, False on failure
        """
        print("DEBUG: Executing castling...")

        try:
            # Compute rook squares
            rank = chess.square_rank(move.from_square)
            file_diff = chess.square_file(move.to_square) - chess.square_file(
                move.from_square
            )

            if file_diff > 0:  # Kingside
                rook_from_sq = chess.square(7, rank)
                rook_to_sq = chess.square(chess.square_file(move.to_square) - 1, rank)
                print("DEBUG: Kingside castling")
            else:  # Queenside
                rook_from_sq = chess.square(0, rank)
                rook_to_sq = chess.square(chess.square_file(move.to_square) + 1, rank)
                print("DEBUG: Queenside castling")

            # Get king angles
            try:
                king_from_angles = coord_map[move.from_square]
                king_to_angles = coord_map[move.to_square]
            except (KeyError, IndexError) as e:
                print(f"[ERROR] Missing king square in coord_map: {e}")
                self.physical_move_error = "Castling king angles missing"
                return False

            # Get king sub-angles
            sub_kf = None
            sub_kt = None
            if sub_coord_map is not None:
                try:
                    sub_kf = sub_coord_map[move.from_square]
                except (KeyError, IndexError, TypeError):
                    pass
                try:
                    sub_kt = sub_coord_map[move.to_square]
                except (KeyError, IndexError, TypeError):
                    pass

            # Move king first
            print(f"Castling: Moving king {move.from_square} -> {move.to_square}")
            if not self.bot_safe_move_piece(
                king_from_angles, king_to_angles, sub_kf, sub_kt
            ):
                print("[ERROR] King move failed in castling")
                self.physical_move_error = "Castling king move failed"
                return False

            time.sleep(0.20)

            # Get rook angles
            try:
                rook_from_angles = coord_map[rook_from_sq]
                rook_to_angles = coord_map[rook_to_sq]
            except (KeyError, IndexError) as e:
                print(f"[ERROR] Missing rook square in coord_map: {e}")
                self.physical_move_error = "Castling rook angles missing (partial)"
                return False

            # Get rook sub-angles
            sub_rf = None
            sub_rt = None
            if sub_coord_map is not None:
                try:
                    sub_rf = sub_coord_map[rook_from_sq]
                except (KeyError, IndexError, TypeError):
                    pass
                try:
                    sub_rt = sub_coord_map[rook_to_sq]
                except (KeyError, IndexError, TypeError):
                    pass

            # Move rook
            print(f"Castling: Moving rook {rook_from_sq} -> {rook_to_sq}")
            if not self.bot_safe_move_piece(
                rook_from_angles, rook_to_angles, sub_rf, sub_rt
            ):
                print("[ERROR] Rook move failed in castling")
                self.physical_move_error = "Castling rook move failed (partial)"
                return False

            print("DEBUG: Castling executed successfully")
            return True

        except Exception as e:
            print(f"[ERROR] bot_execute_castling_move failed: {e}")
            self.physical_move_error = f"Castling error: {e}"
            return False

    def bot_handle_promotion_move(self, move, to_angles, sub_to_angles, board_before):
        """
        Handle pawn promotion - swap pawn token with promoted piece.
        All positions are raw theta angles [t1,t2,t3,t4].
        Supports both single-position and per-color reserve positions.
        """
        promo_type = getattr(move, "promotion", None)
        if not promo_type:
            return True  # Not a promotion

        print(f"[PROMO] Handling promotion to {promo_type}")

        try:
            # Get reserve map
            reserve_map = getattr(self, "PROMOTION_RESERVE_POS", None)
            if not isinstance(reserve_map, dict):
                print("[ERROR] PROMOTION_RESERVE_POS not configured")
                self.physical_move_error = "Promotion reserve not configured"
                return False

            reserve = reserve_map.get(promo_type)
            if not reserve:
                print(f"[ERROR] No reserve position for promotion type {promo_type}")
                self.physical_move_error = f"No reserve for {promo_type}"
                return False

            # Determine pawn color
            pawn_color = chess.WHITE  # Default
            if board_before is not None:
                piece = board_before.piece_at(move.from_square)
                if piece is not None:
                    pawn_color = piece.color
                else:
                    pawn_color = chess.WHITE if (not self.player_color) else chess.BLACK
            else:
                pawn_color = chess.WHITE if (not self.player_color) else chess.BLACK

            # ── Chọn angles từ reserve ────────────────────────────────────
            # reserve là 1 vị trí đơn [t1,t2,t3,t4]:
            #   dùng trực tiếp
            # reserve là list of positions [[t1..4_white], [t1..4_black]]:
            #   chọn theo màu (index 0=white, 1=black)
            chosen_angles = None

            if (
                isinstance(reserve, (list, tuple))
                and len(reserve) == 4
                and isinstance(reserve[0], (int, float))
            ):
                # Single position: [t1, t2, t3, t4]
                chosen_angles = reserve
            elif isinstance(reserve, (list, tuple)) and len(reserve) > 0:
                # List of positions: [[t1..4], [t1..4], ...]
                idx = 0 if pawn_color == chess.WHITE else 1
                chosen_angles = reserve[idx] if idx < len(reserve) else reserve[0]
            else:
                print(f"[ERROR] Unexpected reserve type: {type(reserve)}")
                self.physical_move_error = f"Invalid reserve type: {type(reserve)}"
                return False

            if not chosen_angles:
                print("[ERROR] Could not select promotion angles")
                self.physical_move_error = "No promotion angles selected"
                return False

            sub_reserve_map = getattr(self, "PROMOTION_RESERVE_SUB_POS", {})
            chosen_sub_angles = sub_reserve_map.get(promo_type)

            # ── Thực hiện swap ────────────────────────────────────────────
            # Bước 1: Gỡ tốt ra khỏi ô đích → OFFBOARD
            print(f"[PROMO] Removing pawn token from destination to OFFBOARD")
            if not self.bot_safe_move_piece(
                to_angles, OFFBOARD_POSITION, sub_to_angles, SUB_OFFBOARD_POSITION
            ):
                print("[ERROR] Failed to remove pawn in promotion")
                self.physical_move_error = "Promotion pawn removal failed"
                return False

            time.sleep(0.12)

            # Bước 2: Đặt quân phong cấp từ reserve → ô đích
            print(f"[PROMO] Placing promoted piece from reserve to destination")
            if not self.bot_safe_move_piece(
                chosen_angles, to_angles, chosen_sub_angles, sub_to_angles
            ):
                print("[ERROR] Failed to place promoted piece")
                self.physical_move_error = "Promotion piece placement failed (partial)"
                return False

            print("[PROMO] Promotion completed successfully")
            return True

        except Exception as e:
            print(f"[ERROR] bot_handle_promotion_move failed: {e}")
            self.physical_move_error = f"Promotion error: {e}"
            return False

    # ============================================================================
    # MAIN HANDLER (replace existing handle_bot_move in Game class)
    # ============================================================================

    def handle_bot_move(self):
        """
        Main handler for bot physical move execution.
        Uses helper methods for capture, castling, promotion.
        Proper error handling with cleanup on success/failure.
        """

        """
        Fixed version of handle_bot_move and helpers
        Fixes:
        1. Castling duplicate move bug
        2. Lock scope optimization
        3. Detection/Execution separation
        4. Fallback logic safety
        5. Error handling consistency
        """

        print("\n" + "=" * 60)
        print("BOT PHYSICAL MOVE HANDLER - START")
        print("=" * 60)

        # ====== FREEZE PERCEPTION ======
        if self.camera_mode:
            if hasattr(self, "freeze_perception_for_robot"):
                self.freeze_perception_for_robot()

        # ========================================================================
        # PHASE 1: Validation under lock (minimal scope)
        # ========================================================================

        with self.physical_move_lock:
            # Check and clear bot_move_complete flag
            with self.bot_move_lock:
                if not getattr(self, "bot_move_complete", False):
                    print("DEBUG: bot_move_complete not set - nothing to do")
                    return
                self.bot_move_complete = False
                print("DEBUG: bot_move_complete cleared")

            # Check waiting_for_physical_move flag
            if not getattr(self, "waiting_for_physical_move", False):
                print("DEBUG: waiting_for_physical_move not set - exit")
                return

            # Get move data
            move = getattr(self, "completed_move", None)
            board_before = getattr(self, "board_status_before_move", None)

            if move is None:
                print("[ERROR] No completed_move present")
                self.waiting_for_physical_move = False
                return

            # Get coordinate mapping (raw theta angles)
            coord_map = (
                white_coordinates
                if self.player_color != chess.WHITE
                else black_coordinates
            )

            sub_coord_map = (
                sub_white_coordinates
                if self.player_color != chess.WHITE
                else sub_black_coordinates
            )

            # Get fallback angles
            fallback_from = getattr(self, "bot_from_square_angles", None)
            fallback_to = getattr(self, "bot_to_square_angles", None)

            # Serial port quick check (fail-fast)
            try:
                ds = globals().get("data_serial")
                if ds is not None and not getattr(ds, "is_open", False):
                    print("[ERROR] Serial port exists but closed - abort")
                    self.physical_move_error = "Serial port closed"
                    self.waiting_for_physical_move = False
                    return
            except Exception as e:
                print(f"[WARN] Serial check error: {e}")

            print(f"Executing move: {move}")
            print(f"Board before available: {board_before is not None}")
            print(f"Was capture: {getattr(self, 'was_capture', False)}")

        # Lock released here - physical operations don't need lock

        # ========================================================================
        # PHASE 2: Physical move execution (NO LOCK HELD)
        # ========================================================================

        success = False

        try:
            # --- Step 1: Handle capture if any ---
            if not self.bot_handle_capture_move(
                move, board_before, coord_map, sub_coord_map, fallback_to
            ):
                raise RuntimeError("Capture handling failed")

            # --- Step 2: Check if castling ---
            is_castling = self.bot_is_castling_move(move, board_before)

            if is_castling:
                # Execute castling (king + rook) with sub-coordinates
                print("DEBUG: Move is castling - executing castling logic")
                if not self.bot_execute_castling_move(
                    move, board_before, coord_map, sub_coord_map
                ):
                    raise RuntimeError("Castling execution failed")

            else:
                # --- Step 3: Normal move (NOT castling) ---

                # Get angles with fallback
                from_angles = fallback_from
                to_angles = fallback_to
                sub_from_angles = None
                sub_to_angles = None

                try:
                    from_angles = coord_map[move.from_square]
                    to_angles = coord_map[move.to_square]
                except (KeyError, IndexError):
                    print("[WARN] Using fallback angles")

                try:
                    sub_from_angles = sub_coord_map[move.from_square]
                    sub_to_angles = sub_coord_map[move.to_square]
                except (KeyError, IndexError, TypeError):
                    pass

                if not from_angles or not to_angles:
                    raise RuntimeError("Missing angle mapping for move")

                # Execute normal move with sub-coordinate approach path
                # Flow: sub_A → A (grip) → sub_A → sub_B → B (release) → sub_B
                print(
                    f"DEBUG: Normal move - executing {move.from_square} -> {move.to_square}"
                )
                if not self.bot_safe_move_piece(
                    from_angles, to_angles, sub_from_angles, sub_to_angles
                ):
                    raise RuntimeError("Failed to move piece physically")

                time.sleep(0.12)

                # --- Step 4: Handle promotion if any ---
                if not self.bot_handle_promotion_move(
                    move, to_angles, sub_to_angles, board_before
                ):
                    raise RuntimeError("Promotion handling failed")

            # --- Step 5: Return to home position ---
            print("DEBUG: Returning arm to home position")
            try:
                move_arm(WAIT_POSITION)
                gripper_gripped()
                time.sleep(0.1)
                print("DEBUG: Home position reached")
            except Exception as e:
                print(f"[WARN] Return home failed: {e}")
                self.bot_emergency_home()

            # All steps completed successfully
            success = True
            print("[SUCCESS] Bot physical move completed")

        except Exception as e:
            print(f"[ERROR] Bot move execution failed: {e}")
            traceback.print_exc()

            # Emergency recovery
            print("[RECOVERY] Attempting emergency home...")
            self.bot_emergency_home()

            # Store error for main loop
            self.physical_move_error = str(e)

        # ========================================================================
        # PHASE 3: Cleanup (re-acquire lock for state changes)
        # ========================================================================

        with self.physical_move_lock:
            if success:
                # Success cleanup
                print("[CLEANUP] Success cleanup - clearing move data")
                self.completed_move = None
                self.was_capture = False
                self.board_status_before_move = None
                self.physical_move_error = None

                # Add increment time for bot
                if not getattr(self, "game_over", False):
                    try:
                        bot_color = (
                            chess.WHITE
                            if self.player_color == chess.BLACK
                            else chess.BLACK
                        )
                        self.add_increment_time(bot_color)
                        print("[CLEANUP] Increment time added for bot")
                    except Exception as e:
                        print(f"[WARN] Failed to add increment: {e}")

                # ============ UNFREEZE + VERIFY BOT MOVE ============
                if self.camera_mode and self.enhanced_perception:
                    # Single wait for arm to settle
                    time.sleep(0.8)

                    # Unfreeze perception and start bot move verification
                    # The state machine will transition to VERIFYING_BOT_MOVE
                    # and auto-recover to SYNCED when board matches
                    self.unfreeze_perception_after_robot(bot_move=move)

                    # Start waiting for player's next move
                    if self.board.turn == self.player_color:
                        self.waiting_for_camera_move = True
                        self.camera_detection_attempts = 0
                        print(
                            "📷 Bot move being verified. Waiting for player's move..."
                        )
                # ============ END ============

                # Release waiting flag - allow player input
                self.waiting_for_physical_move = False
                print("[CLEANUP] Player input now allowed")

            else:
                # Failure cleanup
                print("[CLEANUP] Failure cleanup - keeping move data for diagnosis")

                # Keep completed_move for potential retry/analysis
                # Don't add increment time
                # Release waiting flag to prevent deadlock
                self.waiting_for_physical_move = False
                print("[CLEANUP] Physical move failed, flag released")

        print("=" * 60)
        print("BOT PHYSICAL MOVE HANDLER - END")
        print("=" * 60 + "\n")

    def update_game_state(self):
        """Checks for game over conditions with increment-aware timeout handling"""

        # Preserve game over state once set (prevents increment after timeout)
        if self.game_over:
            return

        # Check checkmate/stalemate first (these end game immediately)
        if self.board.is_checkmate() or self.board.is_stalemate():
            self.game_over = True
            return

        # Check timeout conditions - CRITICAL for increment logic
        if self.player_timer <= 0:
            self.game_over = True
            self.game_over_message = "Time out! Chess Bot wins!"

            # Force proper display and prevent further increments
            self.TIMER_PLAYER_DISPLAY = "0:00:00"
            print("DEBUG: Player timeout - Bot wins! No more increments allowed.")
            return

        if self.bot_timer <= 0:
            self.game_over = True
            self.game_over_message = "Time out! Player wins!"

            # Force proper display and prevent further increments
            self.TIMER_BOT_DISPLAY = "0:00:00"
            print("DEBUG: Bot timeout - Player wins! No more increments allowed.")
            return

    def get_evaluation(self):
        """Get the board evaluation from Stockfish (full strength, matches best move recommendation)."""
        try:
            info = self.engine_hint.analyse(self.board, chess.engine.Limit(time=0.1))
            score = info["score"].white()
            if score.is_mate():
                return score.mate()
            return score.cp / 100.0
        except Exception:
            return 0.0

    def draw_evaluation_bar(self, screen):
        """Draw a vertical evaluation bar on the left or right of the board, with orientation matching the player's color. Also draw row labels 1-8 on the left of the board."""
        bar_width = 30
        bar_height = SCREEN_HEIGHT - 70  # Reduce height to fit number inside
        bar_x = 30  # Right side, shifted 15px more
        bar_y = BOARD_Y_OFFSET + 40  # Lower to fit number above
        # Use frozen evaluation (last_eval_score)
        eval_score = self.last_eval_score
        max_display = 10
        # Always fill the player's side (bottom) more when the player has a better position
        if isinstance(eval_score, float):
            eval_score = max(min(eval_score, max_display), -max_display)
            white_ratio = (eval_score + max_display) / (2 * max_display)
            if self.flipped:
                # Player is black (bottom): negative eval (black advantage) fills bottom, positive eval (white advantage) fills top
                eval_normalized = white_ratio
            else:
                # Player is white (bottom): positive eval (white advantage) fills bottom, negative eval (black advantage) fills top
                eval_normalized = 1.0 - white_ratio

        elif isinstance(eval_score, int):  # Mate
            if eval_score > 0:
                # White mates
                eval_normalized = 0.0 if not self.flipped else 1.0
            else:
                # Black mates
                eval_normalized = 1.0 if not self.flipped else 0.0
        else:
            eval_normalized = 0.5
        # Fill the entire area to the side of the board with light green
        pygame.draw.rect(screen, LIGHT_GREEN, (0, 0, 90, SCREEN_HEIGHT + 140))
        # Draw bar background (light green, slightly larger than bar)
        pygame.draw.rect(
            screen, LIGHT_GREEN, (bar_x - 2, bar_y - 32, bar_width + 4, bar_height + 44)
        )
        # Draw bar border
        pygame.draw.rect(
            screen, (0, 0, 0), (bar_x - 2, bar_y - 2, bar_width + 4, bar_height + 4), 2
        )
        # Calculate split point: top is black, bottom is white (or flipped for black)
        split_y = bar_y + int(bar_height * eval_normalized)

        if not self.flipped:
            # Top (black)
            pygame.draw.rect(
                screen, (0, 0, 0), (bar_x, bar_y, bar_width, split_y - bar_y)
            )
            # Bottom (white)
            pygame.draw.rect(
                screen,
                (255, 255, 255),
                (bar_x, split_y, bar_width, bar_y + bar_height - split_y),
            )
        else:
            # Top (white)
            pygame.draw.rect(
                screen, (255, 255, 255), (bar_x, bar_y, bar_width, split_y - bar_y)
            )
            # Bottom (black)
            pygame.draw.rect(
                screen,
                (0, 0, 0),
                (bar_x, split_y, bar_width, bar_y + bar_height - split_y),
            )
        # Draw evaluation text above the bar (black favor is negative, white favor is positive)
        font = pygame.font.Font(f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 20)
        # Số hiển thị luôn theo góc nhìn player: dương = player đang lợi
        display_score = eval_score if not self.flipped else -eval_score
        if isinstance(eval_score, float):
            eval_text = f"{display_score:+.2f}"
        else:
            # Always show mate as positive: M8, M3, etc. for both sides
            eval_text = (
                f"M{abs(display_score)}"
                if display_score > 0
                else f"-M{abs(display_score)}"
            )
        # Draw a filled rect behind the text for visibility
        text_surface = font.render(eval_text, True, (0, 0, 0))
        text_rect = text_surface.get_rect(center=(bar_x + bar_width / 2, bar_y - 22))
        pygame.draw.rect(
            screen,
            LIGHT_GREEN,
            (
                text_rect.left - 4,
                text_rect.top - 2,
                text_rect.width + 8,
                text_rect.height + 4,
            ),
        )
        screen.blit(text_surface, text_rect)

    def draw(self, screen):
        """Draws the board, pieces, evaluation bar (left), best move (top right), ELO, and game over messages."""
        # Shift board drawing to the right by LEFT_BORDER
        # Draw board with vertical offset
        self.draw_board(screen, offset_x=LEFT_BORDER, offset_y=BOARD_Y_OFFSET)

        # Draw border with same offset
        self.draw_board_border(screen, offset_x=LEFT_BORDER, offset_y=BOARD_Y_OFFSET)

        # Draw evaluation bar on the left side
        self.draw_evaluation_bar(screen)

        # Show recovery overlay when board needs attention
        if (
            self.camera_mode
            and self.enhanced_perception
            and self.enhanced_perception.is_recovering()
        ):

            overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
            overlay.fill((255, 255, 200, 40))  # Light yellow tint
            screen.blit(overlay, (LEFT_BORDER, BOARD_Y_OFFSET))

            # Optional: draw text
            font = pygame.font.SysFont("Arial", 20)
            status = self.enhanced_perception.state_machine.current_state.name
            text = font.render(f"🔄 {status}", True, (200, 150, 0))
            screen.blit(text, (LEFT_BORDER + 10, BOARD_Y_OFFSET + 10))

        # Top of the extended right border
        right_x = LEFT_BORDER + SCREEN_WIDTH + RIGHT_BORDER // 2

        # Draw "New Game" button under the best move display
        button_width, button_height = 140, 40
        button_x = right_x - button_width // 2
        new_game_button_y = 114

        def new_game_action():
            self.reset()

        draw_button(
            screen,
            "New Game",
            button_x,
            new_game_button_y,
            button_width,
            button_height,
            (255, 255, 255),
            (200, 200, 200),
            (0, 0),
            new_game_action,
        )

        # Draw "Home" button under the New Game button
        home_button_y = new_game_button_y + 50

        def home_chess_action():
            self.home_requested = True

        draw_button(
            screen,
            "Home",
            button_x,
            home_button_y,
            button_width,
            button_height,
            (255, 255, 255),
            (200, 200, 200),
            (0, 0),
            home_chess_action,
        )

        # Draw "Quit" button under Home button
        quit_button_y = home_button_y + 50

        def quit_action():
            self.quit_requested = True

        draw_button(
            screen,
            "Quit",
            button_x,
            quit_button_y,
            button_width,
            button_height,
            (255, 255, 255),
            (200, 200, 200),
            (0, 0),
            quit_action,
        )
        # Draw column labels A-H under the board, flipped for black
        # Column labels (A-H) with proper spacing
        col_font = pygame.font.Font(f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 22)

        if self.flipped:
            col_labels = [chr(ord("H") - i) for i in range(BOARD_SIZE)]
        else:
            col_labels = [chr(ord("A") + i) for i in range(BOARD_SIZE)]

        for col in range(BOARD_SIZE):
            label = col_labels[col]
            label_surface = col_font.render(label, True, (0, 0, 0))
            label_x = LEFT_BORDER + col * SQUARE_SIZE + SQUARE_SIZE // 2
            # NEW: Position below board with equal spacing (16px from board bottom)
            label_y = BOARD_Y_OFFSET + SCREEN_HEIGHT + LABEL_SPACING_EDGE
            label_rect = label_surface.get_rect(center=(label_x, label_y))

            # Background fill (light green) behind the letter
            pygame.draw.rect(
                screen,
                LIGHT_GREEN,
                (
                    label_rect.left - 4,
                    label_rect.top - 2,
                    label_rect.width + 8,
                    label_rect.height + 4,
                ),
            )
            screen.blit(label_surface, label_rect)

        # Draw row labels on the left of the board, flipped for black
        # Row labels (1-8) with proper spacing
        row_font = pygame.font.Font(f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 22)

        if self.flipped:
            row_labels = [str(i + 1) for i in range(BOARD_SIZE)]
        else:
            row_labels = [str(BOARD_SIZE - i) for i in range(BOARD_SIZE)]

        for row in range(BOARD_SIZE):
            label = row_labels[row]
            label_surface = row_font.render(label, True, (0, 0, 0))
            # NEW: Position left of board with equal spacing (16px from board left)
            label_x = LEFT_BORDER - LABEL_SPACING_EDGE
            label_y = BOARD_Y_OFFSET + row * SQUARE_SIZE + SQUARE_SIZE // 2
            label_rect = label_surface.get_rect(center=(label_x, label_y))

            # Background
            pygame.draw.rect(
                screen,
                LIGHT_GREEN,
                (
                    label_rect.left - 4,
                    label_rect.top - 2,
                    label_rect.width + 8,
                    label_rect.height + 4,
                ),
            )
            screen.blit(label_surface, label_rect)

        # Draw ELO with border and border_radius
        elo_font = pygame.font.Font(f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 25)
        elo_text = f"ELO : {self.target_elo}"
        text_surface = elo_font.render(elo_text, True, (0, 0, 0))
        # NEW: Move down more (was +60, now +80)
        elo_y = (
            BOARD_Y_OFFSET + SCREEN_HEIGHT + LABEL_SPACING_EDGE + 53
        )  # Below column labels
        text_rect = text_surface.get_rect(
            center=(LEFT_BORDER + SCREEN_WIDTH // 2, elo_y)
        )

        # ELO background with border
        padding = 12
        elo_bg_rect = (
            text_rect.left - padding,
            text_rect.top - 6,
            text_rect.width + padding * 2,
            text_rect.height + 12,
        )

        # Background fill (white)
        pygame.draw.rect(screen, (255, 255, 255), elo_bg_rect, border_radius=7)
        # Border (black)
        pygame.draw.rect(screen, (0, 0, 0), elo_bg_rect, 3, border_radius=7)

        screen.blit(text_surface, text_rect)

        # Draw timer UI
        self.draw_timer_ui(screen)

        # Draw play mode indicator
        if self.camera_mode:
            self.draw_play_mode_indicator(screen, "CAMERA MODE")
        else:
            self.draw_play_mode_indicator(screen, "APP MODE")

        # Draw move history panel
        self.draw_move_history_panel(screen)

        # Draw Best Move panel
        self.draw_best_move_panel(screen)

        # Draw bot status (positioned at bottom left)
        self.draw_bot_status(screen)

        if self.selected_square:
            self.highlight_moves(screen, offset_x=LEFT_BORDER, offset_y=BOARD_Y_OFFSET)

        if self.game_over:
            self.draw_game_over(screen, offset_x=LEFT_BORDER, offset_y=BOARD_Y_OFFSET)

    def draw_board(self, screen, offset_x=0, offset_y=0):
        """Draws the chessboard with optional horizontal offset and highlights the last move. Handles board orientation."""
        # Draw board squares
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                # Flip for black orientation
                draw_col = col
                draw_row = row
                if self.flipped:
                    draw_col = 7 - col
                    draw_row = 7 - row
                color = LIGHT_SQUARE if (draw_row + draw_col) % 2 == 0 else DARK_SQUARE
                pygame.draw.rect(
                    screen,
                    color,
                    (
                        offset_x + col * SQUARE_SIZE,
                        offset_y + row * SQUARE_SIZE,
                        SQUARE_SIZE,
                        SQUARE_SIZE,
                    ),
                )

        # Highlight last move squares (drawn above the board, below the pieces)
        if self.last_move is not None:
            from_sq = self.last_move.from_square
            to_sq = self.last_move.to_square
            from_col = chess.square_file(from_sq)
            from_row = 7 - chess.square_rank(from_sq)
            to_col = chess.square_file(to_sq)
            to_row = 7 - chess.square_rank(to_sq)
            if self.flipped:
                from_col = 7 - from_col
                from_row = 7 - from_row
                to_col = 7 - to_col
                to_row = 7 - to_row
            pygame.draw.rect(
                screen,
                self.LAST_MOVE_COLOR,
                (
                    offset_x + from_col * SQUARE_SIZE,
                    offset_y + from_row * SQUARE_SIZE,
                    SQUARE_SIZE,
                    SQUARE_SIZE,
                ),
            )
            pygame.draw.rect(
                screen,
                self.LAST_MOVE_COLOR,
                (
                    offset_x + to_col * SQUARE_SIZE,
                    offset_y + to_row * SQUARE_SIZE,
                    SQUARE_SIZE,
                    SQUARE_SIZE,
                ),
            )

        # Draw selected square highlight and pieces
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                draw_col = col
                draw_row = row
                if self.flipped:
                    draw_col = 7 - col
                    draw_row = 7 - row
                # Highlight selected square
                if (
                    self.selected_square is not None
                    and (col, row) == self.selected_square
                ):
                    pygame.draw.rect(
                        screen,
                        SELECTED_SQUARE_COLOR,
                        (
                            offset_x + col * SQUARE_SIZE,
                            offset_y + row * SQUARE_SIZE,
                            SQUARE_SIZE,
                            SQUARE_SIZE,
                        ),
                        5,
                    )
                # else:
                #     print(
                #         "Draw::self.selected_square: ",
                #         self.selected_square,
                #         " - (col, row): ",
                #         (col, row),
                #     )

                # Draw pieces
                piece = str(self.board.piece_at(chess.square(draw_col, 7 - draw_row)))
                # print("Draw::piece: ", piece)
                if piece != "None":
                    image = PIECE_IMAGES[piece]
                    screen.blit(
                        image,
                        (
                            offset_x + col * SQUARE_SIZE + 6,
                            offset_y + row * SQUARE_SIZE + 6,
                        ),  # ADD: offset_y
                    )

    def draw_board_border(self, screen, offset_x=0, offset_y=0):
        """Draw black border around the chess board"""
        border_thickness = 4

        # Calculate board boundaries
        board_x = offset_x
        board_y = offset_y
        board_width = SCREEN_WIDTH
        board_height = SCREEN_HEIGHT

        # Draw border rectangle (no border_radius as requested)
        border_rect = (
            board_x - border_thickness,
            board_y - border_thickness,
            board_width + 2 * border_thickness,
            board_height + 2 * border_thickness,
        )

        pygame.draw.rect(screen, (20, 20, 20), border_rect, border_thickness)

    def highlight_moves(self, screen, offset_x=0, offset_y=0):
        """Highlights legal moves for the selected piece with optional horizontal offset and orientation."""
        if self.selected_square:
            if self.checking_first_choice == 0:
                possible_moves = self.get_possible_moves()
                # print("\nHighlight::possible_moves: ", possible_moves)
                for move in possible_moves:
                    col, row = chess.square_file(move.to_square), 7 - chess.square_rank(
                        move.to_square
                    )
                    # Convert to UI coordinates for display
                    ui_col = 7 - col if self.flipped else col
                    ui_row = 7 - row if self.flipped else row
                    # print("Highlight::move: ", move)
                    # print("Highlight::move.from_square: ", move.from_square)
                    # print("Highlight::move.to_square: ", move.to_square)
                    # print(
                    #     "chess.square_file(move.to_square) : ",
                    #     chess.square_file(move.to_square),
                    # )
                    # print(
                    #     "chess.square_rank(move.to_square) : ",
                    #     chess.square_rank(move.to_square),
                    # )
                    # print("Highlight::col, row: ", (ui_col, ui_row), "\n")
                    pygame.draw.circle(
                        screen,
                        (0, 255, 0),
                        (
                            offset_x + ui_col * SQUARE_SIZE + SQUARE_SIZE // 2,
                            offset_y + ui_row * SQUARE_SIZE + SQUARE_SIZE // 2,
                        ),
                        SQUARE_SIZE // 4,
                    )
            self.checking_first_choice = (
                0  # set 1 to Disable highlighting after the first use
            )

    def get_possible_moves(self):
        """Returns a list of legal moves for the selected piece, respecting orientation."""
        if self.selected_square:
            self.store_legal_move = []
            ui_col, ui_row = self.selected_square
            board_col = 7 - ui_col if self.flipped else ui_col
            board_row = 7 - ui_row if self.flipped else ui_row
            # print("get_possible_moves::selected_square: ", (board_col, board_row))
            square = chess.square(board_col, 7 - board_row)
            piece = self.board.piece_at(square)
            if piece is not None:
                legal_moves = self.board.legal_moves
                # print("get_possible_moves::piece: ", piece)
                # print("get_possible_moves::square: ", square)
                # print("get_possible_moves::legal_moves: ", legal_moves)
                for move in legal_moves:
                    if move.from_square == square:
                        # print("get_possible_moves::valid move: ", move)
                        self.store_legal_move.append(move)
                    # else:
                    # print("get_possible_moves::invalid move: ", move)
                # Return all legal moves for the selected piece
                return self.store_legal_move
                # return [move for move in legal_moves if move.from_square == square]
        return []

    def draw_game_over(self, screen, offset_x=0, offset_y=0):
        """Draws a semi-transparent overlay with the game over message and a restart button, with optional horizontal offset."""

        # Create a semi-transparent surface to overlay on the board
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((200, 200, 200, 128))  # Fill with gray, half transparent

        font = pygame.font.Font(f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 25)
        if self.game_over_message is not None:
            text = self.game_over_message
        elif self.board.is_checkmate():
            if self.board.turn == chess.BLACK:
                text = f"Checkmate! White wins!"
                print(
                    "Game Over: BLACK turn is [",
                    self.board.turn,
                    "]",
                    " -  BLACK is checkmated and Can't move anymore!",
                )
            else:
                text = f"Checkmate! Black wins!"
                print(
                    "Game Over: WHITE turn is [",
                    self.board.turn,
                    "]",
                    " -  WHITE is checkmated and Can't move anymore!",
                )
        elif self.board.is_stalemate():
            text = "Draw by Stalemate!"
        else:
            text = "Game Over"

        text_surface = font.render(text, True, (0, 0, 0))
        text_rect = text_surface.get_rect(
            center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 50)
        )
        overlay.blit(text_surface, text_rect)

        # Draw the Restart button on the overlay
        draw_button(
            overlay,
            "Restart",
            SCREEN_WIDTH // 2 - 50,
            SCREEN_HEIGHT // 2 + 50,
            100,
            50,
            (255, 255, 255),
            (200, 200, 200),
            (offset_x, offset_y),
            self.reset,
        )

        # Blit (draw) the overlay onto the screen
        screen.blit(overlay, (offset_x, offset_y))

    def update_timers(self, timer):
        """Update the bot and player timers based on whose turn it is."""
        # make sure timer doesn't go below zero
        if timer < 0:
            timer = 0

        second = timer % 60
        minute = (timer // 60) % 60
        hour = (timer // 3600) % 24
        # print(f"{hour:01}:{minute:02}:{second:02}")
        return f"{hour:01}:{minute:02}:{second:02}"

    def draw_timer_ui(self, screen):
        """Draw timer UI with custom colored backgrounds based on active timer"""

        # Define colors
        default_color = (200, 80, 80)  # Your pinkish-red color
        active_color = (30, 200, 30)  # Green when timer is active
        frozen_color = (128, 128, 128)  # Gray when frozen
        timeout_color = (255, 0, 0)  # Red when timed out

        # Determine colors based on state
        if self.game_over:
            # Check which timer caused timeout
            if hasattr(self, "game_over_message") and self.game_over_message:
                if "Chess Bot wins" in self.game_over_message:
                    # Player timed out
                    bot_bg_color = frozen_color
                    player_bg_color = timeout_color  # Red for timeout
                elif "Player wins" in self.game_over_message:
                    # Bot timed out
                    bot_bg_color = timeout_color  # Red for timeout
                    player_bg_color = frozen_color
                else:
                    # Other game over (checkmate, etc)
                    bot_bg_color = frozen_color
                    player_bg_color = frozen_color
            else:
                bot_bg_color = frozen_color
                player_bg_color = frozen_color
        else:
            # Determine which timer is currently active
            # Bot timer active when: bot thinking, moving, or bot's turn
            bot_timer_active = (
                getattr(self, "bot_thinking", False)
                or getattr(self, "waiting_for_physical_move", False)
                or (
                    self.board.turn != self.player_color
                    and not getattr(self, "waiting_for_physical_move", False)
                )
            )

            # Player timer active when player's turn and no bot operations
            player_timer_active = (
                self.board.turn == self.player_color
                and not getattr(self, "bot_thinking", False)
                and not getattr(self, "waiting_for_physical_move", False)
            )

            # Timer colors
            bot_bg_color = active_color if bot_timer_active else default_color
            player_bg_color = active_color if player_timer_active else default_color

        # Timer dimensions (same as original backdrop)
        timer_width = 170
        timer_height = 80

        # === BOT TIMER ===
        bot_center_x = LEFT_BORDER + SCREEN_WIDTH / 2 + 370
        bot_center_y = SCREEN_HEIGHT / 2 + 50

        # Draw bot timer background rectangle
        bot_rect = (
            bot_center_x - timer_width // 2,
            bot_center_y - timer_height // 2,
            timer_width,
            timer_height,
        )
        pygame.draw.rect(screen, bot_bg_color, bot_rect, border_radius=10)
        pygame.draw.rect(
            screen, (0, 0, 0), bot_rect, 3, border_radius=10
        )  # Black border

        # Bot timer text
        try:
            font_text = pygame.font.Font(
                f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 20
            )
            font_display = pygame.font.Font(
                f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 23
            )
        except:
            font_text = pygame.font.Font(None, 20)
            font_display = pygame.font.Font(None, 23)

        timer_bot_text = font_text.render("Bot Timer", True, (0, 0, 0))  # Black text
        timer_bot_text_rect = timer_bot_text.get_rect(
            center=(bot_center_x, bot_center_y - 20)
        )
        screen.blit(timer_bot_text, timer_bot_text_rect)

        timer_bot_display = font_display.render(self.TIMER_BOT_DISPLAY, True, (0, 0, 0))
        timer_bot_display_rect = timer_bot_display.get_rect(
            center=(bot_center_x, bot_center_y + 10)
        )
        screen.blit(timer_bot_display, timer_bot_display_rect)

        # === PLAYER TIMER ===
        player_center_x = LEFT_BORDER + SCREEN_WIDTH / 2 + 370
        player_center_y = SCREEN_HEIGHT / 2 + 140

        # Draw player timer background rectangle
        player_rect = (
            player_center_x - timer_width // 2,
            player_center_y - timer_height // 2,
            timer_width,
            timer_height,
        )
        pygame.draw.rect(screen, player_bg_color, player_rect, border_radius=10)
        pygame.draw.rect(
            screen, (0, 0, 0), player_rect, 3, border_radius=10
        )  # Black border

        # Player timer text
        timer_player_text = font_text.render("Player Timer", True, (0, 0, 0))
        timer_player_text_rect = timer_player_text.get_rect(
            center=(player_center_x, player_center_y - 20)
        )
        screen.blit(timer_player_text, timer_player_text_rect)

        timer_player_display = font_display.render(
            self.TIMER_PLAYER_DISPLAY, True, (0, 0, 0)
        )
        timer_player_display_rect = timer_player_display.get_rect(
            center=(player_center_x, player_center_y + 10)
        )
        screen.blit(timer_player_display, timer_player_display_rect)

    def add_increment_time(self, player_color):
        """Add increment time with comprehensive safety checks"""

        # CRITICAL SAFETY CHECKS
        # 1. Game must not be over
        if self.game_over:
            print("DEBUG: No increment - game is over")
            print("[INCREMENT] BLOCKED - Game over")
            return False

        # 2. Must have increment configured
        if not hasattr(self, "increment_time") or self.increment_time <= 0:
            print("[INCREMENT] BLOCKED - No increment configured")
            return False

        # 3. Player must not have timed out already
        if player_color == self.player_color:
            if self.player_timer <= 0:
                print(
                    "DEBUG: No increment - [INCREMENT] BLOCKED - player already timed out"
                )
                return False
        else:
            if self.bot_timer <= 0:
                print(
                    "DEBUG: No increment - [INCREMENT] BLOCKED - bot already timed out"
                )
                return False

        # 4. Don't add increment if game ending
        if self.board.is_checkmate() or self.board.is_stalemate():
            print("DEBUG: No increment - [INCREMENT] BLOCKED - game ending")
            return False

        # ALL CHECKS PASSED - Add increment
        if player_color == self.player_color:
            old_time = self.player_timer
            self.player_timer += self.increment_time
            self.TIMER_PLAYER_DISPLAY = self.update_timers(self.player_timer)
            print(
                f"DEBUG: Player increment: {old_time}s -> {self.player_timer}s (+{self.increment_time}s)"
            )
        else:
            old_time = self.bot_timer
            self.bot_timer += self.increment_time
            self.TIMER_BOT_DISPLAY = self.update_timers(self.bot_timer)
            print(
                f"DEBUG: Bot increment: {old_time}s -> {self.bot_timer}s (+{self.increment_time}s)"
            )

        return True

    def shutdown(self):
        """Properly shutdown all game resources"""
        print("Starting game shutdown...")

        # Stop timer events first
        self.timer_stopped = True  # signal timer to stop

        # Set stop flag first
        self.stop_requested = True  # signal threads to stop

        # Stop camera window
        if hasattr(self, "camera_window") and self.camera_window:
            try:
                self.camera_window.stop()
                print("✅ Camera window stopped")
            except:
                pass

        # Shutdown enhanced perception
        if hasattr(self, "enhanced_perception") and self.enhanced_perception:
            try:
                self.enhanced_perception = None
                self.perception_frozen = False
                print("✅ Enhanced perception shutdown")
            except:
                pass

        # Close camera window if exists
        if hasattr(self, "camera_window") and self.camera_window:
            try:
                self.camera_window.stop()
                print("✅ Camera window closed")
            except Exception as e:
                print(f"⚠️ Error closing camera window: {e}")

        # Close vision system if exists
        if hasattr(self, "vision_system") and self.vision_system:
            try:
                self.vision_system.shutdown()
                print("✅ Vision system shutdown")
            except Exception as e:
                print(f"⚠️ Error shutting down vision system: {e}")

        # Proper thread cleanup
        if hasattr(self, "physical_move_thread") and self.physical_move_thread:
            if self.physical_move_thread.is_alive():
                print("Waiting for physical move thread...")
                self.physical_move_thread.join(timeout=3.0)
                if self.physical_move_thread.is_alive():
                    print("Warning: Physical move thread still running")

        # Wait for AI thread with longer timeout
        if self.ai_move_thread and self.ai_move_thread.is_alive():
            print("Waiting for AI thread to finish...")
            self.ai_move_thread.join(timeout=3.0)  # Increased timeout
            if self.ai_move_thread.is_alive():
                print("Warning: AI thread still running after timeout")

        # Shutdown engines with proper error handling
        try:
            if hasattr(self, "engine_elo") and self.engine_elo:
                print("Shutting down engine_elo...")
                self.engine_elo.quit()
                self.engine_elo = None
        except Exception as e:
            print(f"Error shutting down engine_elo: {e}")

        try:
            if hasattr(self, "engine_hint") and self.engine_hint:
                print("Shutting down engine_hint...")
                self.engine_hint.quit()
                self.engine_hint = None
        except Exception as e:
            print(f"Error shutting down engine_hint: {e}")

        print("Game shutdown complete")

    def test(self):
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                piece = str(self.board.piece_at(chess.square(col, 7 - row)))
                print("(col, row): ", (col, row), " - piece: ", piece)
                if piece != "None":
                    image = PIECE_IMAGES[piece]
                    print("Draw::image: ", image, " of piece: ", piece)

    def print_board(self):
        """Prints the current board state to the console."""
        print(self.board)

    # Optional - Visual indicator
    def draw_bot_status(self, screen):
        """Show current game state - Bot thinking, moving, or Player turn"""

        # Position constants
        bottom_y = SCREEN_HEIGHT + 96
        left_x = 30

        # ===== CLEAR AREA FIRST (Key Fix) =====
        # Always clear area before drawing anything
        clear_left = left_x - 25  # Start before any text
        clear_top = bottom_y - 30  # Start above text area
        clear_width = 290  # Wide enough for longest possible text
        clear_height = 60  # Tall enough for text + padding

        clear_rect = (clear_left, clear_top, clear_width, clear_height)

        # Fill with chess game background color (light green)
        pygame.draw.rect(screen, (180, 238, 180), clear_rect)

        # Get current state using helper
        current_state = self.get_current_game_state()

        # Determine current state and styling
        if current_state == "BOT_THINKING":
            text = "Bot is thinking..."
            text_color = (255, 120, 0)  # Orange
            border_color = (255, 90, 0)  # Dark orange

        elif current_state == "BOT_MOVING":
            text = "Bot Moving Pieces..."
            text_color = (255, 0, 0)  # Red
            border_color = (200, 0, 0)  # Dark red

        elif current_state == "PLAYER_TURN":
            text = "Player Moving Turn..."
            text_color = (0, 150, 0)  # Dark green
            border_color = (0, 100, 0)  # Darker green

        elif current_state == "WAITING":
            text = "Please wait..."
            text_color = (100, 100, 100)  # Gray
            border_color = (60, 60, 60)  # Dark gray

        else:
            # No state to display - area already cleared above
            return

        # ===== DRAW STATUS BOX =====
        font = pygame.font.Font(f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 22)
        surface = font.render(text, True, text_color)
        rect = surface.get_rect(midleft=(left_x, bottom_y))

        # Background with colored border
        padding = 12
        bg_rect = (
            rect.left - padding,
            rect.top - 8,
            rect.width + padding * 2,
            rect.height + 16,
        )

        # White background
        pygame.draw.rect(screen, (255, 255, 255), bg_rect, border_radius=7)
        # Colored border
        pygame.draw.rect(screen, border_color, bg_rect, 3, border_radius=7)

        screen.blit(surface, rect)

    def update_cursor_feedback(self):
        """Update mouse cursor based on input state"""
        try:
            if self.is_player_input_allowed():
                pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND)  # Clickable
            else:
                pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_NO)  # Blocked
        except:
            pass  # Fallback if cursor APIs not available

    def draw_play_mode_indicator(self, screen, play_mode):
        """Draw indicator showing play mode, between ELO and move history panel."""
        indicator_font = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 18
        )

        status_text = play_mode
        border_color = (255, 100, 0) if self.camera_mode else (50, 100, 255)
        bg_color = (255, 160, 50) if self.camera_mode else (120, 150, 255)

        text_surface = indicator_font.render(status_text, True, (0, 0, 0))

        # Same Y as ELO
        elo_y = BOARD_Y_OFFSET + SCREEN_HEIGHT + LABEL_SPACING_EDGE + 53

        # X = midpoint between ELO center and history panel left edge
        elo_center_x = LEFT_BORDER + SCREEN_WIDTH // 2
        history_left_x = self.move_history_panel["x"]
        center_x = (elo_center_x + history_left_x) // 2 + 46

        text_rect = text_surface.get_rect(center=(center_x, elo_y))

        # Background with colored border
        padding = 12
        bg_rect = (
            text_rect.left - padding,
            text_rect.top - 8,
            text_rect.width + padding * 2,
            text_rect.height + 16,
        )
        pygame.draw.rect(screen, bg_color, bg_rect, border_radius=7)
        pygame.draw.rect(screen, border_color, bg_rect, 3, border_radius=7)

        screen.blit(text_surface, text_rect)

    def log_timer_state(self, action, player_color=None):
        """Debug logging for timer states and increment additions"""
        if hasattr(self, "increment_time") and self.increment_time > 0:
            player_str = (
                "Player"
                if player_color == self.player_color
                else "Bot" if player_color else "Unknown"
            )
            print(f"DEBUG TIMER: {action}")
            print(
                f"  - Player Timer: {self.player_timer}s ({self.TIMER_PLAYER_DISPLAY})"
            )
            print(f"  - Bot Timer: {self.bot_timer}s ({self.TIMER_BOT_DISPLAY})")
            print(f"  - Increment: {self.increment_time}s")
            print(f"  - Game Over: {self.game_over}")
            if player_color:
                print(f"  - Action for: {player_str}")


# ---------------------------------------- Helper Function -------------------------------------------- #

# ---------------------------------------- Arduino Serial Connect ---------------------------------------- #


def _try_open_serial(port_name, result):
    """Sub-thread: attempt serial.Serial() — may hang at OS level."""
    try:
        ser = serial.Serial(
            port=port_name,
            baudrate=9600,  # Phải giống Arduino
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            bytesize=serial.EIGHTBITS,
            timeout=2,  # Timeout 2 second
        )
        result["ser"] = ser
    except Exception as e:
        result["error"] = e


def threaded_arduino_connect(port_name, my_id):
    """
    Connect to Arduino with hard timeout + ID-based stale detection.
    Only writes to globals if ARDUINO_CONNECT_ID still matches my_id.
    """
    global data_serial, ARDUINO_CONNECT_STATUS, ARDUINO_CONNECT_ID

    # NOTE: ARDUINO_CONNECT_STATUS already set to "connecting" by caller

    ser = None
    try:
        # Close existing connection
        if data_serial is not None:
            try:
                if data_serial.is_open:
                    data_serial.close()
            except Exception:
                pass
            data_serial = None

        # ===== Stale check =====
        if ARDUINO_CONNECT_ID != my_id:
            print(f"   [ID {my_id}] Superseded, aborting")
            return

        # ===== HARD-TIMEOUT PORT OPEN =====
        result = {}
        open_thread = threading.Thread(
            target=_try_open_serial,
            args=(port_name, result),
            daemon=True,
        )
        open_thread.start()
        open_thread.join(timeout=5.0)

        # Stale check again (user may have started new attempt while we waited)
        if ARDUINO_CONNECT_ID != my_id:
            print(f"   [ID {my_id}] Superseded during open, aborting")
            # Try to close if it opened
            s = result.get("ser")
            if s:
                try:
                    s.close()
                except:
                    pass
            return

        if open_thread.is_alive():
            print(f"❌ Port {port_name} open TIMED OUT (OS hang)")
            if ARDUINO_CONNECT_ID == my_id:
                data_serial = None
                ARDUINO_CONNECT_STATUS = False
            return

        if "error" in result:
            print(f"❌ Serial error: {result['error']}")
            if ARDUINO_CONNECT_ID == my_id:
                data_serial = None
                ARDUINO_CONNECT_STATUS = False
            return

        ser = result.get("ser")
        if ser is None or not ser.is_open:
            print(f"❌ Port {port_name} failed to open")
            if ARDUINO_CONNECT_ID == my_id:
                data_serial = None
                ARDUINO_CONNECT_STATUS = False
            return

        # ===== VERIFY: Send PING, expect PONG from Arduino =====
        time.sleep(2.0)  # Wait for Arduino boot/reset
        ser.reset_input_buffer()  # Flush boot messages

        # Stale check
        if ARDUINO_CONNECT_ID != my_id:
            print(f"   [ID {my_id}] Superseded, aborting")
            return

        # Send PING
        ser.write(b"P\n")
        print(f"   Sent PING to {port_name}, waiting for PONG...")

        verified = False
        verify_start = time.time()
        while time.time() - verify_start < 3.0:
            if ARDUINO_CONNECT_ID != my_id:
                print(f"   [ID {my_id}] Superseded during verify")
                return
            if ser.in_waiting > 0:
                try:
                    line = ser.readline().decode(errors="ignore").strip()
                except Exception:
                    line = ""
                if line:
                    print(f"   Arduino says: '{line}'")
                    if line == "PONG":
                        verified = True
                        break
            time.sleep(0.05)

        if ARDUINO_CONNECT_ID != my_id:
            return

        if verified:
            data_serial = ser
            ARDUINO_CONNECT_STATUS = True
            ser = None
            print(f"✅ Arduino verified on {port_name} (PONG received)")
        else:
            print(f"❌ No PONG from {port_name} — not Arduino")
            data_serial = None
            ARDUINO_CONNECT_STATUS = False

    except Exception as e:
        if ARDUINO_CONNECT_ID == my_id:
            data_serial = None
            ARDUINO_CONNECT_STATUS = False
        print(f"❌ Unexpected error: {e}")

    finally:
        # Close ser if not adopted
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        # NO _arduino_connect_busy reset — we don't use it anymore


def threaded_arm_calibration():
    """
    Send 'S' (Start/Calibrate) to Arduino, wait for ACK.
    Handles: DONE_START_ACTION (first start), ARM_ALREADY_STARTED (already running).
    Then move arm to HOME position. Updates ARM_CALIB_STATE flag.
    """
    global ARM_CALIB_STATE

    try:
        if not data_serial or not data_serial.is_open:
            print("❌ ARM CALIBRATION: No serial connection")
            set_arm_calib_state("failed")
            return

        print("🔧 ARM CALIBRATION: Sending 'S'...")

        # Send S and read response manually (not send_and_wait)
        data_serial.write(b"S\n")

        response = None
        start_t = time.time()
        while time.time() - start_t < START_CALIB_TIMEOUT_SEC:
            if data_serial.in_waiting > 0:
                try:
                    line = data_serial.readline().decode(errors="ignore").strip()
                except Exception:
                    line = ""
                if line:
                    print(f"   Arduino says: '{line}'")
                    if line in ACK_STRING:
                        response = line
                        break
            time.sleep(0.01)

        if response == "DONE_START_ACTION":
            print("✅ ARM CALIBRATION: Arm started successfully")
            set_arm_calib_state("homing")

            # Move to HOME position (0, 0, 0, 0)
            print("🏠 Moving to HOME position (0, 0, 0, 0)...")

            if move_arm([0, 0, 0, 0]):
                set_arm_calib_state("ready")
                print("✅ HOME position reached → Button now PINK")
            else:
                set_arm_calib_state("failed")
                print("⚠️ HOME move failed but arm is started")

        elif response == "ARM_ALREADY_STARTED":
            print("ℹ️ ARM CALIBRATION: Arm already started — skipping calibration")
            set_arm_calib_state("homing")

            if move_arm([0, 0, 0, 0]):
                set_arm_calib_state("ready")
            else:
                set_arm_calib_state("failed")

        else:
            set_arm_calib_state("failed")
            print(f"❌ ARM CALIBRATION: Unexpected response: {response}")

    except Exception as e:
        set_arm_calib_state("failed")
        print(f"❌ ARM CALIBRATION error: {e}")


def draw_button(
    screen,
    text,
    x,
    y,
    width,
    height,
    color,
    hover_color,
    mouse_offset=(0, 0),
    action=None,
):
    """Draws a button and handles click events. Optionally takes mouse_offset for overlays."""
    mouse = pygame.mouse.get_pos()
    click = pygame.mouse.get_pressed()
    mx, my = mouse[0] - mouse_offset[0], mouse[1] - mouse_offset[1]
    if x + width > mx > x and y + height > my > y:
        pygame.draw.rect(screen, hover_color, (x, y, width, height), border_radius=7)
        pygame.draw.rect(screen, (0, 0, 0), (x, y, width, height), 3, border_radius=7)
        if click[0] == 1 and action is not None:
            action()
    else:
        pygame.draw.rect(screen, color, (x, y, width, height), border_radius=7)
        pygame.draw.rect(
            screen, (0, 0, 0), (x, y, width, height), 3, border_radius=7
        )  # viền đen

    try:
        font = pygame.font.Font(f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 20)
    except:
        font = pygame.font.Font(None, 20)
    text_surface = font.render(text, True, (0, 0, 0))
    text_rect = text_surface.get_rect(center=((x + (width / 2)), (y + (height / 2))))
    screen.blit(text_surface, text_rect)


def draw_start_game_ui(screen):
    """Draws the start game UI with title, color selection, difficulty menu, game clock, and start button."""
    global Tkinter_HOME_REQUESTED, ARDUINO_CONNECT_ID, ARDUINO_CONNECT_START_TIME, ARM_CALIB_STATE

    screen.fill((180, 238, 180))  # Light green background

    try:
        font_title = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 50
        )
    except:
        font_title = pygame.font.Font(None, 50)

    title = "AI Chess Bot"
    title_surface = font_title.render(title, True, (200, 20, 20))
    title_rect = title_surface.get_rect(
        center=(SCREEN_WIDTH // 2 + LEFT_BORDER + 40, 45)
    )
    screen.blit(title_surface, title_rect)

    # Color selection rectangles
    button_width, button_height = 140, 50
    white_button_x = SCREEN_WIDTH // 2 + LEFT_BORDER - 15
    black_button_x = SCREEN_WIDTH // 2 + LEFT_BORDER + 145
    button_y = 100  # 55px below title

    try:
        font_color = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 25
        )
    except:
        font_color = pygame.font.Font(None, 25)

    label_surface = font_color.render("Choose Color Play : ", True, (0, 0, 0))
    label_rect = label_surface.get_rect(
        midleft=(SCREEN_WIDTH // 2 + LEFT_BORDER - 266, button_y + 23)
    )
    screen.blit(label_surface, label_rect)

    def select_white():
        global CLICK_COLOR
        CLICK_COLOR = WHITE
        print("select_white() called")
        return chess.WHITE

    def select_black():
        global CLICK_COLOR
        CLICK_COLOR = BLACK
        print("select_black() called")
        return chess.BLACK

    # Draw color selection buttons
    if CLICK_COLOR == None:
        Present_Color_White = WHITE
        Present_Color_Black = WHITE
    elif CLICK_COLOR == WHITE:
        Present_Color_White = GREEN
        Present_Color_Black = WHITE
    elif CLICK_COLOR == BLACK:
        Present_Color_White = WHITE
        Present_Color_Black = GREEN

    draw_button(
        screen,
        "WHITE",
        white_button_x,
        button_y,
        button_width,
        button_height,
        Present_Color_White,
        GRAY,
        (0, 0),
        select_white,
    )

    draw_button(
        screen,
        "BLACK",
        black_button_x,
        button_y,
        button_width,
        button_height,
        Present_Color_Black,
        GRAY,
        (0, 0),
        select_black,
    )

    # Difficulty level selection
    diff_width, diff_height = 300, 50
    diff_button_x = SCREEN_WIDTH // 2 + LEFT_BORDER - 15
    diff_button_y = 180  # 80px below increment button
    global CLICK_LEVEL

    def cycle_difficulty():
        global CLICK_LEVEL
        print("cycle_difficulty() called, new CLICK_LEVEL = ", CLICK_LEVEL)
        return True

    try:
        font_diff = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 25
        )
    except:
        font_diff = pygame.font.Font(None, 25)

    difficulty_text = f"Difficulty level : "
    difficulty_surface = font_diff.render(difficulty_text, True, (0, 0, 0))
    difficulty_rect = difficulty_surface.get_rect(
        center=(SCREEN_WIDTH // 2 + LEFT_BORDER - 120, diff_button_y + 23)
    )
    screen.blit(difficulty_surface, difficulty_rect)
    draw_button(
        screen,
        difficulty_options[CLICK_LEVEL],
        diff_button_x,
        diff_button_y,
        diff_width,
        diff_height,
        LIGHT_BLUE,
        GRAY,
        (0, 0),
        cycle_difficulty,
    )

    # Game clock input (in minutes)
    clock_width, clock_height = 300, 50
    clock_button_x = SCREEN_WIDTH // 2 + LEFT_BORDER - 15
    clock_button_y = 260  # 80px below increment button
    global CLICK_CLOCK

    def cycle_clock():
        global CLICK_CLOCK
        print("cycle_clock() called, new CLICK_CLOCK = ", CLICK_CLOCK)
        return True

    try:
        font_clock = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 25
        )
    except:
        font_clock = pygame.font.Font(None, 25)

    clock_text = f"Set Timer : "
    clock_surface = font_clock.render(clock_text, True, (0, 0, 0))
    clock_rect = clock_surface.get_rect(
        center=(SCREEN_WIDTH // 2 + LEFT_BORDER - 93, clock_button_y + 23)
    )
    screen.blit(clock_surface, clock_rect)
    draw_button(
        screen,
        clock_options[CLICK_CLOCK],
        clock_button_x,
        clock_button_y,
        clock_width,
        clock_height,
        LIGHT_BLUE,
        GRAY,
        (0, 0),
        cycle_clock,
    )

    # Increment Time selection (after clock section)
    increment_width, increment_height = 300, 50
    increment_button_x = SCREEN_WIDTH // 2 + LEFT_BORDER - 15
    increment_button_y = 340  # 80px below increment button
    global CLICK_INCREMENT

    def cycle_increment():
        global CLICK_INCREMENT
        print("cycle_increment() called, new CLICK_INCREMENT = ", CLICK_INCREMENT)
        return True

    try:
        font_increment = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 25
        )
    except:
        font_increment = pygame.font.Font(None, 25)

    increment_text = f"Increment Time : "
    increment_surface = font_increment.render(increment_text, True, (0, 0, 0))
    increment_rect = increment_surface.get_rect(
        center=(SCREEN_WIDTH // 2 + LEFT_BORDER - 129, increment_button_y + 23)
    )
    screen.blit(increment_surface, increment_rect)

    draw_button(
        screen,
        increment_options[CLICK_INCREMENT],
        increment_button_x,
        increment_button_y,
        increment_width,
        increment_height,
        LIGHT_BLUE,
        GRAY,
        (0, 0),
        cycle_increment,
    )

    # ============ PLAY MODE SELECTION ============
    play_mode_width, play_mode_height = 300, 50
    play_mode_button_x = SCREEN_WIDTH // 2 + LEFT_BORDER - 15
    play_mode_button_y = 420  # 80px below increment button
    global CLICK_PLAY_MODE

    def cycle_play_mode():
        global CLICK_PLAY_MODE
        print("cycle_play_mode() called, new CLICK_PLAY_MODE = ", CLICK_PLAY_MODE)
        return True

    try:
        font_play_mode = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 25
        )
    except:
        font_play_mode = pygame.font.Font(None, 25)

    play_mode_text = f"Play Mode : "
    play_mode_surface = font_play_mode.render(play_mode_text, True, (0, 0, 0))
    play_mode_rect = play_mode_surface.get_rect(
        center=(SCREEN_WIDTH // 2 + LEFT_BORDER - 94, play_mode_button_y + 23)
    )
    screen.blit(play_mode_surface, play_mode_rect)

    draw_button(
        screen,
        mode_options[CLICK_PLAY_MODE],
        play_mode_button_x,
        play_mode_button_y,
        play_mode_width,
        play_mode_height,
        LIGHT_BLUE,
        GRAY,
        (0, 0),
        cycle_play_mode,
    )

    # ============ END PLAY MODE ============

    # ============ ARDUINO INTEGRATION (bottom-left, matching Test_UI behavior) ============
    global ARDUINO_ENABLED, ARDUINO_PORT_NUMBER, ARDUINO_INPUT_ACTIVE, ARDUINO_CONNECT_STATUS, ARDUINO_ARM_ENABLED
    global ARDUINO_CONNECT_ID, ARDUINO_CONNECT_START_TIME, ARDUINO_CONNECT_BUTTON_PRESS, ARM_CALIB_STATE, STATUS_MSG

    # --- Fonts ---
    try:
        font_normal = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 17
        )
        font_note = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 16
        )
        font_note_init = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 15
        )
    except:
        font_normal = pygame.font.Font(None, 19)
        font_note = pygame.font.Font(None, 18)
        font_note_init = pygame.font.Font(None, 17)

    # --- Layout constants ---
    ARD_X = 40  # Left margin (balanced with gap to Start Game)
    ARD_Y = 505  # Top-aligned with Start Game button
    ARD_BTN_W, ARD_BTN_H = 190, 48
    COM_BOX_W, COM_BOX_H = 154, 48
    COM_GAP = 20  # Gap between Arduino button and COM box
    COM_BOX_X = ARD_X + ARD_BTN_W + COM_GAP
    INPUT_SQ_SIZE = 36  # Small input square inside COM box
    INPUT_SQ_X = COM_BOX_X + COM_BOX_W - INPUT_SQ_SIZE - 10
    INPUT_SQ_Y = ARD_Y + (ARD_BTN_H - INPUT_SQ_SIZE) // 2
    CONN_BTN_W, CONN_BTN_H = 120, 45
    CONN_BTN_X = ARD_X + (ARD_BTN_W - CONN_BTN_W) // 2  # Centered under Arduino
    CONN_BTN_Y = ARD_Y + ARD_BTN_H + 10

    # ===== ALWAYS DRAW: ARDUINO INTEGRATION toggle button =====
    ard_color = BLUE_ARDUINO if ARDUINO_ENABLED else GRAY
    pygame.draw.rect(
        screen, ard_color, (ARD_X, ARD_Y, ARD_BTN_W, ARD_BTN_H), border_radius=7
    )
    pygame.draw.rect(
        screen, DARK_BORDER, (ARD_X, ARD_Y, ARD_BTN_W, ARD_BTN_H), 3, border_radius=7
    )
    ard_txt = font_normal.render(
        "ARM INTEGRATION", True, WHITE if ARDUINO_ENABLED else (0, 0, 0)
    )
    screen.blit(
        ard_txt,
        ard_txt.get_rect(center=(ARD_X + ARD_BTN_W // 2, ARD_Y + ARD_BTN_H // 2)),
    )

    # ===== DISABLED: show blue status note below Arduino button =====
    if not ARDUINO_ENABLED:
        note_msg = "Status: Ready — click to enable"
        note_surf = font_note_init.render(note_msg, True, BLUE_ARDUINO)
        note_rect = note_surf.get_rect(midleft=(ARD_X - 2, ARD_Y + ARD_BTN_H + 16))
        screen.blit(note_surf, note_rect)

    # ===== ENABLED: show ARDUINO PORT box + CONNECT + status =====
    if ARDUINO_ENABLED:
        # Anti-stuck: if "connecting" for too long, force-reset
        if ARDUINO_CONNECT_STATUS == "connecting":
            if time.time() - ARDUINO_CONNECT_START_TIME > 7.0:
                ARDUINO_CONNECT_ID += 1  # Invalidate any running thread
                ARDUINO_CONNECT_STATUS = False
                print("⚠️ Connection timeout — force-reset after 7s")
                print(f"❌ Serial error: Lost connecting")

        # --- ARDUINO PORT box (purple, to the right of Arduino button) ---
        pygame.draw.rect(
            screen, PURPLE, (COM_BOX_X, ARD_Y, COM_BOX_W, COM_BOX_H), border_radius=7
        )
        pygame.draw.rect(
            screen,
            DARK_BORDER,
            (COM_BOX_X, ARD_Y, COM_BOX_W, COM_BOX_H),
            3,
            border_radius=7,
        )

        # "ARDUINO PORT" label (centered in left area of COM box, before input square)
        text_area_right = INPUT_SQ_X
        text_center_x = (COM_BOX_X + text_area_right) // 2
        com_label = font_normal.render(SERIAL_PORT_LABEL, True, WHITE)
        screen.blit(
            com_label,
            com_label.get_rect(center=(text_center_x, ARD_Y + COM_BOX_H // 2)),
        )

        # Small input square (white, inside COM box, right-aligned)
        pygame.draw.rect(
            screen,
            WHITE,
            (INPUT_SQ_X, INPUT_SQ_Y, INPUT_SQ_SIZE, INPUT_SQ_SIZE),
            border_radius=7,
        )
        sq_border_col = BLUE_ARDUINO if ARDUINO_INPUT_ACTIVE else DARK_BORDER
        pygame.draw.rect(
            screen,
            sq_border_col,
            (INPUT_SQ_X, INPUT_SQ_Y, INPUT_SQ_SIZE, INPUT_SQ_SIZE),
            3,
            border_radius=7,
        )

        # Number text inside input square
        num_surf = font_normal.render(ARDUINO_PORT_NUMBER, True, (0, 0, 0))
        screen.blit(
            num_surf,
            num_surf.get_rect(
                center=(
                    INPUT_SQ_X + INPUT_SQ_SIZE // 2,
                    INPUT_SQ_Y + INPUT_SQ_SIZE // 2,
                )
            ),
        )

        # --- CONNECT button (centered below Arduino button) ---
        if ARDUINO_CONNECT_STATUS is None:
            conn_color = GRAY
        elif ARDUINO_CONNECT_STATUS == "connecting":
            conn_color = YELLOW
        elif ARDUINO_CONNECT_STATUS is True:
            conn_color = GREEN_ARDUINO
        else:
            conn_color = RED_ARDUINO

        pygame.draw.rect(
            screen,
            conn_color,
            (CONN_BTN_X, CONN_BTN_Y, CONN_BTN_W, CONN_BTN_H),
            border_radius=7,
        )
        pygame.draw.rect(
            screen,
            DARK_BORDER,
            (CONN_BTN_X, CONN_BTN_Y, CONN_BTN_W, CONN_BTN_H),
            3,
            border_radius=7,
        )
        conn_txt = font_normal.render("CONNECT", True, WHITE)
        screen.blit(
            conn_txt,
            conn_txt.get_rect(
                center=(CONN_BTN_X + CONN_BTN_W // 2, CONN_BTN_Y + CONN_BTN_H // 2)
            ),
        )

        # --- Status text (to the right of CONNECT) ---
        status_x = CONN_BTN_X + CONN_BTN_W + 15
        status_cy = CONN_BTN_Y + CONN_BTN_H // 2

        if ARDUINO_CONNECT_STATUS is None:
            STATUS_MSG = "Status: Not checked"
            st_col = (0, 0, 0)
        elif ARDUINO_CONNECT_STATUS == "connecting":
            STATUS_MSG = "Status: Connecting..."
            st_col = (180, 150, 0)
        elif ARDUINO_CONNECT_STATUS is True:
            if ARDUINO_CONNECT_BUTTON_PRESS is True:
                STATUS_MSG = f"Status: Connected ({SERIAL_PORT_TEXT_PREFIX}{ARDUINO_PORT_NUMBER})"
                ARDUINO_CONNECT_BUTTON_PRESS = False
            st_col = GREEN_ARDUINO
        else:
            STATUS_MSG = "Status: Connection failed"
            st_col = RED_ARDUINO

        st_surf = font_note.render(STATUS_MSG, True, st_col)
        screen.blit(st_surf, st_surf.get_rect(midleft=(status_x, status_cy)))

    # ============ END ARDUINO INTEGRATION ============

    # ============ ARM CALIBRATION BUTTON (right of Start/Home) ============

    arm_cal_w, arm_cal_h = 174, 82
    # Centered between right edge of Start/Home buttons and window right
    _start_right = SCREEN_WIDTH // 2 + LEFT_BORDER + 65 + 140  # 581
    _window_right = SCREEN_WIDTH + LEFT_BORDER + RIGHT_BORDER  # 862
    arm_cal_x = (_start_right + _window_right - arm_cal_w) // 2
    # Centered between top of Start (505) and bottom of Home (625)
    arm_cal_y = (505 + 625 - arm_cal_h) // 2

    with ARM_CALIB_LOCK:
        _arm_state = ARM_CALIB_STATE

    if _arm_state == "ready":
        arm_cal_color = PINK
        arm_text_color = BLACK
    elif _arm_state in ("starting", "homing"):
        arm_cal_color = YELLOW
        arm_text_color = WHITE
    else:
        arm_cal_color = BROWN
        arm_text_color = WHITE

    pygame.draw.rect(
        screen,
        arm_cal_color,
        (arm_cal_x, arm_cal_y, arm_cal_w, arm_cal_h),
        border_radius=7,
    )
    pygame.draw.rect(
        screen,
        (0, 0, 0),
        (arm_cal_x, arm_cal_y, arm_cal_w, arm_cal_h),
        3,
        border_radius=7,
    )

    try:
        font_arm_cal = pygame.font.Font(
            f"{PROJECT_PATH}/assets/ArialRoundedMTBold.ttf", 16
        )
    except:
        font_arm_cal = pygame.font.Font(None, 18)

    # Two lines centered in button
    line1 = font_arm_cal.render("ARM CALIBRATION", True, arm_text_color)
    line2 = font_arm_cal.render("SET HOME", True, arm_text_color)
    line_gap = 6
    total_h = line1.get_height() + line2.get_height() + line_gap
    y_start = arm_cal_y + (arm_cal_h - total_h) // 2
    screen.blit(line1, line1.get_rect(centerx=arm_cal_x + arm_cal_w // 2, top=y_start))
    screen.blit(
        line2,
        line2.get_rect(
            centerx=arm_cal_x + arm_cal_w // 2,
            top=y_start + line1.get_height() + line_gap,
        ),
    )

    # ============ END ARM CALIBRATION BUTTON ============

    # Start button
    start_button_width, start_button_height = 140, 50
    start_button_x = SCREEN_WIDTH // 2 + LEFT_BORDER + 65
    start_button_y = 505

    def start_game():
        return True  # Placeholder for start game action

    draw_button(
        screen,
        "Start Game",
        start_button_x,
        start_button_y,
        start_button_width,
        start_button_height,
        ORANGE,
        RED,
        (0, 0),
        start_game,
    )

    # Home button - positioned under the Start Game button
    home_button_width, home_button_height = 140, 50
    home_button_x = SCREEN_WIDTH // 2 + LEFT_BORDER + 65
    home_button_y = start_button_y + 70  # 70 pixels below Start Game button

    def home_action():
        global Tkinter_HOME_REQUESTED
        Tkinter_HOME_REQUESTED = True
        print("Home button clicked - returning to Tkinter")
        return True

    draw_button(
        screen,
        "Home",
        home_button_x,
        home_button_y,
        home_button_width,
        home_button_height,
        (255, 215, 0),  # Gold color
        (255, 193, 37),  # Darker gold for hover
        (0, 0),
        home_action,
    )


# ---------------------------------------- Main Game Loop -------------------------------------------- #


def Chess_Game():
    pygame.init()
    pygame.key.set_repeat()
    # Make the window wider to fit the evaluation bar (left border) and right border
    screen = pygame.display.set_mode(
        (SCREEN_WIDTH + LEFT_BORDER + RIGHT_BORDER, SCREEN_HEIGHT + 140)
    )
    pygame.display.set_caption("Chess Game with AI Stockfish")
    pygame.time.set_timer(pygame.USEREVENT, 1000)

    game = None  # Initialize game variable
    game_run_all = True
    start_ui_active = True

    global CLICK_COLOR, CLICK_LEVEL, CLICK_CLOCK, CLICK_INCREMENT, CLICK_PLAY_MODE, Tkinter_HOME_REQUESTED
    global ARDUINO_ENABLED, ARDUINO_PORT_NUMBER, ARDUINO_INPUT_ACTIVE, ARDUINO_CONNECT_STATUS, ARDUINO_ARM_ENABLED
    global ARDUINO_CONNECT_ID, ARDUINO_CONNECT_START_TIME, ARDUINO_CONNECT_BUTTON_PRESS, ARM_CALIB_STATE

    # Reset home flag at start
    Tkinter_HOME_REQUESTED = False

    try:
        # Main game loops...
        while game_run_all:
            running = True  # Reset running before each game loop

            while start_ui_active:
                # Check for home button press
                if Tkinter_HOME_REQUESTED:
                    print("Home requested from start UI, returning to Tkinter")
                    safe_pygame_quit()
                    Chess_Home_Action()  # This will show the Tkinter window
                    return  # Exit the Chess_Game function completely

                draw_start_game_ui(screen)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        print("Window close requested")
                        # Don't reference game here since it doesn't exist yet
                        cleanup_serial()  # Close serial port
                        safe_pygame_quit()
                        on_closing()  # Properly close Tkinter
                        return  # Exit function
                    if event.type == pygame.MOUSEBUTTONDOWN:
                        # --- Original settings buttons (right column) ---
                        Diff_button_rect = pygame.Rect(
                            SCREEN_WIDTH // 2 + LEFT_BORDER - 15, 180, 300, 50
                        )
                        Clock_button_rect = pygame.Rect(
                            SCREEN_WIDTH // 2 + LEFT_BORDER - 15, 260, 300, 50
                        )
                        Increment_button_rect = pygame.Rect(
                            SCREEN_WIDTH // 2 + LEFT_BORDER - 15, 340, 300, 50
                        )
                        Play_Mode_button_rect = pygame.Rect(
                            SCREEN_WIDTH // 2 + LEFT_BORDER - 15, 420, 300, 50
                        )
                        Start_button_rect = pygame.Rect(
                            SCREEN_WIDTH // 2 + LEFT_BORDER + 65, 505, 140, 50
                        )
                        Home_button_rect = pygame.Rect(
                            SCREEN_WIDTH // 2 + LEFT_BORDER + 65, 575, 140, 50
                        )

                        # --- ARDUINO INTEGRATION rects (bottom-left) ---
                        # Must match draw_start_game_ui() constants exactly
                        _ARD_X, _ARD_Y = 40, 505
                        _ARD_W, _ARD_H = 190, 48
                        _COM_BOX_X = _ARD_X + _ARD_W + 20
                        _COM_BOX_W, _COM_BOX_H = 154, 48
                        _INPUT_SQ_SIZE = 36
                        _INPUT_SQ_X = _COM_BOX_X + _COM_BOX_W - _INPUT_SQ_SIZE - 10
                        _INPUT_SQ_Y = _ARD_Y + (_ARD_H - _INPUT_SQ_SIZE) // 2
                        _CONN_W, _CONN_H = 120, 45
                        _CONN_X = _ARD_X + (_ARD_W - _CONN_W) // 2
                        _CONN_Y = _ARD_Y + _ARD_H + 10

                        Arduino_toggle_rect = pygame.Rect(
                            _ARD_X, _ARD_Y, _ARD_W, _ARD_H
                        )
                        Com_input_rect = pygame.Rect(
                            _INPUT_SQ_X, _INPUT_SQ_Y, _INPUT_SQ_SIZE, _INPUT_SQ_SIZE
                        )
                        Connect_btn_rect = pygame.Rect(
                            _CONN_X, _CONN_Y, _CONN_W, _CONN_H
                        )

                        # --- Process clicks ---
                        if Start_button_rect.collidepoint(event.pos):
                            print("Start button clicked")
                            start_ui_active = False

                        elif Home_button_rect.collidepoint(event.pos):
                            print("Home button clicked from start UI")
                            Tkinter_HOME_REQUESTED = True

                        elif Diff_button_rect.collidepoint(event.pos):
                            print("Difficulty button clicked")
                            CLICK_LEVEL = (CLICK_LEVEL + 1) % len(difficulty_options)

                        elif Clock_button_rect.collidepoint(event.pos):
                            print("Clock button clicked")
                            CLICK_CLOCK = (CLICK_CLOCK + 1) % len(clock_options)

                        elif Increment_button_rect.collidepoint(event.pos):
                            print("Increment time button clicked")
                            CLICK_INCREMENT = (CLICK_INCREMENT + 1) % len(
                                increment_options
                            )

                        elif Play_Mode_button_rect.collidepoint(event.pos):
                            print("Play Mode button clicked")
                            CLICK_PLAY_MODE = (CLICK_PLAY_MODE + 1) % len(mode_options)

                        # --- Arduino toggle (always clickable) ---
                        elif Arduino_toggle_rect.collidepoint(event.pos):
                            ARDUINO_ENABLED = not ARDUINO_ENABLED
                            # Reset all sub-state on toggle
                            ARDUINO_PORT_NUMBER = ""
                            ARDUINO_INPUT_ACTIVE = False
                            ARDUINO_CONNECT_STATUS = None
                            print(
                                f"Arduino: {'ENABLED' if ARDUINO_ENABLED else 'DISABLED'}"
                            )

                        # --- COM input & CONNECT (only when enabled) ---
                        elif ARDUINO_ENABLED:
                            if Com_input_rect.collidepoint(event.pos):
                                ARDUINO_INPUT_ACTIVE = True
                            elif Connect_btn_rect.collidepoint(event.pos):
                                ARDUINO_CONNECT_BUTTON_PRESS = True
                                if ARDUINO_CONNECT_STATUS == "connecting":
                                    print("⚠️ Connect still in progress...")
                                elif ARDUINO_PORT_NUMBER.strip() == "":
                                    ARDUINO_CONNECT_STATUS = False
                                else:
                                    port = (
                                        SERIAL_PORT_CONNECTED_PREFIX
                                        + ARDUINO_PORT_NUMBER
                                    )
                                    ARDUINO_CONNECT_ID += 1
                                    ARDUINO_CONNECT_START_TIME = time.time()
                                    ARDUINO_CONNECT_STATUS = "connecting"
                                    my_id = ARDUINO_CONNECT_ID
                                    threading.Thread(
                                        target=threaded_arduino_connect,
                                        args=(port, my_id),
                                        daemon=True,
                                    ).start()
                            else:
                                # Click elsewhere when enabled → unfocus input
                                if event.button == 1:
                                    ARDUINO_INPUT_ACTIVE = False

                        # --- ARM CALIBRATION button ---
                        _start_right = SCREEN_WIDTH // 2 + LEFT_BORDER + 65 + 140
                        _window_right = SCREEN_WIDTH + LEFT_BORDER + RIGHT_BORDER
                        _acal_w, _acal_h = 174, 82
                        _acal_x = (_start_right + _window_right - _acal_w) // 2
                        _acal_y = (505 + 625 - _acal_h) // 2
                        Arm_cal_rect = pygame.Rect(_acal_x, _acal_y, _acal_w, _acal_h)

                        if Arm_cal_rect.collidepoint(event.pos):
                            if not data_serial or not getattr(
                                data_serial, "is_open", False
                            ):
                                print("⚠️ ARM CALIBRATION: Connect Arduino first!")
                            else:
                                # 🔥 LOCK STATE TRƯỚC KHI START THREAD
                                with ARM_CALIB_LOCK:
                                    current_state = ARM_CALIB_STATE

                                    if current_state in ("starting", "homing", "ready"):
                                        print("ℹ️ Arm already started / calibrating")
                                        return

                                    # 👉 SET NGAY TẠI ĐÂY (QUAN TRỌNG NHẤT)
                                    ARM_CALIB_STATE = "starting"

                                print("🔧 Starting ARM CALIBRATION...")

                                threading.Thread(
                                    target=threaded_arm_calibration,
                                    daemon=True,
                                ).start()

                    # --- Keyboard input for ARDUINO PORT NUMBER ---
                    if event.type == pygame.KEYDOWN and ARDUINO_INPUT_ACTIVE:
                        if event.key == pygame.K_BACKSPACE:
                            ARDUINO_PORT_NUMBER = ARDUINO_PORT_NUMBER[:-1]
                        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            if (
                                ARDUINO_PORT_NUMBER.strip() != ""
                                and ARDUINO_CONNECT_STATUS != "connecting"
                            ):
                                port = (
                                    SERIAL_PORT_CONNECTED_PREFIX + ARDUINO_PORT_NUMBER
                                )
                                ARDUINO_CONNECT_ID += 1
                                ARDUINO_CONNECT_START_TIME = time.time()
                                ARDUINO_CONNECT_STATUS = "connecting"
                                my_id = ARDUINO_CONNECT_ID
                                threading.Thread(
                                    target=threaded_arduino_connect,
                                    args=(port, my_id),
                                    daemon=True,
                                ).start()
                        else:
                            ch = event.unicode
                            if ch.isdigit() and len(ARDUINO_PORT_NUMBER) < 2:
                                ARDUINO_PORT_NUMBER += ch

                pygame.display.flip()

            # If we reach here and Tkinter_HOME_REQUESTED is True, exit
            if Tkinter_HOME_REQUESTED:
                break

            screen.fill((180, 238, 180))  # Reset screen to light green background

            # Determine if Arduino arm control is active for this game session
            ARDUINO_ARM_ENABLED = ARDUINO_ENABLED and ARDUINO_CONNECT_STATUS is True
            print(f"ARDUINO_ARM_ENABLED: {ARDUINO_ARM_ENABLED}")

            # Initialize game with selected options
            # ELO levels for each difficulty
            Diff_Level_options = [
                1000,
                1500,
                2000,
                2600,
                3800,
            ]
            # Add game clock options (in seconds)
            Timer_options = [20, 600, 900, 1200, 1800, 2700, 3600, 5400, 7200]
            # Add increment time options (in seconds)
            Increment_Time_options = [0, 5, 10, 15, 30]
            # Determine play mode
            Play_Mode_options = [0, 1]  # 0: App Mode, 1: Camera Mode

            if CLICK_COLOR is None:
                Color_options = chess.WHITE
            elif CLICK_COLOR is WHITE:
                Color_options = chess.WHITE
            elif CLICK_COLOR is BLACK:
                Color_options = chess.BLACK

            print("CLICK_COLOR: ", CLICK_COLOR)
            print("CLICK_LEVEL: ", CLICK_LEVEL)
            print("CLICK_CLOCK: ", CLICK_CLOCK)
            print("CLICK_INCREMENT: ", CLICK_INCREMENT)
            print("CLICK_PLAY_MODE: ", CLICK_PLAY_MODE)

            print("Color_options: ", Color_options)
            print("Diff_Level_options: ", Diff_Level_options[CLICK_LEVEL])
            print("Timer_options: ", Timer_options[CLICK_CLOCK])
            print("Increment_Time_options: ", Increment_Time_options[CLICK_INCREMENT])
            print("Play_Mode_options: ", Play_Mode_options[CLICK_PLAY_MODE])

            # Replace with your engine path
            engine_path = STOCKFISH_PATH
            try:
                game = Game(
                    engine_path,
                    Color_options,
                    Diff_Level_options[CLICK_LEVEL],
                    Timer_options[CLICK_CLOCK],
                    Increment_Time_options[CLICK_INCREMENT],
                    Play_Mode_options[CLICK_PLAY_MODE],
                    arduino_arm_enabled=ARDUINO_ARM_ENABLED,
                )  # Set desired ELO here

                game.print_board()  # Print the initial board state
                game.test()  # Test the game state and piece images
                # Initialize evaluation at start
                game.last_eval_score = game.get_evaluation()

                # ============ CAMERA MODE INITIALIZATION ============
                if CLICK_PLAY_MODE == 1:
                    if not CAMERA_VISION_AVAILABLE:
                        print("❌ Camera vision modules not available!")
                        print("   Falling back to App Mode")
                        game.camera_mode = False
                    else:
                        print("=" * 50)
                        print("INITIALIZING CAMERA MODE")
                        print("=" * 50)
                        game.camera_mode = True
                        game.vision_system = CameraVisionSystem()

                        # Initialize vision system
                        if not game.vision_system.initialize():
                            print("❌ Vision system initialization FAILED")
                            print("   Cannot open camera or load models")
                            game.camera_mode = False
                            game.vision_system = None
                        else:
                            print("✅ Vision system initialized")

                            # Initialize Enhanced Perception (with camera window)
                            # CRITICAL: Camera window is ALWAYS opened regardless of calibration
                            if ENHANCED_PERCEPTION_AVAILABLE:
                                if game.initialize_enhanced_perception():
                                    print("✅ Enhanced Perception ready")
                                    print("")
                                    print("=" * 50)
                                    print("📷 CAMERA WINDOW IS NOW OPEN")
                                    print(
                                        "   Camera window will stay open for manual control"
                                    )
                                    print("=" * 50)
                                    print("")

                                    # Wait for window to fully initialize
                                    time.sleep(1)

                                    # Try auto-calibration (but DON'T fail if it doesn't work)
                                    print("🔄 Attempting auto-calibration...")
                                    try:
                                        if game.vision_system.calibrate_board():
                                            print("✅ Auto-calibration SUCCESSFUL")
                                            print("   Board is ready for detection")

                                            # Capture initial state
                                            game.vision_system.capture_board_state()
                                            game.vision_system.save_current_state_as_reference()
                                            game.enhanced_perception.recalibrate()

                                            # Start waiting for move if player is white
                                            if game.player_color == chess.WHITE:
                                                game.waiting_for_camera_move = True
                                                print(
                                                    "📷 Waiting for player's first move..."
                                                )
                                        else:
                                            print("⚠️ Auto-calibration FAILED")
                                            print(
                                                "   Board not detected - possible reasons:"
                                            )
                                            print("   - ArUco markers not visible")
                                            print("   - Poor lighting")
                                            print("   - Camera not focused")
                                            print("")
                                            print("🎮 MANUAL CALIBRATION REQUIRED:")
                                            print(
                                                "   1. Ensure all 4 ArUco markers are visible"
                                            )
                                            print(
                                                "   2. Press [C] in camera window to calibrate"
                                            )
                                            print(
                                                "   3. Game will start after successful calibration"
                                            )
                                            print("")

                                            # CRITICAL: Do NOT set camera_mode = False
                                            # Let user calibrate manually
                                            # Game loop will handle uncalibrated state gracefully

                                    except Exception as e:
                                        print(f"❌ Auto-calibration ERROR: {e}")
                                        print(
                                            "   Press [C] in camera window to calibrate manually"
                                        )
                                        import traceback

                                        traceback.print_exc()

                                else:
                                    print("⚠️ Enhanced Perception initialization failed")
                                    print("   Camera window may not be available")

                            # CRITICAL: Regardless of calibration result
                            # Camera window stays open and game continues
                            print("")
                            print("=" * 50)
                            print("✅ CAMERA MODE ACTIVE")
                            print("   Camera window is running")
                            print("   Press [C] to (re)calibrate anytime")
                            print("   Press [X] to save frame")
                            print("   Press [L/S/R] for camera settings")
                            print("=" * 50)
                            print("")
                # ============ END CAMERA INIT ============

            except Exception as e:
                print(f"Error initializing game: {e}")
                print("Stockfish engine not found, returning to Tkinter")
                safe_pygame_quit()
                Chess_Home_Action()
                return

            while running:
                # Check for home button press in game
                if Tkinter_HOME_REQUESTED:
                    print("Home requested from game, returning to Tkinter")
                    game.shutdown()
                    safe_pygame_quit()
                    Chess_Home_Action()
                    return

                game.apply_ai_move()  # Check and apply AI move if ready
                game.make_ai_move()  # Start new AI move if needed
                game.update_cursor_feedback()  # ADD: Update cursor (optional)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        print("Exiting game loop, shutting down engines and quitting.")
                        if game:
                            game.shutdown()
                        cleanup_serial()  # Close serial port
                        safe_pygame_quit()
                        on_closing()  # Properly close Tkinter
                        return  # Exit function
                    if event.type == pygame.MOUSEBUTTONDOWN:
                        pos = pygame.mouse.get_pos()

                        # In camera mode, only allow UI buttons (not board clicks)
                        if game.camera_mode:
                            # Check if click is on board area
                            board_rect = pygame.Rect(
                                LEFT_BORDER, BOARD_Y_OFFSET, SCREEN_WIDTH, SCREEN_HEIGHT
                            )
                            if board_rect.collidepoint(pos):
                                # Block board clicks in camera mode
                                print(
                                    "📷 Camera Mode: Use physical board to make moves"
                                )
                                continue
                            else:
                                # Allow UI button clicks (New Game, Home, Quit, etc.)
                                game.handle_mouse_click(pos, screen=screen)
                        else:
                            # App mode: allow all clicks
                            game.handle_mouse_click(pos, screen=screen)
                    if event.type == pygame.MOUSEWHEEL:
                        # Handle scrolling in move history panel
                        game.handle_move_history_scroll(pygame.mouse.get_pos(), event.y)
                    if event.type == pygame.USEREVENT:
                        # Skip timer events if game is shutting down
                        if hasattr(game, "timer_stopped") and game.timer_stopped:
                            continue

                        # Skip timer updates if game is over (CRITICAL FIX)
                        if game.game_over:
                            # print("DEBUG: Game over - timer updates frozen")
                            continue

                        # always decrement bot_timer so the bot is charged while arm moves.
                        if getattr(game, "waiting_for_physical_move", False):
                            if game.bot_timer > 0:
                                game.bot_timer -= 1
                                # print("DEBUG: Charging bot timer during physical move")
                        else:
                            # Normal behavior: decrement depending on whose turn it is
                            if game.board.turn is game.player_color:
                                # print("Player's turn")
                                if game.player_timer > 0:
                                    game.player_timer -= 1
                            else:
                                # print("Bot's turn")
                                if game.bot_timer > 0:
                                    game.bot_timer -= 1

                        # Update displayed timer strings
                        game.TIMER_BOT_DISPLAY = game.update_timers(game.bot_timer)
                        game.TIMER_PLAYER_DISPLAY = game.update_timers(
                            game.player_timer
                        )

                        # THEN check game over (after display updated)
                        game.update_game_state()

                # If Quit button was pressed, exit loop
                if hasattr(game, "quit_requested") and game.quit_requested:
                    print("Quit requested, shutting down game.")
                    game.shutdown()
                    cleanup_serial()  # Close serial port
                    safe_pygame_quit()  # Close Pygame
                    on_closing()  # Properly close Tkinter
                    return  # Exit function

                # If Home button was pressed, exit loop running loop and return to the start UI loop
                if hasattr(game, "home_requested") and game.home_requested:
                    print("Home requested, returning to start UI.")
                    game.shutdown()
                    running = False
                    game_run_all = True
                    start_ui_active = True
                    game.reset()
                    break

                # Update static best move and max best move only once per player turn
                if not game.game_over and game.board.turn == game.player_color:
                    game.set_static_best_move()

                # ============ CAMERA MODE POLLING ============
                if game.camera_mode and game.waiting_for_camera_move:
                    current_time = time.time()
                    if (
                        current_time - game.last_camera_poll_time
                        >= game.camera_poll_interval
                    ):
                        game.last_camera_poll_time = current_time

                        # Only skip if board is not calibrated at all
                        if not game.vision_system._is_board_calibrated:
                            if game.camera_detection_attempts % 100 == 0:
                                print("⚠️ Board not calibrated - Press [C]")
                            game.camera_detection_attempts += 1
                            # return  # This is the ONLY valid reason to skip

                        # ═══════════════════════════════════════════════════
                        # ALWAYS call process_camera_frame_enhanced()
                        # regardless of tampered/waiting_bot/recovery state.
                        # The state machine handles everything internally.
                        # ═══════════════════════════════════════════════════
                        detected_move = game.process_camera_frame_enhanced()

                        # Only apply the move if it's a confirmed player move
                        if detected_move and detected_move in game.board.legal_moves:
                            print("")
                            print("✅ " + "=" * 40)
                            print(f"✅ MOVE CONFIRMED: {detected_move}")
                            print("✅ " + "=" * 40)
                            print("")

                            if game.camera_window:
                                game.camera_window.set_status_message(
                                    f"✅ {detected_move}", 3.0
                                )

                            # Apply move
                            game.board_status_before_move = game.board.copy()
                            game.board.push(detected_move)
                            game.last_move = detected_move
                            game.add_move_to_history(
                                detected_move, game.board_status_before_move
                            )
                            game.player_timer += game.increment_time

                            # Recalibrate after move
                            game.enhanced_perception.recalibrate()

                            game.waiting_for_camera_move = False
                            game.camera_detection_attempts = 0
                            game.last_eval_score = game.get_evaluation()

                        elif detected_move:
                            print(f"⚠️ Move {detected_move} rejected (not legal)")
                            game.enhanced_perception.recalibrate()

                        # ═══════════════════════════════════════════════════
                        # OPTIONAL: Show recovery status in UI
                        # (informational only, does NOT block processing)
                        # ═══════════════════════════════════════════════════
                        if game.enhanced_perception:
                            if game.enhanced_perception.is_board_tampered():
                                if game.camera_detection_attempts % 50 == 0:
                                    print(
                                        "🔄 Board mismatch - restore pieces or wait for auto-recovery"
                                    )
                            elif game.enhanced_perception.is_waiting_for_bot_move():
                                pending = (
                                    game.enhanced_perception.get_pending_bot_move()
                                )
                                if game.camera_detection_attempts % 50 == 0:
                                    print(f"🔄 Verifying bot move: {pending}")

                            game.camera_detection_attempts += 1
                # ============ END CAMERA POLLING ============

                # Check bot move with lock: with more debugging
                try:
                    with game.bot_move_lock:
                        move_complete = game.bot_move_complete

                    if move_complete and game.arduino_arm_enabled:
                        print("DEBUG: Main loop detected bot_move_complete = True")
                        with game.physical_move_lock:
                            thread_ok = (
                                not getattr(game, "physical_move_thread", None)
                                or not game.physical_move_thread.is_alive()
                            )

                            if thread_ok:
                                print("DEBUG: Spawning physical_move_thread")
                                game.physical_move_thread = threading.Thread(
                                    target=game.handle_bot_move,
                                    daemon=True,
                                    name="PhysicalMove",  # For debugging
                                )
                                game.physical_move_thread.start()
                            else:
                                print("DEBUG: Physical move thread already running")

                except Exception as e:
                    print(f"[ERROR] Error in bot move handling: {e}")
                except Exception as e:
                    print(
                        f"[ERROR] Unexpected error in spawning physical_move_thread: {e}"
                    )
                    import traceback

                    traceback.print_exc()

                game.update_game_state()
                game.draw(screen)
                if game.waiting_for_physical_move and game.arduino_arm_enabled:
                    overlay = pygame.Surface(
                        (SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA
                    )
                    overlay.fill((245, 245, 245, 80))  # gần trắng, alpha 80 (~30% đục)
                    screen.blit(overlay, (LEFT_BORDER, BOARD_Y_OFFSET))
                pygame.display.flip()

    except Exception as e:
        print(f"Error in main game loop: {e}")

    finally:
        # Cleanup on any exit
        print("Performing final cleanup...")
        if game:
            game.shutdown()
            # cleanup_serial()
        try:
            safe_pygame_quit()
        except:
            pass


# ---------------------------------------- End Pygame -------------------------------------------- #

# Start the main loop
if __name__ == "__main__":
    try:
        Config_UI.mainloop()
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received")
    finally:
        # Final cleanup
        cleanup_serial()
        try:
            safe_pygame_quit()
        except:
            pass
        print("Application terminated")
