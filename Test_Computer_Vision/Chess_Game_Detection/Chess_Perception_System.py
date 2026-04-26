"""
Chess_Perception_System.py
=============================

VERSION 8.0 - SELF-HEALING FSM + POST-ACTION VERIFICATION

═══════════════════════════════════════════════════════════════
ROOT CAUSE ANALYSIS
═══════════════════════════════════════════════════════════════

PROBLEM A - NOT_SYNCED (TAMPERED) becomes dead-end:
    ROOT CAUSE: The game loop (Test_13) does `continue` when is_board_tampered()
    returns True. This skips process_camera_frame_enhanced(), meaning
    process_frame() is NEVER called → recovery logic at line 315 is unreachable.

    The state machine DOES have recovery (synced_frames counting),
    but the CALLER prevents it from running.

PROBLEM B - Bot move never acknowledged:
    ROOT CAUSE: After unfreeze, expected_state is rebuilt from self.board
    (which already has the bot move pushed). Camera captures too early
    (arm still settling), or single-frame check fails due to noise.
    Falls into NOT_SYNCED → same dead-end as Problem A.

PROBLEM C - No late consistency acceptance:
    ROOT CAUSE: Same as A. Once NOT_SYNCED, the game loop's `continue`
    prevents any re-checking.

═══════════════════════════════════════════════════════════════
SOLUTION ARCHITECTURE:
═══════════════════════════════════════════════════════════════

1. NEW FSM with no dead-end states:
    INIT → SYNCED ↔ DETECTING → CONFIRMING → MOVE_CONFIRMED
                  ↔ TRANSIENT_OCCLUSION → RECOVERY_CHECK → SYNCED
                  ↔ ROBOT_MOVING → VERIFYING_BOT_MOVE → SYNCED

    Every non-terminal state has a path back to SYNCED.

2. BOARD STABILITY FILTER:
    Never decide from 1 frame. Require N consecutive identical frames.

3. CONTINUOUS OBSERVATION:
    Even in "error" states, keep calling process_frame().
    The game loop must NEVER skip process_frame() based on state.

4. POST-ACTION VERIFICATION:
    Both human and bot moves go through verification with timeout + retry.

5. LATE CONSISTENCY ACCEPTANCE:
    In any "bad" state, if board matches expected → auto-recover.

═══════════════════════════════════════════════════════════════

Author: Chess Robot Project
Version: 8.0 - Self-Healing FSM
"""

import chess
import numpy as np
import cv2
import time
import threading
import traceback
import sys
import os
from enum import Enum, auto
from collections import deque
from typing import Optional, List, Dict, Tuple, Callable, Any
from copy import deepcopy

# Camera settings

from path_config import PROJECT_PATH

CAMERA_SETTINGS_MODULE_PATH = f"{PROJECT_PATH}/Test_Computer_Vision/Camera_Setting"
sys.path.append(CAMERA_SETTINGS_MODULE_PATH)

# Import Camera Settings Manager
try:
    # Try to import from the standard location
    from Camera_Settings_Manager import CameraSettingsManager, CAMERA_PARAMS

    CAMERA_SETTINGS_AVAILABLE = True
except ImportError:
    print(
        "⚠️ Warning: Camera_Settings_Manager not found. Camera settings features disabled."
    )
    CAMERA_SETTINGS_AVAILABLE = False


# =============================================================================
# SAFE CAMERA SETTINGS WRAPPER
# =============================================================================


class SafeCameraSettingsManager:
    """
    Wrapper around CameraSettingsManager to handle errors gracefully.
    This prevents crashes when camera object doesn't have expected methods.
    """

    def __init__(self, camera_cap):
        self.manager = None
        self.control_window = None

        if not CAMERA_SETTINGS_AVAILABLE:
            return

        try:
            # Verify it's a valid VideoCapture object
            if camera_cap is None:
                print("⚠️ Camera capture is None")
                return

            if not hasattr(camera_cap, "isOpened") or not callable(camera_cap.isOpened):
                print(f"⚠️ Camera object missing isOpened method: {type(camera_cap)}")
                return

            if not camera_cap.isOpened():
                print("⚠️ Camera is not opened")
                return

            # Create the actual manager
            self.manager = CameraSettingsManager(camera_cap)
            print("✅ SafeCameraSettingsManager initialized")

        except Exception as e:
            print(f"⚠️ Failed to initialize SafeCameraSettingsManager: {e}")
            self.manager = None

    def create_control_window(self):
        """Create control window with error handling and thread-safety.

        CRITICAL: OpenCV windows must be accessed from the thread that created them.
        If a 'Camera Settings' window already exists (e.g. from EnhancedCameraHandler
        on the main thread), we DESTROY it and recreate on the current thread.
        This ensures setTrackbarPos() won't deadlock when called from _handle_key().
        """
        if self.manager is None:
            return False

        try:
            window_name = "Camera Settings"

            # Check if window already exists (possibly from another thread)
            try:
                prop = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
                if prop >= 0:
                    # Window exists but may be on wrong thread → destroy and recreate
                    print(
                        f"⚠️ Camera Settings window already exists - recreating on camera thread"
                    )
                    try:
                        cv2.destroyWindow(window_name)
                        cv2.waitKey(1)  # Process the destroy
                    except cv2.error:
                        pass
            except cv2.error:
                # Window doesn't exist yet - safe to create
                pass

            # Check if our instance already created it
            if self.control_window is not None:
                print("⚠️ Camera Settings window already created by this instance")
                return True

            # Create new window on CURRENT thread
            print("📋 Creating Camera Settings control window on current thread...")
            self.manager.create_control_window()
            self.control_window = self.manager.control_window
            print(f"✅ Camera Settings window created: {self.control_window}")
            return True

        except Exception as e:
            print(f"❌ Error creating camera settings window: {e}")
            traceback.print_exc()
            return False

    def load_settings(self) -> bool:
        """Load settings with error handling."""
        if self.manager is None:
            return False

        try:
            return self.manager.load_settings()
        except Exception as e:
            print(f"❌ Error loading settings: {e}")
            return False

    def save_settings(self) -> bool:
        """Save settings with error handling."""
        if self.manager is None:
            return False

        try:
            return self.manager.save_settings()
        except Exception as e:
            print(f"❌ Error saving settings: {e}")
            return False

    def reset_settings(self):
        """Reset settings with error handling."""
        if self.manager is None:
            return

        try:
            self.manager.reset_settings()
        except Exception as e:
            print(f"❌ Error resetting settings: {e}")


# =============================================================================
# BOARD STATE UTILITIES
# =============================================================================


def board_to_state(board: chess.Board) -> List[List[Optional[str]]]:
    """Convert python-chess Board to 8x8 state array."""
    state = [[None] * 8 for _ in range(8)]
    for square, piece in board.piece_map().items():
        col = chess.square_file(square)
        row = 7 - chess.square_rank(square)
        state[row][col] = piece.symbol()
    return state


def apply_move_to_state(
    state: List[List[Optional[str]]], move: chess.Move, board: chess.Board
) -> List[List[Optional[str]]]:
    """Apply a move to state and return new state."""
    new_state = deepcopy(state)

    from_row = 7 - chess.square_rank(move.from_square)
    from_col = chess.square_file(move.from_square)
    to_row = 7 - chess.square_rank(move.to_square)
    to_col = chess.square_file(move.to_square)

    piece = new_state[from_row][from_col]

    # Handle castling
    if piece and piece.lower() == "k" and abs(from_col - to_col) == 2:
        new_state[to_row][to_col] = piece
        new_state[from_row][from_col] = None
        if to_col > from_col:
            rook = new_state[from_row][7]
            new_state[from_row][7] = None
            new_state[from_row][5] = rook
        else:
            rook = new_state[from_row][0]
            new_state[from_row][0] = None
            new_state[from_row][3] = rook
    elif (
        piece
        and piece.lower() == "p"
        and from_col != to_col
        and new_state[to_row][to_col] is None
    ):
        # En passant
        new_state[to_row][to_col] = piece
        new_state[from_row][from_col] = None
        new_state[from_row][to_col] = None
    elif move.promotion:
        promo_piece = chess.piece_symbol(move.promotion)
        if piece and piece.isupper():
            promo_piece = promo_piece.upper()
        new_state[to_row][to_col] = promo_piece
        new_state[from_row][from_col] = None
    else:
        new_state[to_row][to_col] = piece
        new_state[from_row][from_col] = None

    return new_state


def count_differences(state1, state2) -> int:
    if state1 is None or state2 is None:
        return 64
    count = 0
    for row in range(8):
        for col in range(8):
            if state1[row][col] != state2[row][col]:
                count += 1
    return count


def get_differences(state1, state2) -> Dict[str, Tuple[Optional[str], Optional[str]]]:
    diffs = {}
    for row in range(8):
        for col in range(8):
            p1 = state1[row][col] if state1 else None
            p2 = state2[row][col] if state2 else None
            if p1 != p2:
                sq = chess.square_name(chess.square(col, 7 - row))
                diffs[sq] = (p1, p2)
    return diffs


def classify_changes(diffs: Dict) -> Tuple[List, List, List]:
    disappeared = []
    appeared = []
    replaced = []

    for square_name, (before, after) in diffs.items():
        if before and not after:
            disappeared.append(square_name)
        elif not before and after:
            appeared.append(square_name)
        elif before and after and before != after:
            replaced.append(square_name)

    return disappeared, appeared, replaced


def states_equal(state1, state2) -> bool:
    """Check if two board states are identical."""
    if state1 is None or state2 is None:
        return state1 is state2
    for row in range(8):
        for col in range(8):
            if state1[row][col] != state2[row][col]:
                return False
    return True


# =============================================================================
# STRICT MOVE DETECTOR (unchanged)
# =============================================================================


class StrictMoveDetector:
    def __init__(self, board: chess.Board, debug: bool = True):
        self.board = board
        self.debug = debug

    def update_board(self, board: chess.Board):
        self.board = board

    def detect_move(
        self,
        expected_state: List[List[Optional[str]]],
        camera_state: List[List[Optional[str]]],
        player_color: chess.Color,
    ) -> Optional[chess.Move]:
        diffs = get_differences(expected_state, camera_state)
        num_diffs = len(diffs)

        if num_diffs == 0:
            return None

        if self.debug:
            disappeared, appeared, replaced = classify_changes(diffs)
            print(f"  🔍 Detected {num_diffs} changes: {list(diffs.keys())}")
            if disappeared:
                print(f"    - Disappeared: {disappeared}")
            if appeared:
                print(f"    - Appeared: {appeared}")
            if replaced:
                print(f"    - Replaced: {replaced}")

        for move in self.board.legal_moves:
            piece = self.board.piece_at(move.from_square)
            if piece is None or piece.color != player_color:
                continue

            simulated = apply_move_to_state(expected_state, move, self.board)

            if count_differences(simulated, camera_state) == 0:
                if self.debug:
                    print(f"  ✅ Exact match: {move.uci()}")
                return move

        if self.debug:
            print(f"  ⏳ No exact match yet (waiting for complete move)")
        return None


# =============================================================================
# BOARD STABILITY FILTER (NEW - multi-frame board stability)
# =============================================================================


class BoardStabilityFilter:
    """
    Determines if the board state is physically stable by requiring
    N consecutive identical camera readings.

    This replaces single-frame decisions and prevents false triggers
    from hand occlusion, camera noise, or arm vibration.
    """

    def __init__(self, required_stable_frames: int = 3):
        self.required = required_stable_frames
        self.history: deque = deque(maxlen=required_stable_frames + 2)
        self.consecutive_stable = 0
        self.last_stable_state: Optional[List[List[Optional[str]]]] = None

    def add_frame(self, camera_state: List[List[Optional[str]]]) -> bool:
        """
        Add a new camera frame observation.
        Returns True if board has been stable for N consecutive frames.
        """
        if not self.history:
            self.history.append(camera_state)
            self.consecutive_stable = 1
            return False

        prev = self.history[-1]
        if states_equal(prev, camera_state):
            self.consecutive_stable += 1
        else:
            self.consecutive_stable = 1

        self.history.append(camera_state)

        if self.consecutive_stable >= self.required:
            self.last_stable_state = deepcopy(camera_state)
            return True

        return False

    def get_stable_state(self) -> Optional[List[List[Optional[str]]]]:
        """Return the last confirmed stable state, or None."""
        return self.last_stable_state

    def reset(self):
        self.history.clear()
        self.consecutive_stable = 0
        # Don't clear last_stable_state - it's still valid historical data


# =============================================================================
# MOVE STABILITY TRACKER
# =============================================================================


class StabilityTracker:
    def __init__(self, required_stable_frames: int = 3):
        self.required = required_stable_frames
        self.current_move: Optional[str] = None
        self.stable_count: int = 0
        self.debug = True

    def add_observation(self, move: Optional[chess.Move]) -> bool:
        move_key = move.uci() if move else None

        if move_key == self.current_move and move_key is not None:
            self.stable_count += 1
            if self.debug and self.stable_count > 1:
                print(
                    f"  📊 Stability: {move_key} ({self.stable_count}/{self.required})"
                )
        else:
            self.current_move = move_key
            self.stable_count = 1 if move_key else 0

        if self.stable_count >= self.required and self.current_move:
            if self.debug:
                print(f"  🎯 STABLE: {self.current_move} ({self.stable_count}x)")
            return True

        return False

    def reset(self):
        self.current_move = None
        self.stable_count = 0

    def get_current(self) -> Tuple[Optional[str], int]:
        return self.current_move, self.stable_count


# =============================================================================
# SYNC STATUS - NEW FSM STATES
# =============================================================================


class SyncStatus(Enum):
    """
    FSM States - NO DEAD-ENDS

    Every state has a path back to SYNCED.

    State Transition Diagram:
    ─────────────────────────────────────────────

    INITIALIZING ──→ SYNCED
                       ↕
                     DETECTING ──→ CONFIRMING ──→ MOVE_CONFIRMED ──→ SYNCED
                       ↕                ↕
                     TRANSIENT_OCCLUSION ──→ RECOVERY_CHECK ──→ SYNCED
                       ↕
                     ROBOT_MOVING ──→ VERIFYING_BOT_MOVE ──→ SYNCED
                                          ↕
                                        RECOVERY_CHECK ──→ SYNCED

    GLOBAL RULE: From ANY state (except ROBOT_MOVING),
                 if board is stable AND matches expected → SYNCED
    ─────────────────────────────────────────────
    """

    INITIALIZING = auto()
    SYNCED = auto()
    DETECTING = auto()  # Differences detected, looking for valid move
    CONFIRMING = auto()  # Move candidate found, confirming stability
    MOVE_CONFIRMED = auto()  # Move confirmed (transient, returns to SYNCED)
    TRANSIENT_OCCLUSION = (
        auto()
    )  # Hand/object blocking camera (replaces NOT_SYNCED entry)
    RECOVERY_CHECK = auto()  # Board changed, checking if it returns to valid state
    ROBOT_MOVING = auto()  # Robot arm in motion, perception frozen
    VERIFYING_BOT_MOVE = auto()  # Robot done, verifying the board matches expected


# =============================================================================
# CHESS PERCEPTION STATE MACHINE
# =============================================================================


class ChessPerceptionStateMachine:
    """
    Self-Healing FSM with Post-Action Verification

    DESIGN PRINCIPLES:
    1. NO state is a dead-end - every state has recovery path
    2. Board stability determined across multiple frames (BoardStabilityFilter)
    3. Human and robot moves both have post-action verification
    4. System self-heals when board returns to valid state
    5. CALLER must ALWAYS call process_frame() regardless of current state

    KEY DIFFERENCE:
    - V7.3: Game loop skips process_frame() when NOT_SYNCED → stuck forever
    - V8.0: process_frame() handles ALL states internally, always callable
    """

    # ── Timing Constants ──
    REQUIRED_STABLE_FRAMES = 3  # Frames to confirm board stability
    BOARD_STABILITY_FRAMES = 3  # Frames for BoardStabilityFilter
    DETECTING_TIMEOUT = 2.5  # Seconds before giving up on move detection
    OCCLUSION_GRACE_PERIOD = 1.0  # Seconds to tolerate high-diff (hand over board)
    RECOVERY_TIMEOUT = 15.0  # Seconds to wait for board restoration
    BOT_VERIFY_TIMEOUT = 10.0  # Seconds to verify bot move
    BOT_MOVE_TOLERANCE = 1  # Allow 1 diff due to camera noise
    SYNCED_FRAMES_REQUIRED = 2  # Consecutive synced frames to confirm
    STATUS_PRINT_INTERVAL = 5.0  # Periodic status log interval

    def __init__(self, board: chess.Board):
        self.board = board

        # ── Sub-components ──
        self.move_detector = StrictMoveDetector(board, debug=True)
        self.stability_tracker = StabilityTracker(self.REQUIRED_STABLE_FRAMES)
        self.board_stability = BoardStabilityFilter(self.BOARD_STABILITY_FRAMES)

        # ── FSM State ──
        self.current_state = SyncStatus.INITIALIZING
        self.expected_state: Optional[List[List[Optional[str]]]] = None
        self.pending_bot_move: Optional[chess.Move] = None
        self.confirmed_move: Optional[chess.Move] = None

        # ── Tracking Variables ──
        self.last_num_diffs = 0
        self.state_enter_time = time.time()
        self._frame_counter = 0
        self._last_status_print = 0
        self.synced_frames = 0

        # ── State-specific timers ──
        self.detecting_start_time = 0
        self.occlusion_start_time = 0
        self.recovery_start_time = 0
        self.bot_verify_start_time = 0

        # ── Expected state after bot move (for verification) ──
        self.expected_after_bot: Optional[List[List[Optional[str]]]] = None

        # ── Callbacks ──
        self.on_state_change: Optional[Callable] = None
        self.debug_mode = True

    # ─────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────

    def update_board(self, board: chess.Board):
        """Update the chess engine board reference."""
        self.board = board
        self.expected_state = board_to_state(board)
        self.move_detector.update_board(board)

    def process_frame(
        self,
        camera_state: Optional[List[List[Optional[str]]]],
        player_color: chess.Color,
        hand_detected: bool = False,
    ) -> Optional[chess.Move]:
        """
        ╔══════════════════════════════════════════════════════════════╗
        ║  CRITICAL: This method must be called EVERY frame,         ║
        ║  regardless of the current state.                          ║
        ║                                                            ║
        ║  The game loop must NEVER skip this call based on          ║
        ║  is_board_tampered() or any other state check.             ║
        ║                                                            ║
        ║  All recovery logic lives inside this method.              ║
        ╚══════════════════════════════════════════════════════════════╝

        Returns: confirmed chess.Move if player move detected, else None
        """
        self._frame_counter += 1

        if camera_state is None:
            return None

        # ── Initialize on first frame ──
        if self.expected_state is None:
            self.expected_state = board_to_state(self.board)
            self._transition_to(SyncStatus.SYNCED)
            self._log("✅ Initialized")
            return None

        # ── ROBOT_MOVING: completely frozen, ignore everything ──
        if self.current_state == SyncStatus.ROBOT_MOVING:
            return None

        # ── Compute diffs against expected game state ──
        num_diffs = count_differences(self.expected_state, camera_state)
        self.last_num_diffs = num_diffs
        board_is_stable = self.board_stability.add_frame(camera_state)

        self._periodic_status(num_diffs, board_is_stable)

        # ════════════════════════════════════════════════════════════
        # GLOBAL RECOVERY RULE (highest priority, checked every frame)
        # If board is stable AND matches expected → recover to SYNCED
        # This is the self-healing mechanism.
        # ════════════════════════════════════════════════════════════
        if num_diffs == 0:
            self.synced_frames += 1
            if self.synced_frames >= self.SYNCED_FRAMES_REQUIRED:
                return self._handle_global_recovery()
            return None
        else:
            self.synced_frames = 0

        # ════════════════════════════════════════════════════════════
        # STATE-SPECIFIC HANDLERS
        # ════════════════════════════════════════════════════════════

        if self.current_state == SyncStatus.SYNCED:
            return self._handle_synced(
                num_diffs, camera_state, player_color, hand_detected
            )

        elif self.current_state == SyncStatus.DETECTING:
            return self._handle_detecting(num_diffs, camera_state, player_color)

        elif self.current_state == SyncStatus.CONFIRMING:
            return self._handle_confirming(num_diffs, camera_state, player_color)

        elif self.current_state == SyncStatus.TRANSIENT_OCCLUSION:
            return self._handle_transient_occlusion(
                num_diffs, camera_state, player_color, board_is_stable
            )

        elif self.current_state == SyncStatus.RECOVERY_CHECK:
            return self._handle_recovery_check(
                num_diffs, camera_state, player_color, board_is_stable
            )

        elif self.current_state == SyncStatus.VERIFYING_BOT_MOVE:
            return self._handle_verifying_bot_move(
                num_diffs, camera_state, board_is_stable
            )

        return None

    # ─────────────────────────────────────────────
    # GLOBAL RECOVERY (called when num_diffs == 0 for N frames)
    # ─────────────────────────────────────────────

    def _handle_global_recovery(self) -> Optional[chess.Move]:
        """
        Board matches expected state for SYNCED_FRAMES_REQUIRED consecutive frames.
        Recover to SYNCED from whatever state we're in.
        """
        prev_state = self.current_state

        if prev_state == SyncStatus.VERIFYING_BOT_MOVE:
            self._log(
                f"✅ Bot move {self.pending_bot_move} VERIFIED (board matches expected)"
            )
            print(f"\n✅ Bot move {self.pending_bot_move} executed and verified!")
            self.pending_bot_move = None
            self.expected_after_bot = None
            self._transition_to(SyncStatus.SYNCED)
            return None

        if prev_state == SyncStatus.RECOVERY_CHECK:
            self._log("✅ Board RESTORED to valid state!")
            print("\n✅ Board RESTORED! Game continues.")
            self._transition_to(SyncStatus.SYNCED)
            return None

        if prev_state == SyncStatus.TRANSIENT_OCCLUSION:
            self._log("✅ Occlusion cleared, board intact")
            self._transition_to(SyncStatus.SYNCED)
            return None

        if prev_state == SyncStatus.DETECTING:
            self._log("↩️ Move cancelled (board returned to original)")
            self.stability_tracker.reset()
            self._transition_to(SyncStatus.SYNCED)
            return None

        if prev_state == SyncStatus.CONFIRMING:
            self._log("↩️ Move cancelled during confirmation")
            self.stability_tracker.reset()
            self._transition_to(SyncStatus.SYNCED)
            return None

        if prev_state != SyncStatus.SYNCED:
            self._log(f"✅ Recovered from {prev_state.name} → SYNCED")
            self.stability_tracker.reset()
            self._transition_to(SyncStatus.SYNCED)

        return None

    # ─────────────────────────────────────────────
    # STATE: SYNCED (board matches, waiting for changes)
    # ─────────────────────────────────────────────

    def _handle_synced(self, num_diffs, camera_state, player_color, hand_detected):
        """Board was synced, now we see differences."""

        # If many squares differ suddenly → likely hand occlusion
        if num_diffs >= 6 or hand_detected:
            self._transition_to(SyncStatus.TRANSIENT_OCCLUSION)
            self.occlusion_start_time = time.time()
            self._log(f"🖐️ Possible hand occlusion ({num_diffs} diffs)")
            return None

        # Small number of diffs → potential move in progress
        self._transition_to(SyncStatus.DETECTING)
        self.detecting_start_time = time.time()
        return self._try_detect_move(camera_state, player_color)

    # ─────────────────────────────────────────────
    # STATE: DETECTING (looking for a valid move)
    # ─────────────────────────────────────────────

    def _handle_detecting(self, num_diffs, camera_state, player_color):
        """We see differences and are trying to match a legal move."""

        # If diffs suddenly spike → hand came back
        if num_diffs >= 8:
            self._transition_to(SyncStatus.TRANSIENT_OCCLUSION)
            self.occlusion_start_time = time.time()
            self.stability_tracker.reset()
            self._log(f"🖐️ Occlusion during detection ({num_diffs} diffs)")
            return None

        result = self._try_detect_move(camera_state, player_color)
        if result:
            return result

        # Check timeout
        elapsed = time.time() - self.detecting_start_time
        if elapsed > self.DETECTING_TIMEOUT:
            self._log(f"⏰ Detection timeout ({num_diffs} diffs, no valid move)")
            self._transition_to(SyncStatus.RECOVERY_CHECK)
            self.recovery_start_time = time.time()
            self.stability_tracker.reset()
            print(
                f"🔄 Board mismatch ({num_diffs} diffs). Waiting for board restoration..."
            )
            return None

        return None

    # ─────────────────────────────────────────────
    # STATE: CONFIRMING (candidate move, checking stability)
    # ─────────────────────────────────────────────

    def _handle_confirming(self, num_diffs, camera_state, player_color):
        """We have a move candidate, confirming it's stable."""
        result = self._try_detect_move(camera_state, player_color)
        if result:
            return result

        # Move disappeared during confirmation → back to detecting
        self._transition_to(SyncStatus.DETECTING)
        self.detecting_start_time = time.time()
        return None

    # ─────────────────────────────────────────────
    # STATE: TRANSIENT_OCCLUSION (hand/object blocking view)
    # ─────────────────────────────────────────────

    def _handle_transient_occlusion(
        self, num_diffs, camera_state, player_color, board_is_stable
    ):
        """
        High diff count, likely hand blocking camera.
        Wait for stability, then decide what happened.

        This replaces the old NOT_SYNCED dead-end.
        """
        elapsed = time.time() - self.occlusion_start_time

        # If board becomes stable with reasonable diffs → try move detection
        if board_is_stable and num_diffs <= 4:
            self._log(f"Board stabilized after occlusion ({num_diffs} diffs)")
            self._transition_to(SyncStatus.DETECTING)
            self.detecting_start_time = time.time()
            return self._try_detect_move(camera_state, player_color)

        # If occlusion lasts too long → move to recovery check
        if elapsed > self.OCCLUSION_GRACE_PERIOD and board_is_stable:
            self._log(f"Occlusion cleared but board mismatched ({num_diffs} diffs)")
            self._transition_to(SyncStatus.RECOVERY_CHECK)
            self.recovery_start_time = time.time()
            return None

        # Still occluded, keep waiting
        return None

    # ─────────────────────────────────────────────
    # STATE: RECOVERY_CHECK (board doesn't match, waiting for fix)
    # ─────────────────────────────────────────────

    def _handle_recovery_check(
        self, num_diffs, camera_state, player_color, board_is_stable
    ):
        """
        Board doesn't match expected state.
        KEEP OBSERVING - if board returns to expected state → auto-recover.
        Also try to detect valid moves (maybe player just moved).
        Never stop checking.
        """
        elapsed = time.time() - self.recovery_start_time

        # Try move detection even in recovery (player might be making a valid move)
        if board_is_stable and num_diffs <= 4:
            detected = self.move_detector.detect_move(
                self.expected_state, camera_state, player_color
            )
            if detected:
                is_stable = self.stability_tracker.add_observation(detected)
                if is_stable:
                    self._log(f"✅ Valid move detected during recovery: {detected}")
                    self.confirmed_move = detected
                    self._transition_to(SyncStatus.MOVE_CONFIRMED)
                    self._print_move_confirmed(detected)
                    return detected

        # Log periodic status
        if elapsed > self.RECOVERY_TIMEOUT:
            # Don't give up - just log a warning
            if self._frame_counter % 150 == 0:
                print(
                    f"⚠️ Board still mismatched ({num_diffs} diffs) for {elapsed:.0f}s. "
                    f"Restore board or press [C] to recalibrate."
                )

        return None

    # ─────────────────────────────────────────────
    # STATE: VERIFYING_BOT_MOVE (robot finished, checking result)
    # ─────────────────────────────────────────────

    def _handle_verifying_bot_move(self, num_diffs, camera_state, board_is_stable):
        """
        Robot arm finished moving. Verify the board matches expected state.

        Uses tolerance for minor camera noise (BOT_MOVE_TOLERANCE).
        Has timeout but doesn't permanently fail.
        """
        elapsed = time.time() - self.bot_verify_start_time

        # Check with tolerance (1 diff allowed for noise)
        if num_diffs <= self.BOT_MOVE_TOLERANCE:
            self.synced_frames += 1
            if self.synced_frames >= self.SYNCED_FRAMES_REQUIRED:
                self._log(
                    f"✅ Bot move {self.pending_bot_move} verified! "
                    f"({num_diffs} minor diffs)"
                )
                print(f"\n✅ Bot move {self.pending_bot_move} executed and verified!")
                self.pending_bot_move = None
                self.expected_after_bot = None
                self._transition_to(SyncStatus.SYNCED)
            return None
        else:
            self.synced_frames = 0

        # If stable but wrong → maybe arm missed, enter recovery
        if board_is_stable and elapsed > 3.0:
            self._log(
                f"⚠️ Bot move verification: board stable but {num_diffs} diffs "
                f"after {elapsed:.1f}s"
            )

        if elapsed > self.BOT_VERIFY_TIMEOUT:
            self._log(f"⏰ Bot move verification timeout ({num_diffs} diffs)")
            print(
                f"⚠️ Bot move {self.pending_bot_move} not confirmed after "
                f"{self.BOT_VERIFY_TIMEOUT}s. Entering recovery..."
            )
            # Don't clear pending_bot_move - recovery might still detect it
            self._transition_to(SyncStatus.RECOVERY_CHECK)
            self.recovery_start_time = time.time()

        return None

    # ─────────────────────────────────────────────
    # MOVE DETECTION HELPER
    # ─────────────────────────────────────────────

    def _try_detect_move(self, camera_state, player_color) -> Optional[chess.Move]:
        """Try to detect and confirm a legal move."""
        detected_move = self.move_detector.detect_move(
            self.expected_state, camera_state, player_color
        )

        if detected_move:
            if self.current_state == SyncStatus.SYNCED:
                self._transition_to(SyncStatus.DETECTING)

            is_stable = self.stability_tracker.add_observation(detected_move)

            if is_stable:
                self.confirmed_move = detected_move
                self._transition_to(SyncStatus.MOVE_CONFIRMED)
                self._print_move_confirmed(detected_move)
                return detected_move
            else:
                if self.current_state != SyncStatus.CONFIRMING:
                    self._transition_to(SyncStatus.CONFIRMING)
                return None
        else:
            self.stability_tracker.reset()
            return None

    # ─────────────────────────────────────────────
    # ROBOT CONTROL INTERFACE
    # ─────────────────────────────────────────────

    def freeze_for_robot(self):
        """Freeze perception while robot arm is moving."""
        self._transition_to(SyncStatus.ROBOT_MOVING)
        self.stability_tracker.reset()
        self.board_stability.reset()
        self._log("🔒 Perception FROZEN for robot motion")

    def unfreeze_and_verify_bot_move(
        self,
        new_camera_state: List[List[Optional[str]]],
        bot_move: Optional[chess.Move] = None,
    ):
        """
        Unfreeze after robot motion and start verification.

        Args:
            new_camera_state: Current camera reading
            bot_move: The move the robot was supposed to execute
        """
        self.stability_tracker.reset()
        self.board_stability.reset()
        self.synced_frames = 0

        # Expected state already reflects the bot's move (board was pushed)
        self.expected_state = board_to_state(self.board)

        num_diffs = count_differences(self.expected_state, new_camera_state)

        if bot_move:
            self.pending_bot_move = bot_move

            if num_diffs <= self.BOT_MOVE_TOLERANCE:
                # Immediate verification success
                self._log(f"🔓 UNFROZEN - Bot move {bot_move} immediately verified!")
                print(f"✅ Bot move {bot_move} verified!")
                self.pending_bot_move = None
                self._transition_to(SyncStatus.SYNCED)
            else:
                # Need to wait for board to settle
                self._transition_to(SyncStatus.VERIFYING_BOT_MOVE)
                self.bot_verify_start_time = time.time()
                self._log(f"🔓 UNFROZEN - Verifying {bot_move} ({num_diffs} diffs)")
                print(f"🔄 Verifying bot move: {bot_move} ({num_diffs} diffs)...")
        else:
            if num_diffs == 0:
                self._transition_to(SyncStatus.SYNCED)
                self._log("🔓 UNFROZEN - SYNCED")
            else:
                # Board doesn't match but no bot move expected → recovery
                self._transition_to(SyncStatus.RECOVERY_CHECK)
                self.recovery_start_time = time.time()
                self._log(f"🔓 UNFROZEN - Recovery needed ({num_diffs} diffs)")
                print(
                    f"🔄 Board mismatch ({num_diffs} diffs). Waiting for restoration..."
                )

    def force_recalibrate(self, camera_state: List[List[Optional[str]]]):
        """Force recalibration - resets everything to current state."""
        self.expected_state = board_to_state(self.board)
        self.pending_bot_move = None
        self.expected_after_bot = None
        self.stability_tracker.reset()
        self.board_stability.reset()
        self.synced_frames = 0

        num_diffs = count_differences(self.expected_state, camera_state)

        if num_diffs == 0:
            self._transition_to(SyncStatus.SYNCED)
            print("\n╔" + "═" * 52 + "╗")
            print(f"║ 🔄 RECALIBRATED - SYNCED".ljust(53) + "║")
            print(f"║    Camera matches game state".ljust(53) + "║")
            print("╚" + "═" * 52 + "╝\n")
        else:
            self._transition_to(SyncStatus.RECOVERY_CHECK)
            self.recovery_start_time = time.time()
            print("\n╔" + "═" * 52 + "╗")
            print(f"║ 🔄 RECALIBRATED - RECOVERY MODE".ljust(53) + "║")
            print(f"║    {num_diffs} pieces differ from game state".ljust(53) + "║")
            print(f"║    ⚠️ Arrange board to match game!".ljust(53) + "║")
            print("╚" + "═" * 52 + "╝\n")

    # ─────────────────────────────────────────────
    # STATUS QUERIES
    # ─────────────────────────────────────────────

    def get_status(self) -> Dict:
        move, count = self.stability_tracker.get_current()
        return {
            "state": self.current_state.name,
            "num_diffs": self.last_num_diffs,
            "pending_bot_move": (
                self.pending_bot_move.uci() if self.pending_bot_move else None
            ),
            "detecting_move": move,
            "stability_count": count,
            "synced_frames": self.synced_frames,
            "board_stable": self.board_stability.consecutive_stable
            >= self.BOARD_STABILITY_FRAMES,
        }

    def is_frozen(self) -> bool:
        return self.current_state == SyncStatus.ROBOT_MOVING

    def is_waiting_bot(self) -> bool:
        return self.current_state == SyncStatus.VERIFYING_BOT_MOVE

    def is_board_tampered(self) -> bool:
        """
        This now returns True for RECOVERY_CHECK state,
        but the CALLER must still call process_frame() even when True.
        This is only for UI display purposes.
        """
        return self.current_state == SyncStatus.RECOVERY_CHECK

    def is_recovering(self) -> bool:
        """Check if system is in any recovery/transient state."""
        return self.current_state in (
            SyncStatus.TRANSIENT_OCCLUSION,
            SyncStatus.RECOVERY_CHECK,
            SyncStatus.VERIFYING_BOT_MOVE,
        )

    def needs_player_attention(self) -> bool:
        """Check if player needs to fix something on the board."""
        return (
            self.current_state == SyncStatus.RECOVERY_CHECK
            and (time.time() - self.recovery_start_time) > 5.0
        )

    # ─────────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────────

    def _transition_to(self, new_state: SyncStatus):
        old_state = self.current_state
        self.current_state = new_state
        self.state_enter_time = time.time()

        if new_state == SyncStatus.DETECTING:
            self.detecting_start_time = time.time()

        if new_state == SyncStatus.SYNCED:
            self.synced_frames = 0

        self._log(f"State: {old_state.name} → {new_state.name}")

        if self.on_state_change:
            self.on_state_change(old_state, new_state)

    def _log(self, message: str):
        if self.debug_mode:
            print(f"📍 [Perception] {message}")

    def _print_move_confirmed(self, move):
        print("")
        print("╔" + "═" * 52 + "╗")
        print(f"║ ✅ MOVE CONFIRMED: {move}".ljust(53) + "║")
        print(f"║    UI status will be updated".ljust(53) + "║")
        print("╚" + "═" * 52 + "╝")
        print("")

    def _periodic_status(self, num_diffs: int, board_stable: bool):
        now = time.time()
        if now - self._last_status_print < self.STATUS_PRINT_INTERVAL:
            return

        self._last_status_print = now

        state = self.current_state
        stability = "STABLE" if board_stable else "UNSTABLE"

        if state == SyncStatus.SYNCED and num_diffs == 0:
            sync_text = "SYNCED (0 diffs)"
            status_text = "✅ Camera matches game state"
        elif state == SyncStatus.VERIFYING_BOT_MOVE:
            elapsed = time.time() - self.bot_verify_start_time
            sync_text = f"VERIFYING_BOT ({num_diffs} diffs)"
            status_text = f"🔄 Verifying: {self.pending_bot_move} ({elapsed:.1f}s)"
        elif state == SyncStatus.TRANSIENT_OCCLUSION:
            elapsed = time.time() - self.occlusion_start_time
            sync_text = f"OCCLUSION ({num_diffs} diffs)"
            status_text = f"🖐️ Hand/occlusion detected ({elapsed:.1f}s)"
        elif state == SyncStatus.RECOVERY_CHECK:
            elapsed = time.time() - self.recovery_start_time
            sync_text = f"RECOVERY ({num_diffs} diffs)"
            status_text = f"🔄 Waiting for board restoration ({elapsed:.0f}s)"
        elif state == SyncStatus.DETECTING:
            elapsed = time.time() - self.detecting_start_time
            remaining = max(0, self.DETECTING_TIMEOUT - elapsed)
            sync_text = f"DETECTING ({num_diffs} diffs)"
            status_text = f"🔄 Complete move within {remaining:.1f}s..."
        elif state == SyncStatus.CONFIRMING:
            move, count = self.stability_tracker.get_current()
            sync_text = f"CONFIRMING ({num_diffs} diffs)"
            status_text = (
                f"🔄 Confirming {move}... ({count}/{self.REQUIRED_STABLE_FRAMES})"
            )
        else:
            sync_text = f"{state.name} ({num_diffs} diffs)"
            status_text = "🔄 Processing..."

        print("")
        print("╔" + "═" * 58 + "╗")
        print(f"║ 📊 PERCEPTION STATUS (frame #{self._frame_counter})".ljust(58) + "║")
        print("╠" + "═" * 58 + "╣")
        print(f"║   State: {state.name}".ljust(59) + "║")
        print(f"║   Sync: {sync_text}".ljust(59) + "║")
        print(f"║   Board: {stability}".ljust(59) + "║")
        print(f"║   {status_text}".ljust(58) + "║")
        print("╚" + "═" * 58 + "╝")
        print("")


# =============================================================================
# CAMERA WINDOW MANAGER (omitted for brevity)
# =============================================================================


class CameraWindowManager:
    def __init__(
        self, vision_system, window_name: str = "Chess Camera - Press C to Calibrate"
    ):
        self.vision_system = vision_system
        self.window_name = window_name

        self.running = False
        self.thread: Optional[threading.Thread] = None

        self.show_grid = True
        self.show_pieces = True
        self.show_aruco = True
        self.show_status = True
        self.show_crop_preview = False  # Toggle by key O

        self.current_frame = None
        self.fps = 0
        self.last_fps_time = time.time()
        self.frame_count = 0

        self.status_message = ""
        self.status_message_time = 0
        self.status_message_duration = 3.0
        self.sync_status = ""

        self.on_calibration_success: Optional[Callable] = None
        self.on_calibration_fail: Optional[Callable] = None
        self.on_window_close: Optional[Callable] = None

        # Initialize Camera Settings Manager if available
        self.camera_settings_manager: Optional[SafeCameraSettingsManager] = None
        if CAMERA_SETTINGS_AVAILABLE and hasattr(vision_system, "camera"):
            try:
                # Get the actual cv2.VideoCapture object
                camera_cap = None

                # Try different ways to get VideoCapture object
                if hasattr(vision_system.camera, "cap"):
                    # If camera is a wrapper (like EnhancedCameraHandler)
                    camera_cap = vision_system.camera.cap
                    print(f"   Found camera.cap: {type(camera_cap)}")
                elif isinstance(vision_system.camera, cv2.VideoCapture):
                    # If camera is already a VideoCapture
                    camera_cap = vision_system.camera
                    print(f"   Found camera: {type(camera_cap)}")
                else:
                    print(f"⚠️ Unknown camera type: {type(vision_system.camera)}")

                # Create safe wrapper
                if camera_cap is not None:
                    self.camera_settings_manager = SafeCameraSettingsManager(camera_cap)

            except Exception as e:
                print(f"⚠️ Could not initialize Camera Settings Manager: {e}")
                traceback.print_exc()

    def start(self):
        if self.thread and self.thread.is_alive():
            return False

        # ══════════════════════════════════════════════════════════════
        # FIX: Do NOT create camera settings control window here!
        # OpenCV GUI (namedWindow, createTrackbar, setTrackbarPos) is
        # NOT thread-safe. The control window MUST be created on the
        # SAME thread that will call setTrackbarPos() later (i.e. the
        # camera loop thread). Creating it here (main thread) and then
        # calling setTrackbarPos from the daemon thread causes deadlock.
        # → Moved to _run_camera_loop() below.
        # ══════════════════════════════════════════════════════════════

        self.running = True
        self.thread = threading.Thread(
            target=self._run_camera_loop, daemon=True, name="CameraWindow"
        )
        self.thread.start()
        print("✅ Camera window thread started")
        return True

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        try:
            cv2.destroyWindow(self.window_name)
            # Also destroy Camera Settings window if it was created
            if (
                self.camera_settings_manager
                and self.camera_settings_manager.control_window
            ):
                try:
                    cv2.destroyWindow("Camera Settings")
                except cv2.error:
                    pass
            cv2.waitKey(1)
        except:
            pass
        print("✅ Camera window closed")

    def is_running(self) -> bool:
        return self.running and self.thread and self.thread.is_alive()

    def set_status_message(self, message: str, duration: float = 3.0):
        self.status_message = message
        self.status_message_time = time.time()
        self.status_message_duration = duration

    def set_sync_status(self, status: str):
        self.sync_status = status

    def _run_camera_loop(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 960, 720)

        # ══════════════════════════════════════════════════════════════
        # FIX: Create camera settings control window ON THIS THREAD.
        # All OpenCV GUI operations (createTrackbar, setTrackbarPos,
        # getWindowProperty) must happen on the same thread that owns
        # the window. Since _handle_key → load/save/reset all call
        # setTrackbarPos, the window must be created here.
        # ══════════════════════════════════════════════════════════════
        if self.camera_settings_manager:
            try:
                self.camera_settings_manager.create_control_window()
                self.camera_settings_manager.load_settings()
                print("✅ Camera settings window created on camera thread")
            except Exception as e:
                print(f"⚠️ Could not create camera settings window: {e}")

        self._print_controls()

        while self.running:
            try:
                if self.show_crop_preview:
                    # Crop preview mode — hiện full frame + khung xanh
                    if self.vision_system and self.vision_system.camera:
                        ret, raw = self.vision_system.camera.read()
                        if ret and raw is not None:
                            frame = self.vision_system.draw_crop_overlay(raw)
                            self._update_fps()
                            frame = self._add_controls_overlay(frame)
                            # Scale xuống cho vừa màn hình
                            display = cv2.resize(frame, (960, 540))
                            cv2.imshow(self.window_name, display)
                            self.current_frame = raw.copy()
                        else:
                            self._show_no_frame()
                    else:
                        self._show_no_frame()
                else:
                    # Normal mode — hiện crop với overlays
                    frame = self._get_display_frame()
                    if frame is not None:
                        self._update_fps()
                        frame = self._add_status_overlay(frame)
                        frame = self._add_controls_overlay(frame)
                        cv2.imshow(self.window_name, frame)
                        self.current_frame = frame.copy()
                    else:
                        self._show_no_frame()

                key = cv2.waitKey(30) & 0xFF
                self._handle_key(key)
            except Exception as e:
                print(f"❌ Camera window error: {e}")
                time.sleep(0.1)

        try:
            cv2.destroyWindow(self.window_name)
            # Also destroy Camera Settings window if created on this thread
            if (
                self.camera_settings_manager
                and self.camera_settings_manager.control_window
            ):
                try:
                    cv2.destroyWindow("Camera Settings")
                except cv2.error:
                    pass
        except:
            pass

    def _print_controls(self):
        print("\n" + "=" * 60)
        print("📷 CAMERA WINDOW CONTROLS:")
        print("=" * 60)
        print("  [C] - Calibrate/Recalibrate board")
        print("  [G] - Toggle grid overlay")
        print("  [P] - Toggle piece detection overlay")
        print("  [A] - Toggle ArUco markers overlay")
        print("  [X] - Save current frame")
        print("  [H] - Toggle status display")
        if self.camera_settings_manager:
            print("  --- Camera Settings ---")
            print("  [L] - Load camera settings")
            print("  [S] - Save camera settings")
            print("  [R] - Reset camera settings to defaults")
        print("  [ESC/Q] - Close window")
        print("=" * 60 + "\n")

    def _get_display_frame(self) -> Optional[np.ndarray]:
        if not self.vision_system or not self.vision_system._is_initialized:
            return None
        if not self.vision_system.camera:
            return None

        ret, frame = self.vision_system.camera.read()
        if not ret or frame is None:
            return None

        # Center crop — hiển thị và detect đều trên crop space
        crop, _, _ = self.vision_system.center_crop(frame)
        output = crop.copy()

        try:
            if (
                hasattr(self.vision_system, "board_detector")
                and self.vision_system.board_detector
            ):
                markers = (
                    self.vision_system.board_detector.aruco_detector.detect_markers(
                        crop
                    )
                )

                if self.show_aruco and markers:
                    from AruCo_Execution import ArUcoVisualizer

                    aruco_viz = ArUcoVisualizer()
                    output = aruco_viz.draw_markers(output, markers)

                if self.show_grid and self.vision_system._is_board_calibrated:
                    from Test_Chess_Board_Detection import BoardVisualizer

                    grid_cells = self.vision_system.board_detector.get_grid_cells()
                    if grid_cells:
                        board_viz = BoardVisualizer()
                        output = board_viz.draw_grid(
                            output,
                            grid_cells,
                            show_labels=True,
                            show_checkerboard=False,
                        )
        except:
            pass

        if self.show_pieces and self.vision_system._is_board_calibrated:
            try:
                pieces = self.vision_system.piece_detector.detect(crop)
                if pieces:
                    from Test_Chess_Pieces_Detection import PieceVisualizer

                    piece_viz = PieceVisualizer()
                    output = piece_viz.draw_detections(output, pieces)
            except:
                pass

        return output

    def _add_status_overlay(self, frame: np.ndarray) -> np.ndarray:
        if not self.show_status:
            return frame

        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (420, 160), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (10, 10), (420, 160), (255, 255, 255), 2)

        cv2.putText(
            frame,
            "Chess Camera - Recovery",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        if self.vision_system._is_board_calibrated:
            cal_text = "Board: CALIBRATED"
            cal_color = (0, 255, 0)
        else:
            cal_text = "Board: NOT CALIBRATED (Press C)"
            cal_color = (0, 0, 255)
        cv2.putText(
            frame, cal_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cal_color, 2
        )

        cv2.putText(
            frame,
            f"FPS: {self.fps:.1f}",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

        toggles = []
        if self.show_grid:
            toggles.append("Grid")
        if self.show_pieces:
            toggles.append("Pieces")
        if self.show_aruco:
            toggles.append("ArUco")
        cv2.putText(
            frame,
            "Show: " + ", ".join(toggles) if toggles else "Show: None",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
        )

        if self.sync_status:
            if "SYNCED" in self.sync_status and "NOT" not in self.sync_status:
                sync_color = (0, 255, 0)
            elif "NOT_SYNCED" in self.sync_status:
                sync_color = (0, 0, 255)
            elif "WAITING" in self.sync_status:
                sync_color = (0, 165, 255)
            else:
                sync_color = (0, 255, 255)
            cv2.putText(
                frame,
                self.sync_status[:45],
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                sync_color,
                2,
            )

        if (
            self.status_message
            and (time.time() - self.status_message_time) < self.status_message_duration
        ):
            cv2.putText(
                frame,
                self.status_message[:45],
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
            )

        return frame

    def _add_controls_overlay(self, frame):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 30), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Main controls
        controls_text = (
            "[C]alibrate  [G]rid  [P]ieces  [A]ruco  [O]Crop  [X]Save  [H]ide  [Q]uit"
        )

        # Add camera settings controls if available
        if self.camera_settings_manager:
            controls_text = "[C]alibrate  [G]rid  [P]ieces  [A]ruco  [O]Crop  [X]Save  [L]oad  [S]ave  [R]eset  [H]ide  [Q]uit"

        cv2.putText(
            frame,
            controls_text,
            (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )
        return frame

    def _show_no_frame(self):
        blank = np.zeros((720, 960, 3), dtype=np.uint8)
        cv2.putText(
            blank,
            "Waiting for camera...",
            (300, 350),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (100, 100, 100),
            2,
        )
        cv2.imshow(self.window_name, blank)

    def _handle_key(self, key):
        if key == ord("q") or key == ord("Q") or key == 27:
            self.running = False
            if self.on_window_close:
                self.on_window_close()
        elif key == ord("c") or key == ord("C"):
            self._do_calibration()
        elif key == ord("g") or key == ord("G"):
            self.show_grid = not self.show_grid
        elif key == ord("p") or key == ord("P"):
            self.show_pieces = not self.show_pieces
        elif key == ord("a") or key == ord("A"):
            self.show_aruco = not self.show_aruco
        elif key == ord("h") or key == ord("H"):
            self.show_status = not self.show_status
        elif key == ord("o") or key == ord("O"):
            self.show_crop_preview = not self.show_crop_preview
            mode = "CROP PREVIEW" if self.show_crop_preview else "DETECTION"
            print(f"📷 Mode: {mode}")
            self.set_status_message(f"Mode: {mode}", 2.0)
        elif key == ord("x") or key == ord("X"):
            # Save current frame (changed from 's' to 'x')
            self._save_frame()
        # Camera Settings Manager controls
        elif (key == ord("l") or key == ord("L")) and self.camera_settings_manager:
            # Load camera settings
            self._load_camera_settings()
        elif (key == ord("s") or key == ord("S")) and self.camera_settings_manager:
            # Save camera settings
            self._save_camera_settings()
        elif (key == ord("r") or key == ord("R")) and self.camera_settings_manager:
            # Reset camera settings to defaults
            self._reset_camera_settings()

    def _do_calibration(self):
        print("📷 Starting calibration...")
        try:
            if self.vision_system.calibrate_board():
                print("✅ Board calibration successful!")
                if self.on_calibration_success:
                    self.on_calibration_success()
            else:
                print("❌ Calibration failed")
                if self.on_calibration_fail:
                    self.on_calibration_fail()
        except Exception as e:
            print(f"❌ Calibration error: {e}")

    def _save_frame(self):
        if self.current_frame is not None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"chess_camera_{timestamp}.png"
            cv2.imwrite(filename, self.current_frame)
            print(f"📷 Frame saved: {filename}")
            self.set_status_message(f"Frame saved: {filename}", 3.0)

    def _load_camera_settings(self):
        """Load camera settings from file."""
        if not self.camera_settings_manager:
            self.set_status_message("⚠️ Camera settings not available", 3.0)
            return

        try:
            success = self.camera_settings_manager.load_settings()
            if success:
                print("✅ Camera settings loaded successfully")
                self.set_status_message("📥 Camera settings loaded", 3.0)
            else:
                print("⚠️ No saved camera settings found")
                self.set_status_message("⚠️ No saved settings found", 3.0)
        except Exception as e:
            print(f"❌ Error loading camera settings: {e}")
            self.set_status_message("❌ Failed to load settings", 3.0)

    def _save_camera_settings(self):
        """Save current camera settings to file."""
        if not self.camera_settings_manager:
            self.set_status_message("⚠️ Camera settings not available", 3.0)
            return

        try:
            success = self.camera_settings_manager.save_settings()
            if success:
                print("✅ Camera settings saved successfully")
                self.set_status_message("💾 Camera settings saved", 3.0)
            else:
                print("❌ Failed to save camera settings")
                self.set_status_message("❌ Failed to save settings", 3.0)
        except Exception as e:
            print(f"❌ Error saving camera settings: {e}")
            self.set_status_message("❌ Failed to save settings", 3.0)

    def _reset_camera_settings(self):
        """Reset camera settings to defaults."""
        if not self.camera_settings_manager:
            self.set_status_message("⚠️ Camera settings not available", 3.0)
            return

        try:
            self.camera_settings_manager.reset_settings()
            print("✅ Camera settings reset to defaults")
            self.set_status_message("🔄 Camera settings reset to defaults", 3.0)
        except Exception as e:
            print(f"❌ Error resetting camera settings: {e}")
            self.set_status_message("❌ Failed to reset settings", 3.0)

    def _update_fps(self):
        self.frame_count += 1
        elapsed = time.time() - self.last_fps_time
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_fps_time = time.time()


# =============================================================================
# SIMPLE HAND DETECTOR (unchanged)
# =============================================================================


class SimpleHandDetector:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.last_detection = False

    def detect(self, frame, board_mask=None) -> bool:
        return False


# =============================================================================
# ENHANCED CAMERA VISION SYSTEM
# =============================================================================


class EnhancedCameraVisionSystem:
    def __init__(
        self,
        base_vision_system,
        board: chess.Board,
        player_color: chess.Color = chess.WHITE,
    ):
        self.vision = base_vision_system
        self.board = board
        self.player_color = player_color

        self.state_machine = ChessPerceptionStateMachine(board)
        self.hand_detector = SimpleHandDetector(enabled=False)

        self.camera_window: Optional["CameraWindowManager"] = None

        self.is_frozen = False
        self.last_confirmed_move: Optional[chess.Move] = None
        self.frames_processed = 0

    def start_camera_window(self) -> bool:
        if self.camera_window and self.camera_window.is_running():
            return True
        # CameraWindowManager import would be here
        # self.camera_window = CameraWindowManager(self.vision)
        # self.camera_window.on_calibration_success = self._on_calibration_success
        # return self.camera_window.start()
        return False

    def stop_camera_window(self):
        if self.camera_window:
            self.camera_window.stop()
            self.camera_window = None

    def _on_calibration_success(self):
        self.recalibrate()

    def update_board(self, board: chess.Board):
        self.board = board
        self.state_machine.update_board(board)

    def capture_pre_bot_state(self):
        pass

    def process_frame(self) -> Optional[chess.Move]:
        """
        ╔══════════════════════════════════════════════════════════════╗
        ║  MUST be called every frame, regardless of state.          ║
        ║  Never skip this based on is_board_tampered() etc.         ║
        ╚══════════════════════════════════════════════════════════════╝
        """
        if self.is_frozen:
            return None

        self.frames_processed += 1

        board_state = self.vision.capture_board_state()
        if board_state is None:
            return None

        if self.camera_window:
            status = self._get_sync_status_string()
            self.camera_window.set_sync_status(status)

        confirmed_move = self.state_machine.process_frame(
            board_state, self.player_color, False
        )

        if confirmed_move:
            self.last_confirmed_move = confirmed_move
            if self.camera_window:
                self.camera_window.set_status_message(f"✅ {confirmed_move}", 5.0)
            return confirmed_move

        return None

    def _get_sync_status_string(self) -> str:
        state = self.state_machine.current_state
        num_diffs = self.state_machine.last_num_diffs

        if state == SyncStatus.SYNCED:
            return "✅ SYNCED (0 diffs)"
        elif state == SyncStatus.VERIFYING_BOT_MOVE:
            return f"🔄 Verifying bot move ({num_diffs} diffs)"
        elif state == SyncStatus.TRANSIENT_OCCLUSION:
            return f"🖐️ Occlusion ({num_diffs} diffs)"
        elif state == SyncStatus.RECOVERY_CHECK:
            return f"🔄 Recovery ({num_diffs} diffs)"
        elif state == SyncStatus.DETECTING:
            elapsed = time.time() - self.state_machine.detecting_start_time
            remaining = max(0, self.state_machine.DETECTING_TIMEOUT - elapsed)
            return f"🔍 DETECTING ({remaining:.1f}s)"
        elif state == SyncStatus.CONFIRMING:
            move, count = self.state_machine.stability_tracker.get_current()
            return f"🔄 Confirming {move}... ({count}/3)"
        else:
            return f"🔄 {state.name}"

    def freeze_perception(self):
        self.is_frozen = True
        self.state_machine.freeze_for_robot()

    def unfreeze_perception(self, pending_bot_move: Optional[chess.Move] = None):
        self.is_frozen = False
        self.state_machine.update_board(self.board)

        board_state = self.vision.capture_board_state()
        if board_state:
            self.state_machine.unfreeze_and_verify_bot_move(
                board_state, pending_bot_move
            )
            self.vision.last_board_state = deepcopy(board_state)

    def recalibrate(self):
        self.state_machine.update_board(self.board)

        board_state = self.vision.capture_board_state()
        if board_state:
            self.state_machine.force_recalibrate(board_state)
            self.vision.last_board_state = deepcopy(board_state)

    def is_waiting_for_bot_move(self) -> bool:
        return self.state_machine.is_waiting_bot()

    def is_board_tampered(self) -> bool:
        return self.state_machine.is_board_tampered()

    def is_recovering(self) -> bool:
        """Check if system is in any recovery state."""
        return self.state_machine.is_recovering()

    def get_pending_bot_move(self) -> Optional[chess.Move]:
        return self.state_machine.pending_bot_move

    def get_status(self) -> Dict:
        return {
            "is_frozen": self.is_frozen,
            "frames_processed": self.frames_processed,
            "last_move": (
                self.last_confirmed_move.uci() if self.last_confirmed_move else None
            ),
            "state_machine": self.state_machine.get_status(),
            "hand_detection_enabled": self.hand_detector.enabled,
            "camera_window_running": (
                self.camera_window.is_running() if self.camera_window else False
            ),
        }


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print(
        """
    ╔══════════════════════════════════════════════════════════════════╗
    ║         Chess Perception System                                  ║
    ║         SELF-HEALING FSM + POST-ACTION VERIFICATION              ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  Vertion 8.0:                                              ║
    ║    ✓ TAMPERED is now TRANSIENT (not dead-end)                    ║
    ║    ✓ Board stability: multi-frame filter (no single-frame)       ║
    ║    ✓ Bot move: post-action verification with timeout             ║
    ║    ✓ Self-healing: auto-recover when board matches expected      ║
    ║    ✓ No state is a dead-end (all states → SYNCED)                ║
    ║                                                                  ║
    ║  FSM STATES:                                                     ║
    ║    INIT → SYNCED ↔ DETECTING → CONFIRMING → MOVE_CONFIRMED       ║
    ║                  ↔ TRANSIENT_OCCLUSION → RECOVERY_CHECK          ║
    ║                  ↔ ROBOT_MOVING → VERIFYING_BOT_MOVE             ║
    ║                                                                  ║
    ║  KEY RULES:                                                      ║
    ║    1. process_frame() must be called EVERY frame                 ║
    ║    2. NEVER skip process_frame() based on state                  ║
    ║    3. num_diffs==0 for N frames → auto-SYNCED from ANY state     ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    )
