"""
Camera_Settings_Manager.py
==========================
Shared camera settings manager for chess vision system.

Features:
- Realtime camera parameter adjustment with trackbars
- Save/Load camera settings to JSON
- Autofocus toggle
- Logitech C920 optimized defaults
- Clean UI with proper sizing

Location: Place this file in:
    D:\Thesis_Chess\AI_Robot_Arm_Playing_Chess\Test_Computer_Vision\Camera_Setting\

Usage in other files:
    import sys
    sys.path.append(r"D:\Thesis_Chess\AI_Robot_Arm_Playing_Chess\Test_Computer_Vision\Camera_Setting")
    from Camera_Settings_Manager import CameraSettingsManager, EnhancedCameraHandler, CAMERA_PARAMS
"""

import cv2
import json
import os
import sys
import platform
import numpy as np
from typing import Dict, Optional, Tuple

from path_config import PROJECT_PATH

# =============================================================================
# CAMERA VISION IMPORTS (from Test_Chess_Game_Integration.py)
# =============================================================================

# Camera settings save path - THIS IS THE CENTRAL LOCATION
SAVE_PATH_CAMERA_SETTING = f"{PROJECT_PATH}/Test_Computer_Vision/Camera_Setting"
sys.path.append(SAVE_PATH_CAMERA_SETTING)
SETTINGS_FILE = "camera_settings.json"

# Camera hardware defaults
DEFAULT_CAMERA_ID = 0
DEFAULT_CAMERA_WIDTH = 1920
DEFAULT_CAMERA_HEIGHT = 1080
DEFAULT_CAMERA_FPS = 30


# =============================================================================
# CAMERA PARAMETERS (Logitech C920 ranges)
# =============================================================================

CAMERA_PARAMS = {
    "focus": {
        "prop": cv2.CAP_PROP_FOCUS,
        "min": 0,
        "max": 255,
        "default": 0,
    },
    "exposure": {
        "prop": cv2.CAP_PROP_EXPOSURE,
        "min": -13,
        "max": -1,
        "default": -4,
    },
    "brightness": {
        "prop": cv2.CAP_PROP_BRIGHTNESS,
        "min": 0,
        "max": 255,
        "default": 150,
    },
    "contrast": {
        "prop": cv2.CAP_PROP_CONTRAST,
        "min": 0,
        "max": 255,
        "default": 130,
    },
    "saturation": {
        "prop": cv2.CAP_PROP_SATURATION,
        "min": 0,
        "max": 255,
        "default": 150,
    },
    "sharpness": {
        "prop": cv2.CAP_PROP_SHARPNESS,
        "min": 0,
        "max": 255,
        "default": 200,
    },
    "gain": {
        "prop": cv2.CAP_PROP_GAIN,
        "min": 0,
        "max": 255,
        "default": 10,
    },
    "white_balance": {
        "prop": cv2.CAP_PROP_WB_TEMPERATURE,
        "min": 2000,
        "max": 7000,
        "default": 5200,
    },
}

# Display names for trackbars (shorter names for UI)
DISPLAY_NAMES = {
    "focus": "Focus",
    "exposure": "Exposure",
    "brightness": "Brightness",
    "contrast": "Contrast",
    "saturation": "Saturation",
    "sharpness": "Sharpness",
    "gain": "Gain",
    "white_balance": "WB Temp",
}


# =============================================================================
# CAMERA SETTINGS MANAGER CLASS
# =============================================================================


class CameraSettingsManager:
    """
    Manages camera settings with trackbar controls and persistence.
    """

    def __init__(
        self,
        cap: cv2.VideoCapture,
        settings_path: str = SAVE_PATH_CAMERA_SETTING,
        settings_file: str = SETTINGS_FILE,
    ):
        self.cap = cap
        self.settings_path = settings_path
        self.settings_file = settings_file
        self.settings_filepath = os.path.join(settings_path, settings_file)

        self.current_settings: Dict[str, int] = {}
        self.autofocus_enabled = False
        self.control_window: Optional[str] = None

    def create_control_window(self, window_name: str = "Camera Settings"):
        """Create OpenCV window with trackbars for camera control."""
        self.control_window = window_name

        cv2.namedWindow(self.control_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.control_window, 400, 300)

        # Create trackbars for each parameter
        for name, param in CAMERA_PARAMS.items():
            range_size = param["max"] - param["min"]
            default_pos = param["default"] - param["min"]

            display_name = DISPLAY_NAMES.get(name, name.capitalize())

            cv2.createTrackbar(
                display_name,
                self.control_window,
                default_pos,
                range_size,
                lambda x, n=name: self._on_trackbar_change(n, x),
            )

        # Apply default settings
        self._apply_defaults()

        print(f"✅ Camera control window created")

    def _on_trackbar_change(self, param_name: str, pos: int):
        """Handle trackbar value change."""
        param = CAMERA_PARAMS[param_name]
        actual_value = pos + param["min"]
        self.current_settings[param_name] = actual_value

        if self.cap is not None and self.cap.isOpened():
            self.cap.set(param["prop"], actual_value)

    def _apply_defaults(self):
        """Apply default settings to camera."""
        for name, param in CAMERA_PARAMS.items():
            self.current_settings[name] = param["default"]
            if self.cap is not None and self.cap.isOpened():
                self.cap.set(param["prop"], param["default"])

    def apply_settings(self, settings: Dict[str, int]):
        """Apply a dictionary of settings to camera."""
        for name, value in settings.items():
            if name in CAMERA_PARAMS:
                self.current_settings[name] = value
                param = CAMERA_PARAMS[name]

                if self.cap is not None and self.cap.isOpened():
                    self.cap.set(param["prop"], value)

                # Update trackbar if control window exists
                if self.control_window:
                    try:
                        display_name = DISPLAY_NAMES.get(name, name.capitalize())
                        cv2.setTrackbarPos(
                            display_name,
                            self.control_window,
                            value - param["min"],
                        )
                    except cv2.error:
                        pass

    def toggle_autofocus(self) -> bool:
        """Toggle autofocus on/off. Returns new state."""
        self.autofocus_enabled = not self.autofocus_enabled

        if self.cap is not None and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if self.autofocus_enabled else 0)

        status = "ENABLED" if self.autofocus_enabled else "DISABLED"
        print(f"🔍 Autofocus {status}")

        if not self.autofocus_enabled:
            # Read current focus value and update
            current_focus = int(self.cap.get(cv2.CAP_PROP_FOCUS))
            self.current_settings["focus"] = current_focus

            if self.control_window:
                param = CAMERA_PARAMS["focus"]
                try:
                    cv2.setTrackbarPos(
                        "Focus", self.control_window, current_focus - param["min"]
                    )
                except cv2.error:
                    pass

            print(f"   Focus locked at: {current_focus}")

        return self.autofocus_enabled

    def reset_settings(self):
        """Reset all settings to defaults."""
        print("🔄 Resetting to default settings...")
        self._apply_defaults()

        # Update trackbar positions
        if self.control_window:
            for name, param in CAMERA_PARAMS.items():
                try:
                    display_name = DISPLAY_NAMES.get(name, name.capitalize())
                    cv2.setTrackbarPos(
                        display_name,
                        self.control_window,
                        param["default"] - param["min"],
                    )
                except cv2.error:
                    pass

        print("✅ Settings reset to defaults")

    def save_settings(self) -> bool:
        """Save current settings to JSON file."""
        try:
            os.makedirs(self.settings_path, exist_ok=True)

            with open(self.settings_filepath, "w") as f:
                json.dump(self.current_settings, f, indent=2)

            print(f"💾 Settings saved: {self.settings_filepath}")
            return True
        except Exception as e:
            print(f"❌ Failed to save settings: {e}")
            return False

    def load_settings(self) -> bool:
        """Load settings from JSON file."""
        if not os.path.exists(self.settings_filepath):
            print(f"⚠️ No settings file found, using defaults")
            return False

        try:
            with open(self.settings_filepath, "r") as f:
                settings = json.load(f)

            self.apply_settings(settings)
            print(f"📂 Settings loaded: {self.settings_filepath}")
            return True

        except Exception as e:
            print(f"❌ Error loading settings: {e}")
            return False

    def handle_key(self, key: int) -> Optional[str]:
        """
        Handle keyboard input for camera control.

        Returns:
            Action performed: 'save', 'load', 'autofocus', 'reset', or None
        """
        if key == ord("s") or key == ord("S"):
            self.save_settings()
            return "save"
        elif key == ord("l") or key == ord("L"):
            self.load_settings()
            return "load"
        elif key == ord("a") or key == ord("A"):
            self.toggle_autofocus()
            return "autofocus"
        elif key == ord("r") or key == ord("R"):
            self.reset_settings()
            return "reset"

        return None

    def get_settings_info(self) -> Dict[str, int]:
        """Get current settings for display."""
        return self.current_settings.copy()


# =============================================================================
# ENHANCED CAMERA HANDLER WITH SETTINGS
# =============================================================================


class EnhancedCameraHandler:
    """
    Camera handler with integrated settings management.
    Combines camera capture and settings control.
    """

    def __init__(
        self,
        camera_id: int = DEFAULT_CAMERA_ID,
        width: int = DEFAULT_CAMERA_WIDTH,
        height: int = DEFAULT_CAMERA_HEIGHT,
        fps: int = DEFAULT_CAMERA_FPS,
    ):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps

        self.cap: Optional[cv2.VideoCapture] = None
        self.settings_manager: Optional[CameraSettingsManager] = None

    def open(self, with_settings_control: bool = True) -> bool:
        """Open camera with optimized settings."""
        print(f"📷 Opening camera {self.camera_id}...")

        # Use DirectShow backend on Windows
        if platform.system() == "Windows":
            self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            # Fallback to default
            self.cap = cv2.VideoCapture(self.camera_id)

        if not self.cap.isOpened():
            print("❌ Failed to open camera")
            return False

        # Configure camera
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        # Disable auto settings for manual control
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

        # Warmup
        print("🔥 Warming up camera...")
        for _ in range(10):
            self.cap.read()

        # Get actual resolution
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))

        print(f"✅ Camera opened: {actual_w}x{actual_h} @ {actual_fps}fps")

        # Create settings manager
        if with_settings_control:
            self.settings_manager = CameraSettingsManager(self.cap)
            self.settings_manager.create_control_window()
            self.settings_manager.load_settings()

        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read frame from camera."""
        if self.cap is None:
            return False, None
        return self.cap.read()

    def handle_key(self, key: int) -> Optional[str]:
        """Handle keyboard input for camera settings."""
        if self.settings_manager:
            return self.settings_manager.handle_key(key)
        return None

    def get_settings(self) -> Dict[str, int]:
        """Get current camera settings."""
        if self.settings_manager:
            return self.settings_manager.get_settings_info()
        return {}

    def is_autofocus_enabled(self) -> bool:
        """Check if autofocus is enabled."""
        if self.settings_manager:
            return self.settings_manager.autofocus_enabled
        return False

    def save_settings(self):
        """Save current camera settings."""
        if self.settings_manager:
            self.settings_manager.save_settings()

    def load_settings(self):
        """Load camera settings."""
        if self.settings_manager:
            self.settings_manager.load_settings()

    def toggle_autofocus(self):
        """Toggle autofocus."""
        if self.settings_manager:
            self.settings_manager.toggle_autofocus()

    def reset_settings(self):
        """Reset to default settings."""
        if self.settings_manager:
            self.settings_manager.reset_settings()

    def release(self):
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        cv2.destroyAllWindows()
        print("✅ Camera released")


# =============================================================================
# HELPER FUNCTION FOR OTHER FILES TO IMPORT
# =============================================================================


def get_module_path() -> str:
    """Get the path to this module for importing."""
    return os.path.dirname(os.path.abspath(__file__))


def print_import_instructions():
    """Print instructions for importing this module."""
    module_path = get_module_path()
    print("\n" + "=" * 70)
    print("TO IMPORT THIS MODULE IN OTHER FILES, ADD THESE LINES:")
    print("=" * 70)
    print(
        f"""
import sys
sys.path.append(r"{module_path}")
from Camera_Settings_Manager import EnhancedCameraHandler, CAMERA_PARAMS
"""
    )
    print("=" * 70 + "\n")


# =============================================================================
# TEST / DEMO
# =============================================================================


if __name__ == "__main__":
    print("=" * 60)
    print("CAMERA SETTINGS MANAGER - TEST MODE")
    print("=" * 60)

    # Print import instructions
    print_import_instructions()

    # Demo with camera
    print("Testing camera with settings control...")

    camera = EnhancedCameraHandler(width=1280, height=720)

    if camera.open(with_settings_control=True):
        print("\n🎮 Controls:")
        print("   Q - Quit")
        print("   S - Save settings")
        print("   L - Load settings")
        print("   A - Toggle autofocus")
        print("   R - Reset to defaults")
        print("=" * 60)

        try:
            while True:
                ret, frame = camera.read()
                if not ret:
                    continue

                # Add info overlay
                settings = camera.get_settings()
                info_text = f"F:{settings.get('focus', 0)} E:{settings.get('exposure', 0)} S:{settings.get('sharpness', 0)} G:{settings.get('gain', 0)}"

                cv2.putText(
                    frame,
                    info_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                af_status = "AF: ON" if camera.is_autofocus_enabled() else "AF: OFF"
                cv2.putText(
                    frame,
                    af_status,
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0) if camera.is_autofocus_enabled() else (100, 100, 100),
                    2,
                )

                cv2.imshow("Camera Test - Q to quit", frame)

                key = cv2.waitKey(1) & 0xFF
                camera.handle_key(key)

                if key == ord("q") or key == ord("Q"):
                    break

        except KeyboardInterrupt:
            pass
        finally:
            camera.release()

    print("👋 Goodbye!")
