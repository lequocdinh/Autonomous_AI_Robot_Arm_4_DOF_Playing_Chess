#!/usr/bin/env python3
"""
simple_camera_test_jetson.py
=============================
Simple camera test script for Jetson Orin with Logitech C920.

This script tests:
1. Camera device detection
2. V4L2 backend connection
3. Frame capture
4. Resolution settings
5. Basic camera properties

Run this FIRST before running main application.

Usage:
    python3 simple_camera_test_jetson.py
    
Or test specific camera:
    python3 simple_camera_test_jetson.py --camera 0
"""

import cv2
import sys
import argparse
import platform


def print_separator(char="=", length=70):
    print(char * length)


def test_camera_basic(camera_id=0):
    """Basic camera test with V4L2 backend."""
    print_separator()
    print("JETSON ORIN CAMERA TEST - BASIC")
    print_separator()
    print(f"Platform: {platform.system()}")
    print(f"Python: {sys.version}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"Testing Camera ID: {camera_id}")
    print_separator()
    
    # Step 1: Try V4L2 backend
    print("\n[1/6] Opening camera with V4L2 backend...")
    cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
    
    if not cap.isOpened():
        print("   ❌ Failed with V4L2")
        print("\n[1b/6] Trying default backend...")
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("   ❌ Failed with default backend")
            print("\n" + "="*70)
            print("CAMERA TEST FAILED!")
            print("="*70)
            print("\nPossible causes:")
            print("1. Camera not connected")
            print("2. Wrong camera ID")
            print("3. Permission denied - user not in 'video' group")
            print("4. Camera in use by another process")
            print("\nTroubleshooting commands:")
            print("   ls -l /dev/video*")
            print("   groups | grep video")
            print("   sudo usermod -a -G video $USER")
            print("   v4l2-ctl --list-devices")
            return False
    
    print("   ✅ Camera opened")
    
    # Step 2: Get initial properties
    print("\n[2/6] Reading initial camera properties...")
    initial_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    initial_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    initial_fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"   Initial: {initial_w}x{initial_h} @ {initial_fps}fps")
    
    if initial_w == 0 or initial_h == 0:
        print("   ❌ Invalid initial resolution!")
        cap.release()
        return False
    
    # Step 3: Set desired resolution
    print("\n[3/6] Setting resolution to 1920x1080...")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Set MJPEG format
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"   Actual: {actual_w}x{actual_h} @ {actual_fps}fps")
    
    if actual_w == 0 or actual_h == 0:
        print("   ❌ Resolution setting failed!")
        cap.release()
        return False
    
    if actual_w != 1920 or actual_h != 1080:
        print(f"   ⚠️ Got different resolution than requested")
        print(f"   This is OK if camera supports it")
    
    print("   ✅ Resolution set")
    
    # Step 4: Warmup
    print("\n[4/6] Warming up camera (30 frames)...")
    for i in range(30):
        ret, _ = cap.read()
        if not ret:
            print(f"   ⚠️ Warmup frame {i+1}/30 failed")
    print("   ✅ Warmup complete")
    
    # Step 5: Test frame capture
    print("\n[5/6] Testing frame capture...")
    ret, frame = cap.read()
    
    if not ret:
        print("   ❌ Failed to capture frame!")
        cap.release()
        return False
    
    print(f"   ✅ Frame captured: shape={frame.shape}, dtype={frame.dtype}")
    
    # Save test frame
    try:
        cv2.imwrite("test_frame.jpg", frame)
        print("   ✅ Saved test_frame.jpg")
    except Exception as e:
        print(f"   ⚠️ Could not save frame: {e}")
    
    # Step 6: Test camera properties
    print("\n[6/6] Testing camera properties...")
    properties = {
        "Brightness": cv2.CAP_PROP_BRIGHTNESS,
        "Contrast": cv2.CAP_PROP_CONTRAST,
        "Saturation": cv2.CAP_PROP_SATURATION,
        "Exposure": cv2.CAP_PROP_EXPOSURE,
        "Focus": cv2.CAP_PROP_FOCUS,
    }
    
    for name, prop in properties.items():
        try:
            value = cap.get(prop)
            print(f"   {name:12s}: {value:.2f}")
        except Exception as e:
            print(f"   {name:12s}: ERROR - {e}")
    
    # Cleanup
    cap.release()
    
    # Success!
    print("\n" + "="*70)
    print("✅ CAMERA TEST PASSED!")
    print("="*70)
    print("\nYour camera is working correctly!")
    print("You can now run your main application.")
    return True


def test_camera_interactive(camera_id=0):
    """Interactive camera test with live preview."""
    print_separator()
    print("JETSON ORIN CAMERA TEST - INTERACTIVE")
    print_separator()
    print("Opening camera with live preview...")
    print("Press 'q' to quit")
    print_separator()
    
    cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
    
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print("❌ Failed to open camera!")
        return False
    
    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"✅ Camera: {actual_w}x{actual_h}")
    
    if actual_w == 0 or actual_h == 0:
        print("❌ Invalid resolution!")
        cap.release()
        return False
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Failed to read frame!")
                continue
            
            frame_count += 1
            
            # Add info overlay
            info_text = f"Frame: {frame_count} | {frame.shape[1]}x{frame.shape[0]} | Press 'q' to quit"
            cv2.putText(
                frame,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            
            # Resize for display if too large
            display_frame = frame
            if frame.shape[1] > 1280:
                scale = 1280 / frame.shape[1]
                new_w = int(frame.shape[1] * scale)
                new_h = int(frame.shape[0] * scale)
                display_frame = cv2.resize(frame, (new_w, new_h))
            
            cv2.imshow("Camera Test - Press 'q' to quit", display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
    
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Captured {frame_count} frames")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Simple camera test for Jetson Orin"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera ID (default: 0)"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive test with live preview"
    )
    
    args = parser.parse_args()
    
    if args.interactive:
        success = test_camera_interactive(args.camera)
    else:
        success = test_camera_basic(args.camera)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
