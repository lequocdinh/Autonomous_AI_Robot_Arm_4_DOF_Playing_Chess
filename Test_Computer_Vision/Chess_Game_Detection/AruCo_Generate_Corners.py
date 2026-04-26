"""
AruCo_Generate_Corners.py
=========================
Generate ArUco markers for chess board corner detection.

Markers placement (marker corner that touches board):
- ID 0: Top-Left of board     → marker's TOP-RIGHT corner (index 1)
- ID 1: Top-Right of board    → marker's TOP-LEFT corner (index 0)
- ID 2: Bottom-Right of board → marker's BOTTOM-LEFT corner (index 3)
- ID 3: Bottom-Left of board  → marker's BOTTOM-RIGHT corner (index 2)

Usage:
    python AruCo_Generate_Corners.py
"""

import cv2
import numpy as np
import os


# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = "./aruco_markers"
MARKER_SIZE_PX = 150  # Size of each marker in pixels
BORDER_SIZE_PX = 20   # White border around marker for printing
DICTIONARY_TYPE = cv2.aruco.DICT_4X4_50  # Good for small markers


# =============================================================================
# GENERATOR CLASS
# =============================================================================

class ArUcoMarkerGenerator:
    """Generate ArUco markers for chess board corners."""
    
    def __init__(self, 
                 output_dir: str = OUTPUT_DIR,
                 marker_size: int = MARKER_SIZE_PX,
                 border_size: int = BORDER_SIZE_PX,
                 dictionary_type: int = DICTIONARY_TYPE):
        """
        Args:
            output_dir: Directory to save generated markers
            marker_size: Size of marker in pixels
            border_size: White border size for printing
            dictionary_type: ArUco dictionary type
        """
        self.output_dir = output_dir
        self.marker_size = marker_size
        self.border_size = border_size
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_type)
        
        # Corner positions and their board contact points
        # ArUco corner indices: [0=TL, 1=TR, 2=BR, 3=BL]
        self.marker_info = {
            0: {"position": "top_left",     "contact": "TOP-RIGHT (index 1)"},
            1: {"position": "top_right",    "contact": "TOP-LEFT (index 0)"},
            2: {"position": "bottom_right", "contact": "BOTTOM-LEFT (index 3)"},
            3: {"position": "bottom_left",  "contact": "BOTTOM-RIGHT (index 2)"},
        }
        
    def generate_single_marker(self, marker_id: int) -> str:
        """
        Generate a single ArUco marker.
        
        Args:
            marker_id: ID of the marker (0-3)
            
        Returns:
            Path to saved marker image
        """
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Generate marker
        marker_image = cv2.aruco.generateImageMarker(
            self.aruco_dict, marker_id, self.marker_size
        )
        
        # Add white border for printing
        bordered = cv2.copyMakeBorder(
            marker_image,
            self.border_size, self.border_size, 
            self.border_size, self.border_size,
            cv2.BORDER_CONSTANT, value=255
        )
        
        # Add label
        info = self.marker_info.get(marker_id, {"position": "unknown", "contact": "unknown"})
        label_img = np.ones((50, bordered.shape[1]), dtype=np.uint8) * 255
        cv2.putText(label_img, f"ID:{marker_id} - Board {info['position']}", 
                   (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
        cv2.putText(label_img, f"Contact: marker's {info['contact']}", 
                   (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1)
        
        # Combine marker with label
        final = np.vstack([bordered, label_img])
        
        # Save
        filename = f"{self.output_dir}/marker_{marker_id}_{info['position']}.png"
        cv2.imwrite(filename, final)
        
        return filename
    
    def generate_all_markers(self) -> list:
        """
        Generate all 4 corner markers.
        
        Returns:
            List of paths to generated marker images
        """
        print("=" * 60)
        print("GENERATING ARUCO MARKERS FOR CHESS BOARD")
        print("=" * 60)
        
        paths = []
        for marker_id in range(4):
            path = self.generate_single_marker(marker_id)
            info = self.marker_info[marker_id]
            print(f"✅ Generated: ID {marker_id} (board's {info['position']})")
            print(f"   Contact: marker's {info['contact']}")
            print(f"   Saved: {path}")
            paths.append(path)
        
        # Generate print sheet
        sheet_path = self._generate_print_sheet()
        paths.append(sheet_path)
        
        return paths
    
    def _generate_print_sheet(self) -> str:
        """Generate a single sheet with all 4 markers for printing."""
        
        marker_with_border = self.marker_size + self.border_size * 2
        gap = 80
        
        # Calculate sheet size
        sheet_width = marker_with_border * 2 + gap * 3
        sheet_height = marker_with_border * 2 + gap * 3 + 200
        
        sheet = np.ones((sheet_height, sheet_width), dtype=np.uint8) * 255
        
        # Marker positions on sheet
        positions = [
            (gap, gap),                                      # ID 0: Top-left
            (gap + marker_with_border + gap, gap),           # ID 1: Top-right
            (gap + marker_with_border + gap, gap + marker_with_border + gap),  # ID 2: Bottom-right
            (gap, gap + marker_with_border + gap),           # ID 3: Bottom-left
        ]
        
        for marker_id, (x, y) in enumerate(positions):
            marker = cv2.aruco.generateImageMarker(self.aruco_dict, marker_id, self.marker_size)
            
            # Add border
            bordered = cv2.copyMakeBorder(
                marker,
                self.border_size, self.border_size,
                self.border_size, self.border_size,
                cv2.BORDER_CONSTANT, value=255
            )
            
            # Place on sheet
            sheet[y:y+marker_with_border, x:x+marker_with_border] = bordered
            
            # Add ID label
            label = f"ID:{marker_id}"
            cv2.putText(sheet, label, (x + 5, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
        
        # Add instructions at bottom
        instructions_y = gap * 2 + marker_with_border * 2 + 30
        instructions = [
            "CHESS BOARD ARUCO MARKERS - PLACEMENT GUIDE",
            "-" * 55,
            "ID 0: Board TOP-LEFT     -> marker TOP-RIGHT touches board",
            "ID 1: Board TOP-RIGHT    -> marker TOP-LEFT touches board",
            "ID 2: Board BOTTOM-RIGHT -> marker BOTTOM-LEFT touches board",
            "ID 3: Board BOTTOM-LEFT  -> marker BOTTOM-RIGHT touches board",
            "",
            "Print, cut markers, place at chessboard corners.",
        ]
        
        for i, text in enumerate(instructions):
            cv2.putText(sheet, text, (20, instructions_y + i * 18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.38, 0, 1)
        
        # Draw reference diagram
        diagram_x = sheet_width - 180
        diagram_y = instructions_y - 20
        diagram_size = 90
        marker_box = 22
        
        # Draw board outline
        cv2.rectangle(sheet, 
                     (diagram_x, diagram_y), 
                     (diagram_x + diagram_size, diagram_y + diagram_size), 
                     0, 2)
        cv2.putText(sheet, "BOARD", (diagram_x + 22, diagram_y + 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1)
        
        # ID 0 - top-left of board, marker's TOP-RIGHT touches
        cv2.rectangle(sheet, 
                     (diagram_x - marker_box, diagram_y - marker_box),
                     (diagram_x, diagram_y), 0, 1)
        cv2.circle(sheet, (diagram_x, diagram_y), 4, 0, -1)  # TOP-RIGHT of marker
        cv2.putText(sheet, "0", (diagram_x - marker_box + 6, diagram_y - 6), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1)
        
        # ID 1 - top-right of board, marker's TOP-LEFT touches
        cv2.rectangle(sheet,
                     (diagram_x + diagram_size, diagram_y - marker_box),
                     (diagram_x + diagram_size + marker_box, diagram_y), 0, 1)
        cv2.circle(sheet, (diagram_x + diagram_size, diagram_y), 4, 0, -1)  # TOP-LEFT of marker
        cv2.putText(sheet, "1", (diagram_x + diagram_size + 6, diagram_y - 6),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1)
        
        # ID 2 - bottom-right of board, marker's BOTTOM-LEFT touches
        cv2.rectangle(sheet,
                     (diagram_x + diagram_size, diagram_y + diagram_size),
                     (diagram_x + diagram_size + marker_box, diagram_y + diagram_size + marker_box), 0, 1)
        cv2.circle(sheet, (diagram_x + diagram_size, diagram_y + diagram_size), 4, 0, -1)  # BOTTOM-LEFT of marker
        cv2.putText(sheet, "2", (diagram_x + diagram_size + 6, diagram_y + diagram_size + 14),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1)
        
        # ID 3 - bottom-left of board, marker's BOTTOM-RIGHT touches
        cv2.rectangle(sheet,
                     (diagram_x - marker_box, diagram_y + diagram_size),
                     (diagram_x, diagram_y + diagram_size + marker_box), 0, 1)
        cv2.circle(sheet, (diagram_x, diagram_y + diagram_size), 4, 0, -1)  # BOTTOM-RIGHT of marker
        cv2.putText(sheet, "3", (diagram_x - marker_box + 6, diagram_y + diagram_size + 14),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1)
        
        cv2.putText(sheet, "* = contact point", (diagram_x - 25, diagram_y + diagram_size + 38),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.28, 0, 1)
        
        # Save
        sheet_path = f"{self.output_dir}/print_sheet_all_markers.png"
        cv2.imwrite(sheet_path, sheet)
        print(f"\n✅ Print sheet saved: {sheet_path}")
        
        return sheet_path


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Generate all ArUco markers."""
    generator = ArUcoMarkerGenerator()
    paths = generator.generate_all_markers()
    
    print("\n" + "=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR}")
    print("\nMarker placement:")
    print("  ID 0 → Board TOP-LEFT     (marker's TOP-RIGHT touches board)")
    print("  ID 1 → Board TOP-RIGHT    (marker's TOP-LEFT touches board)")
    print("  ID 2 → Board BOTTOM-RIGHT (marker's BOTTOM-LEFT touches board)")
    print("  ID 3 → Board BOTTOM-LEFT  (marker's BOTTOM-RIGHT touches board)")
    print("\nNext: python AruCo_Execution.py --mode camera")
    print("=" * 60)


if __name__ == "__main__":
    main()
