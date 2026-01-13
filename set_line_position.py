import cv2
import json
import numpy as np

CAMERA_CONFIGURATION_PATH = "camera_config_test.json"


class SimpleCameraEditor:
    def __init__(self, config_file):
        with open(config_file, 'r') as f:
            self.config = json.load(f)

        self.current_cam_idx = 0
        self.points = []
        self.selecting = False
        self.current_selection = None
        self.frame_size = None  # Store current frame size

    def normalize_point(self, point, frame_shape):
        """Convert absolute coordinates to normalized (0-1) coordinates"""
        h, w = frame_shape[:2]
        return [point[0] / w, point[1] / h]

    def denormalize_point(self, norm_point, frame_shape):
        """Convert normalized (0-1) coordinates back to absolute coordinates"""
        h, w = frame_shape[:2]
        return [int(norm_point[0] * w), int(norm_point[1] * h)]

    def is_normalized(self, point):
        """Check if point is already normalized (values between 0 and 1)"""
        return 0 <= point[0] <= 1 and 0 <= point[1] <= 1

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.selecting:
            self.points.append([x, y])
            print(f"Point selected: ({x}, {y})")
            cv2.circle(self.frame, (x, y), 5, (0, 255, 0), -1)
            cv2.imshow('Config Editor', self.frame)

    def get_frame(self, src):
        """Get a single frame from camera"""
        cap = cv2.VideoCapture(src)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            # Create blank frame if camera fails
            print("Warning: Could not connect to camera, using blank frame")
            frame = np.ones((480, 640, 3), dtype=np.uint8) * 200

        self.frame_size = frame.shape
        return frame

    def draw_lines(self, frame, camera):
        """Draw all configured lines on frame"""
        img = frame.copy()

        # Draw main line
        lp = camera.get('line_position', {})
        if 'p1' in lp and 'p2' in lp:
            # Check if normalized and convert
            p1 = lp['p1']
            p2 = lp['p2']

            if self.is_normalized(p1):
                p1 = self.denormalize_point(p1, frame.shape)
                p2 = self.denormalize_point(p2, frame.shape)

            cv2.line(img, tuple(p1), tuple(p2), (255, 0, 0), 2)
            cv2.putText(img, 'MAIN', tuple(p1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # Draw entry/exit lines
        for i, line in enumerate(lp.get('lines', [])):
            color = (0, 255, 0) if line['type'] == 'entry' else (0, 0, 255)

            p1 = line['p1']
            p2 = line['p2']

            if self.is_normalized(p1):
                p1 = self.denormalize_point(p1, frame.shape)
                p2 = self.denormalize_point(p2, frame.shape)

            cv2.line(img, tuple(p1), tuple(p2), color, 2)

            label = f"{i + 1}. {line['type']}-{line['direction']}"
            cv2.putText(img, label, tuple(p1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return img

    def select_2_points(self, frame, message, color):
        """Simple function to select 2 points"""
        self.points = []
        self.selecting = True
        self.frame = frame.copy()

        print(f"\n{message}")
        print("Click 2 points on the image...")

        cv2.setMouseCallback('Config Editor', self.mouse_callback)

        while len(self.points) < 2:
            display = self.frame.copy()

            # Draw instruction box
            overlay = display.copy()
            cv2.rectangle(overlay, (0, 0), (display.shape[1], 80), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)

            # Main message
            cv2.putText(display, message, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Point counter
            point_text = f"Click Point {len(self.points) + 1} of 2"
            cv2.putText(display, point_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Draw line if first point selected
            if len(self.points) == 1:
                cv2.circle(display, tuple(self.points[0]), 8, color, -1)
                cv2.putText(display, "Point 1",
                            (self.points[0][0] + 10, self.points[0][1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            cv2.imshow('Config Editor', display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.selecting = False
                return None

        self.selecting = False
        # Normalize points before returning
        normalized_points = [
            self.normalize_point(self.points[0], frame.shape),
            self.normalize_point(self.points[1], frame.shape)
        ]
        print(f"Normalized: p1={normalized_points[0]}, p2={normalized_points[1]}")
        return normalized_points

    def draw_menu_box(self, frame, camera, cam_idx):
        """Draw a clean, organized menu overlay"""
        display = frame.copy()
        h, w = display.shape[:2]

        # Draw semi-transparent background for menu
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (450, 380), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)

        # Header
        cv2.rectangle(display, (0, 0), (450, 50), (50, 50, 50), -1)
        header = f"Camera {cam_idx + 1}/{len(self.config['cameras'])}: {camera['cam_id']}"
        cv2.putText(display, header, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Count lines
        line_count = len(camera.get('line_position', {}).get('lines', []))
        has_main = 'p1' in camera.get('line_position', {})

        # Status with frame size info
        y = 70
        status = f"Main: {'YES' if has_main else 'NO'} | Lines: {line_count} | Frame: {w}x{h}"
        cv2.putText(display, status, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Normalized coordinates info
        y = 90
        info = "Coordinates: NORMALIZED (resolution-independent)"
        cv2.putText(display, info, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 255, 100), 1)

        # Menu items with better formatting
        y = 120
        menu_items = [
            ("", "=== CONFIGURE LINES ===", (255, 255, 255)),
            ("1", "Set Main Line", (100, 200, 255)),
            ("", "", (0, 0, 0)),
            ("2", "Add Entry (Forward)", (0, 255, 100)),
            ("3", "Add Entry (Backward)", (0, 255, 100)),
            ("", "", (0, 0, 0)),
            ("4", "Add Exit (Forward)", (100, 100, 255)),
            ("5", "Add Exit (Backward)", (100, 100, 255)),
            ("", "", (0, 0, 0)),
            ("", "=== MANAGE ===", (255, 255, 255)),
            ("D", "Delete Last Line", (255, 100, 100)),
            ("C", "Clear All Lines", (255, 50, 50)),
            ("", "", (0, 0, 0)),
            ("ENTER", "Save & Next Camera", (0, 255, 0)),
            ("Q", "Quit & Save", (255, 200, 0))
        ]

        for key, desc, color in menu_items:
            if not desc:  # Empty line for spacing
                y += 10
                continue

            if key:
                # Draw key button
                cv2.rectangle(display, (10, y - 15), (50, y + 5), color, -1)
                cv2.putText(display, key, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                # Draw description
                cv2.putText(display, desc, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            else:
                # Section header
                cv2.putText(display, desc, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            y += 25

        # Instructions box at bottom
        cv2.rectangle(display, (0, h - 60), (w, h), (40, 40, 40), -1)
        tip = "TIP: Coordinates auto-saved as normalized (0-1) - works on any resolution!"
        cv2.putText(display, tip, (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tip2 = "Green=Entry, Red=Exit, Blue=Main"
        cv2.putText(display, tip2, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        return display

    def edit_camera(self, cam_idx):
        """Edit one camera - simple menu"""
        camera = self.config['cameras'][cam_idx]

        print(f"\n{'=' * 70}")
        print(f"Camera {cam_idx + 1}/{len(self.config['cameras'])}: {camera['cam_id']}")
        print(f"{'=' * 70}")

        # Get frame
        frame = self.get_frame(camera['src'])
        print(f"Frame size: {frame.shape[1]}x{frame.shape[0]}")

        while True:
            # Draw lines first
            display = self.draw_lines(frame, camera)
            # Then draw menu overlay
            display = self.draw_menu_box(display, camera, cam_idx)

            cv2.imshow('Config Editor', display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('1'):
                # Edit main line
                points = self.select_2_points(frame, "MAIN LINE", (255, 0, 0))
                if points:
                    if 'line_position' not in camera:
                        camera['line_position'] = {}
                    camera['line_position']['p1'] = points[0]
                    camera['line_position']['p2'] = points[1]
                    camera['line_position']['buffer'] = 10
                    print("✓ Main line updated (normalized)")

            elif key == ord('2'):
                # Add entry forward
                points = self.select_2_points(frame, "ENTRY LINE (Forward)", (0, 255, 0))
                if points:
                    if 'line_position' not in camera:
                        camera['line_position'] = {}
                    if 'lines' not in camera['line_position']:
                        camera['line_position']['lines'] = []
                    camera['line_position']['lines'].append({
                        "type": "entry",
                        "direction": "forward",
                        "p1": points[0],
                        "p2": points[1],
                        "buffer": 10
                    })
                    print("✓ Entry line (forward) added (normalized)")

            elif key == ord('3'):
                # Add entry backward
                points = self.select_2_points(frame, "ENTRY LINE (Backward)", (0, 255, 0))
                if points:
                    if 'line_position' not in camera:
                        camera['line_position'] = {}
                    if 'lines' not in camera['line_position']:
                        camera['line_position']['lines'] = []
                    camera['line_position']['lines'].append({
                        "type": "entry",
                        "direction": "backward",
                        "p1": points[0],
                        "p2": points[1],
                        "buffer": 10
                    })
                    print("✓ Entry line (backward) added (normalized)")

            elif key == ord('4'):
                # Add exit forward
                points = self.select_2_points(frame, "EXIT LINE (Forward)", (0, 0, 255))
                if points:
                    if 'line_position' not in camera:
                        camera['line_position'] = {}
                    if 'lines' not in camera['line_position']:
                        camera['line_position']['lines'] = []
                    camera['line_position']['lines'].append({
                        "type": "exit",
                        "direction": "forward",
                        "p1": points[0],
                        "p2": points[1],
                        "buffer": 10
                    })
                    print("✓ Exit line (forward) added (normalized)")

            elif key == ord('5'):
                # Add exit backward
                points = self.select_2_points(frame, "EXIT LINE (Backward)", (0, 0, 255))
                if points:
                    if 'line_position' not in camera:
                        camera['line_position'] = {}
                    if 'lines' not in camera['line_position']:
                        camera['line_position']['lines'] = []
                    camera['line_position']['lines'].append({
                        "type": "exit",
                        "direction": "backward",
                        "p1": points[0],
                        "p2": points[1],
                        "buffer": 10
                    })
                    print("✓ Exit line (backward) added (normalized)")

            elif key == ord('d'):
                # Delete last line
                if 'line_position' in camera and 'lines' in camera['line_position'] and camera['line_position'][
                    'lines']:
                    deleted = camera['line_position']['lines'].pop()
                    print(f"✓ Deleted: {deleted['type']} ({deleted['direction']})")
                else:
                    print("No lines to delete")

            elif key == ord('c'):
                # Clear all
                if 'line_position' in camera:
                    camera['line_position']['lines'] = []
                    print("✓ All lines cleared")

            elif key == 13:  # ENTER
                print("Moving to next camera...")
                return True

            elif key == ord('q'):
                return False

    def run(self):
        """Main function"""
        print("\n🎥 Simple Camera Configuration Editor")
        print("=" * 70)
        print("📐 Coordinates are saved as NORMALIZED values (0-1 range)")
        print("   This makes them resolution-independent!")
        print("=" * 70)

        for idx in range(len(self.config['cameras'])):
            if not self.edit_camera(idx):
                break

            # Auto-save after each camera
            with open('camera_config_updated.json', 'w') as f:
                json.dump(self.config, f, indent=4)
            print(f"💾 Configuration saved!")

        cv2.destroyAllWindows()
        print("\n✅ Done! Config saved to 'camera_config_updated.json'")
        print("📐 All coordinates are normalized and resolution-independent!")


if __name__ == "__main__":
    editor = SimpleCameraEditor(CAMERA_CONFIGURATION_PATH)
    editor.run()