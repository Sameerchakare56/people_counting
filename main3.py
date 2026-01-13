import threading, time, io, base64, argparse, cv2, numpy as np
from queue import Queue
from PIL import Image
from imutils.video import VideoStream
from collections import defaultdict, deque
import os
import mysql.connector
from datetime import datetime
from camera_configs import load_camera_configs
from database import save_camera_data_to_db, upload_heatmap_to_mysql, database_worker, save_gender_age_data
from tracker2 import SmartTracker, LineCrossingTracker, SectionAnalytics
from heatmap import HeatmapGenerator, generate_heatmap_blob
from visualization import visualize_frames
from model_loader import load_models, get_hardware_info
from process_frame import (
    process_frame_person_only,
    process_frame_face_attributes,
    draw_face_attributes_on_frame)

# -----------------------
# Settings
# -----------------------
GENDERAGE_ONNX_PATH = "model_zoo1/weights/genderage.onnx"
IMGSZ = 960
YOLO_CONF = 0.5
YOLO_IOU = 0.7
MAX_INFERENCE_QUEUE = 512
PER_CAMERA_FPS = 15
HEATMAP_DECAY_RATE = 0.99995
HEATMAP_RADIUS = 15
DB_SAVE_INTERVAL = 1200  # Save every 60 seconds (1 minute)
LIVE_PUSH_INTERVAL = 2

HEATMAP_DIR = "./heatmaps"
os.makedirs(HEATMAP_DIR, exist_ok=True)

last_live_push = {}


# ==============================
# Shared Model Pool
# ==============================
class ModelPool:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance.yolo_face_person = None
                    cls._instance.insight = None
                    cls._instance.hardware_info = None
        return cls._instance

    def get_models(self):
        if self.yolo_face_person is None:
            with self._lock:
                if self.yolo_face_person is None:
                    print("🔥 Loading models (shared across cameras)...")
                    self.yolo_face_person, self.insight, self.hardware_info = load_models(GENDERAGE_ONNX_PATH)
        return self.yolo_face_person, self.insight, self.hardware_info


# ==============================
# Extract Floor from Camera ID
# ==============================
def extract_floor_from_cam_id(cam_id):
    """
    Extract floor information from camera ID
    Example: "B1_ESC-floor1" -> "floor1"
    """
    try:
        if '-floor' in cam_id.lower():
            parts = cam_id.lower().split('-floor')
            if len(parts) > 1:
                floor_num = parts[1].split('_')[0].split('-')[0]
                return f"floor{floor_num}"
        return None
    except:
        return None


# ==============================
# RTSP Connection Test
# ==============================
def test_rtsp_connection(rtsp_url, timeout=10):
    """Test if RTSP stream is accessible"""
    print(f"Testing: {rtsp_url}")
    try:
        vs = VideoStream(rtsp_url).start()
        time.sleep(2.0)

        start_time = time.time()
        frame = None
        while time.time() - start_time < timeout:
            frame = vs.read()
            if frame is not None:
                vs.stop()
                print(f"✅ Connected: {rtsp_url} ({frame.shape[1]}x{frame.shape[0]})")
                return True
            time.sleep(0.5)

        vs.stop()
        print(f"❌ Failed: {rtsp_url} - No frames received")
        return False
    except Exception as e:
        print(f"❌ Failed: {rtsp_url} - {str(e)}")
        return False


# ==============================
# Camera Worker (FIXED)
# ==============================
def camera_worker(config, frame_queue, server_url, stop_event, global_stats):
    print(f"🎥 Starting {config.cam_id} [{config.cam_type}]")

    # Extract floor info
    floor_id = extract_floor_from_cam_id(config.cam_id)
    if floor_id:
        print(f"📍 {config.cam_id} -> {floor_id}")

    # Get shared models
    pool = ModelPool()
    yolo_face_person, insight, hardware_info = pool.get_models()

    tracker = SmartTracker(max_lost=30, max_distance=120)
    heatmap_gen = HeatmapGenerator((360, 640, 3))
    global_stats[f'{config.cam_id}_heatmap_gen'] = heatmap_gen

    print(f"📡 Connecting to {config.cam_id}...")
    vs = VideoStream(config.src).start()
    time.sleep(2.0)

    test_frame = vs.read()
    if test_frame is None:
        print(f"❌ {config.cam_id} failed - no frames received")
        vs.stop()
        return
    print(f"✓ {config.cam_id} receiving frames: {test_frame.shape}")

    frame_no = 0
    detect_interval = 5 if config.cam_type == "occupancy" else 3

    # Initialize trackers based on camera type
    line_tracker = None
    line_trackers = None
    section_analytics = None

    if config.cam_type in ["entry", "exit", "entry_exit"]:
        # Handle multiple lines for entry_exit cameras
        if config.cam_type == "entry_exit" and "lines" in config.line_position:
            line_trackers = {}
            for line_config in config.line_position["lines"]:
                line_type = line_config["type"]  # "entry" or "exit"
                direction = line_config["direction"]

                # Get p1 and p2 from config
                p1 = line_config["p1"]
                p2 = line_config["p2"]
                buffer = line_config.get("buffer", 25)

                tracker_key = f"{line_type}_{len(line_trackers)}"
                line_trackers[tracker_key] = {
                    "tracker": LineCrossingTracker(direction=direction, buffer=buffer, p1=p1, p2=p2),
                    "type": line_type,
                    "p1": p1,
                    "p2": p2
                }
            print(f"🎯 {config.cam_id}: Configured {len(line_trackers)} lines")
        else:
            # Single line configuration
            line_y = config.line_position.get("y", 270)
            direction = "down" if config.cam_type == "entry" else "up"
            buffer = config.line_position.get("buffer", 25)

            # Check if p1 and p2 are provided
            p1 = config.line_position.get("p1")
            p2 = config.line_position.get("p2")

            if p1 and p2:
                line_tracker = LineCrossingTracker(direction=direction, buffer=buffer, p1=p1, p2=p2)
            else:
                line_tracker = LineCrossingTracker(line_y=line_y, direction=direction, buffer=buffer)

            print(f"🎯 {config.cam_id}: Single line, direction={direction}")

    elif config.cam_type == "occupancy":
        section_analytics = SectionAnalytics(config.sections)

    # Initialize global_stats for this camera with 0 values
    global_stats[f'{config.cam_id}_entry'] = 0
    global_stats[f'{config.cam_id}_exit'] = 0
    global_stats[f'{config.cam_id}_occupancy'] = 0
    global_stats[f'{config.cam_id}_peak'] = 0

    # Initialize floor stats if applicable
    if floor_id:
        floor_entry_key = f'{floor_id}_entry'
        floor_exit_key = f'{floor_id}_exit'
        if floor_entry_key not in global_stats:
            global_stats[floor_entry_key] = 0
        if floor_exit_key not in global_stats:
            global_stats[floor_exit_key] = 0

    last_boxes = []
    fps_start = time.time()
    fps_counter = 0

    # FIXED: Gender/Age tracking - store max detection per interval
    max_gender_age_detection = {
        'count': 0,
        'data': [],
        'timestamp': datetime.now()
    }

    # Face detection interval - ENABLED for entry/exit cameras
    face_detect_interval = 15  # detect faces every 15 frames
    face_result = None
    enable_face_detection = config.cam_type in ["entry_exit", "entry", "exit"]

    if enable_face_detection:
        print(f"✨ {config.cam_id}: Face detection ENABLED")
    else:
        print(f"⚫ {config.cam_id}: Face detection DISABLED")

    while not stop_event.is_set():
        frame = vs.read()
        if frame is None:
            time.sleep(0.01)
            continue

        frame = cv2.resize(frame, (640, 360))
        current_frame_copy = frame.copy()
        global_stats[f'{config.cam_id}_last_frame'] = current_frame_copy

        h, w = frame.shape[:2]
        frame_no += 1
        fps_counter += 1

        # ========================================
        # PERSON DETECTION FOR TRACKING (Fast)
        # ========================================
        if frame_no % detect_interval == 0:
            try:
                boxes = process_frame_person_only(
                    frame,
                    yolo_face_person,
                    conf=YOLO_CONF,
                    iou=YOLO_IOU
                )
                last_boxes = boxes
            except Exception as e:
                print(f"❌ {config.cam_id} detection error: {e}")
                boxes = last_boxes
        else:
            boxes = last_boxes

        # Update tracker
        tracked, new_ids, removed_ids = tracker.update(boxes)

        # Update heatmap
        person_locs = [(cx, cy) for (_id, (cx, cy), _bbox) in tracked]
        heatmap_gen.update(person_locs)

        global_stats[f'{config.cam_id}_heatmap'] = heatmap_gen.get_heatmap()
        global_stats[f'{config.cam_id}_tracked_count'] = heatmap_gen.get_tracked_count()

        # ========================================
        # FIXED: Update analytics with proper accumulation
        # ========================================
        if config.cam_type == "entry":
            if line_tracker:
                line_tracker.update(tracked)
                # Accumulate counts - don't reset
                current_entry = global_stats.get(f'{config.cam_id}_entry', 0)
                new_entry = line_tracker.count

                # Only update if count increased
                if new_entry > current_entry:
                    global_stats[f'{config.cam_id}_entry'] = new_entry
                    print(f"📈 {config.cam_id} ENTRY: {current_entry} -> {new_entry}")

                    if floor_id:
                        floor_entry_key = f'{floor_id}_entry'
                        global_stats[floor_entry_key] = global_stats.get(floor_entry_key, 0) + (
                                    new_entry - current_entry)

        elif config.cam_type == "exit":
            if line_tracker:
                line_tracker.update(tracked)
                current_exit = global_stats.get(f'{config.cam_id}_exit', 0)
                new_exit = line_tracker.count

                if new_exit > current_exit:
                    global_stats[f'{config.cam_id}_exit'] = new_exit
                    print(f"📉 {config.cam_id} EXIT: {current_exit} -> {new_exit}")

                    if floor_id:
                        floor_exit_key = f'{floor_id}_exit'
                        global_stats[floor_exit_key] = global_stats.get(floor_exit_key, 0) + (new_exit - current_exit)

        elif config.cam_type == "entry_exit":
            if line_trackers:
                total_entry = 0
                total_exit = 0

                for tracker_key, line_info in line_trackers.items():
                    line_info["tracker"].update(tracked)
                    count = line_info["tracker"].count

                    if line_info["type"] == "entry":
                        total_entry += count
                    elif line_info["type"] == "exit":
                        total_exit += count

                # Update global stats with accumulated counts
                current_entry = global_stats.get(f'{config.cam_id}_entry', 0)
                current_exit = global_stats.get(f'{config.cam_id}_exit', 0)

                if total_entry > current_entry:
                    global_stats[f'{config.cam_id}_entry'] = total_entry
                    print(f"📈 {config.cam_id} ENTRY: {current_entry} -> {total_entry}")

                if total_exit > current_exit:
                    global_stats[f'{config.cam_id}_exit'] = total_exit
                    print(f"📉 {config.cam_id} EXIT: {current_exit} -> {total_exit}")

                # Update floor stats
                if floor_id:
                    floor_entry_key = f'{floor_id}_entry'
                    floor_exit_key = f'{floor_id}_exit'

                    global_stats[floor_entry_key] = global_stats.get(floor_entry_key, 0) + (total_entry - current_entry)
                    global_stats[floor_exit_key] = global_stats.get(floor_exit_key, 0) + (total_exit - current_exit)

        elif config.cam_type == "occupancy":
            if section_analytics:
                section_analytics.update(tracked)
                occ = len(tracked)
                global_stats[f'{config.cam_id}_occupancy'] = occ

                peak_key = f'{config.cam_id}_peak'
                current_peak = global_stats.get(peak_key, 0)
                global_stats[peak_key] = max(current_peak, occ)

        # ========================================
        # FIXED: FACE DETECTION with Max Detection Logic
        # ========================================
        if enable_face_detection and frame_no % face_detect_interval == 0:
            try:
                face_result = process_frame_face_attributes(
                    frame,
                    yolo_face_person,
                    insight,
                    conf=YOLO_CONF,
                    iou=YOLO_IOU
                )

                # Store maximum detection in current interval
                if face_result and len(face_result.face_attributes) > 0:
                    detection_count = len(face_result.face_attributes)

                    # Update if this is the maximum detection so far
                    if detection_count > max_gender_age_detection['count']:
                        max_gender_age_detection['count'] = detection_count
                        max_gender_age_detection['data'] = face_result.face_attributes.copy()
                        max_gender_age_detection['timestamp'] = datetime.now()

                        print(f"👥 {config.cam_id} Max Detection Updated: {detection_count} faces")

                # Store in global_stats for database worker
                global_stats[f'{config.cam_id}_max_gender_age'] = max_gender_age_detection

            except Exception as e:
                print(f"⚠️ {config.cam_id} face detection error: {e}")
                face_result = None

        # ========================================
        # VISUALIZATION (unchanged but with fixes)
        # ========================================
        if config.visualize and frame_no % 2 == 0:
            overlay = frame.copy()

            # Draw tracked persons
            for oid, center, bbox in tracked:
                x1, y1, x2, y2 = bbox
                cx, cy = center

                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.circle(overlay, (int(cx), int(cy)), 4, (0, 255, 255), -1)
                cv2.putText(overlay, f"ID {oid}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Draw face attributes
            if enable_face_detection and face_result is not None and len(face_result.face_boxes) > 0:
                overlay, gender, age = draw_face_attributes_on_frame(overlay, face_result)

            # Draw camera-specific overlays
            if config.cam_type == "entry_exit" and line_trackers:
                # Draw multiple lines
                for tracker_key, line_info in line_trackers.items():
                    p1 = line_info["p1"]
                    p2 = line_info["p2"]
                    line_tracker_obj = line_info["tracker"]
                    buffer = line_tracker_obj.buffer

                    line_color = (0, 255, 0) if line_info["type"] == "entry" else (0, 0, 255)

                    # Calculate perpendicular offset for buffer lines
                    line_vec = np.array(p2) - np.array(p1)
                    line_length = np.linalg.norm(line_vec)
                    if line_length > 0:
                        line_normal = np.array([-line_vec[1], line_vec[0]]) / line_length
                    else:
                        line_normal = np.array([0, 1])

                    offset = line_normal * buffer

                    # Calculate buffer line points
                    p1_upper = (int(p1[0] + offset[0]), int(p1[1] + offset[1]))
                    p2_upper = (int(p2[0] + offset[0]), int(p2[1] + offset[1]))
                    p1_lower = (int(p1[0] - offset[0]), int(p1[1] - offset[1]))
                    p2_lower = (int(p2[0] - offset[0]), int(p2[1] - offset[1]))

                    # Draw buffer lines (yellow)
                    cv2.line(overlay, p1_upper, p2_upper, (255, 255, 0), 1)
                    cv2.line(overlay, p1_lower, p2_lower, (255, 255, 0), 1)

                    # Draw main line (green for entry, red for exit)
                    cv2.line(overlay, tuple(p1), tuple(p2), line_color, 3)

                    # Draw line label
                    mid_x = int((p1[0] + p2[0]) / 2)
                    mid_y = int((p1[1] + p2[1]) / 2)
                    label = f"{line_info['type'].upper()}"
                    cv2.putText(overlay, label, (mid_x - 30, mid_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 2)

                # Display counts
                entry_count = global_stats.get(f'{config.cam_id}_entry', 0)
                exit_count = global_stats.get(f'{config.cam_id}_exit', 0)

                cv2.putText(overlay, f"ENTRY: {entry_count}", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(overlay, f"EXIT: {exit_count}", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                if floor_id:
                    cv2.putText(overlay, f"Floor: {floor_id}", (10, 95),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            elif config.cam_type in ["entry", "exit"] and line_tracker:
                line_y = line_tracker.line_y
                line_color = (0, 255, 0) if config.cam_type == "entry" else (0, 0, 255)

                cv2.line(overlay, (0, line_y - line_tracker.buffer),
                         (w, line_y - line_tracker.buffer), (255, 255, 0), 1)
                cv2.line(overlay, (0, line_y), (w, line_y), line_color, 3)
                cv2.line(overlay, (0, line_y + line_tracker.buffer),
                         (w, line_y + line_tracker.buffer), (255, 255, 0), 1)

                count = global_stats.get(f'{config.cam_id}_{config.cam_type}', 0)
                count_text = f"{config.cam_type.upper()}: {count}"
                cv2.putText(overlay, count_text, (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, line_color, 3)

            elif config.cam_type == "occupancy" and section_analytics:
                for section in config.sections:
                    section_name = section['name']
                    polygon = np.array(section['polygon'], dtype=np.int32)
                    color = section.get('color', (0, 255, 255))
                    cv2.polylines(overlay, [polygon], True, color, 2)

                    stats = section_analytics.get_section_stats()[section_name]
                    M = cv2.moments(polygon)
                    if M["m00"] != 0:
                        cX = int(M["m10"] / M["m00"])
                        cY = int(M["m01"] / M["m00"])
                        label = f"{section_name}: {stats['occupancy']}"
                        cv2.putText(overlay, label, (cX - 50, cY),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                total = len(tracked)
                cv2.putText(overlay, f"Total: {total}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            # Camera label
            cv2.putText(overlay, config.cam_id, (w - 250, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # FPS counter
            if fps_counter > 0 and time.time() - fps_start > 0:
                fps = fps_counter / (time.time() - fps_start)
                cv2.putText(overlay, f"FPS: {fps:.1f}", (10, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            if not frame_queue.full():
                frame_queue.put((config.cam_id, overlay))

        # Reset FPS counter
        if time.time() - fps_start > 5.0:
            fps_start = time.time()
            fps_counter = 0

        # Periodic logging
        if frame_no % 300 == 0:
            if config.cam_type in ["entry", "exit"]:
                count = global_stats.get(f'{config.cam_id}_{config.cam_type}', 0)
                print(f"📊 {config.cam_id} | Count={count} | Tracking={len(tracked)}")
            elif config.cam_type == "entry_exit":
                entry = global_stats.get(f'{config.cam_id}_entry', 0)
                exit_count = global_stats.get(f'{config.cam_id}_exit', 0)
                print(f"📊 {config.cam_id} | Entry={entry} | Exit={exit_count} | Tracking={len(tracked)}")
            else:
                print(f"📊 {config.cam_id} | People={len(tracked)}")

    vs.stop()
    print(f"🛑 {config.cam_id} stopped")


# ==============================
# Main
# ==============================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://0.0.0.0:8003")
    parser.add_argument("--config", default="./camera_config_updated.json")
    args = parser.parse_args()

    CAMERA_CONFIGS = load_camera_configs(args.config)

    print("=" * 70)
    print("🔍 TESTING RTSP CONNECTIONS...")
    print("=" * 70)

    working_configs = []
    for config in CAMERA_CONFIGS:
        if test_rtsp_connection(config.src, timeout=10):
            working_configs.append(config)
        else:
            print(f"⚠️  Skipping {config.cam_id} - connection failed")
        print()

    if not working_configs:
        print("❌ No cameras connected!")
        return

    print("=" * 70)
    print(f"✅ Starting {len(working_configs)} cameras...")
    print("=" * 70)

    frame_queue = Queue(maxsize=10)
    stop_event = threading.Event()
    global_stats = {}
    threads = []

    # Start database worker
    db_thread = threading.Thread(
        target=database_worker,
        args=(stop_event, global_stats, working_configs),
        daemon=True
    )
    db_thread.start()

    # Start camera workers
    for config in working_configs:
        t = threading.Thread(
            target=camera_worker,
            args=(config, frame_queue, args.server, stop_event, global_stats),
            daemon=True
        )
        t.start()
        threads.append(t)
        time.sleep(1.5)

    print("✅ All cameras started!")
    print("📺 Press 'q' to stop.\n")

    visualize_frames(frame_queue, stop_event, global_stats)

    print("\n🛑 Stopping cameras...")
    stop_event.set()
    time.sleep(1)

    for t in threads:
        t.join(timeout=3)

    print("🟢 Shutdown complete")


if __name__ == "__main__":
    main()