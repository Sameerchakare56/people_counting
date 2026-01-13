"""
Video stream processing module with person tracking
"""
import cv2
import time
from collections import deque

from config.config import Config
from core.video_capture import VideoCapture
from model_zoo.processor import FrameProcessor
from model_zoo.display import DisplayManager

from core.fps_manager import FPSManager

"""
Video stream processing module with person tracking
"""




class VideoStreamProcessor:
    """Main video stream processing class with person tracking"""

    def __init__(self, source, yolo_model, insight_model, config, hardware_info,):
        """
        Initialize video stream processor

        Args:
            source: Video source
            yolo_model: YOLO model instance
            insight_model: InsightFace model instance
            config: Configuration object
            hardware_info: Hardware information dict
            hnsw_db: HNSW database instance
            id_map: ID mapping dictionary
            re_ID_model: ReID model instance
            person_tracker: PersonTracker instance for tracking across frames
            db_manager: DatabaseManager for persisting ID mappings (optional)
        """
        self.source = source
        self.yolo_model = yolo_model
        self.insight_model = insight_model
        self.config = config
        self.hardware_info = hardware_info
        self.fps_manager = FPSManager(target_fps=config.TARGET_FPS)
        self.fps_list = deque(maxlen=30)

        self.frame_count = 0
        self.paused = False
        self.auto_adjust = config.AUTO_SKIP_FRAMES
        self.last_frame = None

        # Statistics
        self.total_hnsw_queries = 0
        self.total_new_persons = 0
        self.total_matched_persons = 0

    def run(self):
        """Run the video stream processing loop"""
        print(f"🎥 Opening video source: {self.source}")

        # Initialize video capture
        if self.config.USE_THREADING:
            cap = VideoCapture(self.source).start()
            time.sleep(1.0)  # Allow camera to warm up
        else:
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                print(f"❌ Error: Could not open video source")
                return

        print(f"✅ Video opened: {cap.width}x{cap.height} @ {cap.fps}FPS")
        DisplayManager.print_controls()

        try:
            while cap.is_opened():
                if not self.paused:
                    ret, frame = cap.read()

                    if not ret:
                        print("📹 End of video or stream disconnected")
                        break

                    self.frame_count += 1

                    # Dynamic skip frames
                    current_skip = self.fps_manager.skip_frames if self.auto_adjust else self.config.SKIP_FRAMES

                    if self.frame_count % current_skip != 0:
                        continue

                    # Process frame with tracking
                    annotated_frame, fps, person_ids, stats = FrameProcessor.process_persons(
                        frame=frame.copy(),
                        yolo_model=self.yolo_model,
                        use_gpu=self.hardware_info['cuda_available'] )

                    # Update statistics
                    self.total_hnsw_queries += stats['hnsw_queries']
                    self.total_new_persons += stats['new_persons']
                    self.total_matched_persons += stats['matched_persons']

                    self.fps_list.append(fps)

                    # Update FPS manager
                    if self.auto_adjust:
                        self.fps_manager.update(fps)

                    # Draw statistics with tracking info
                    DisplayManager.draw_stats_with_tracking(
                        annotated_frame,
                        fps,
                        stats,
                        self.config
                    )

                    # Resize for display
                    display_frame = cv2.resize(
                        annotated_frame,
                        (self.config.DISPLAY_WIDTH, self.config.DISPLAY_HEIGHT),
                        interpolation=cv2.INTER_LINEAR
                    )

                    self.last_frame = display_frame
                else:
                    if self.last_frame is not None:
                        display_frame = self.last_frame.copy()
                        DisplayManager.draw_pause_overlay(display_frame, self.config)

                # Display
                cv2.imshow("Person Re-ID with Tracking", display_frame)

                # Handle keyboard input
                if not self._handle_keyboard_input(annotated_frame):
                    break

        except KeyboardInterrupt:
            print("\n⚠️  Interrupted by user")

        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            self._print_final_statistics()

    def _handle_keyboard_input(self, annotated_frame):
        """
        Handle keyboard input

        Args:
            annotated_frame: Current frame for screenshots

        Returns:
            bool: False to quit, True to continue
        """
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:  # ESC
            print("👋 Quitting...")
            return False
        elif key == ord('p'):
            self.paused = not self.paused
            print("⏸️  Paused" if self.paused else "▶️  Resumed")
        elif key == ord('s'):
            filename = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"📸 Screenshot saved: {filename}")
        elif key == ord('a'):
            self.auto_adjust = not self.auto_adjust
            print(f"🎛️  Auto-adjust: {'ON' if self.auto_adjust else 'OFF'}")
        elif key == ord('r'):
            # Reset tracker
            self.person_tracker.reset()
            print("🔄 Tracker reset")
        elif key == ord('+'):
            self.config.SKIP_FRAMES = min(self.config.SKIP_FRAMES + 1, Config.MAX_SKIP_FRAMES)
            print(f"⚡ Skip frames: {self.config.SKIP_FRAMES}")
        elif key == ord('-'):
            self.config.SKIP_FRAMES = max(self.config.SKIP_FRAMES - 1, Config.MIN_SKIP_FRAMES)
            print(f"⚡ Skip frames: {self.config.SKIP_FRAMES}")

        return True



    def _print_final_statistics(self):
        """Print final system statistics"""
        print("\n" + "="*60)
        print("📊 FINAL STATISTICS")
        print("="*60)

        if self.fps_list:
            avg_fps = sum(self.fps_list) / len(self.fps_list)
            print(f"Average FPS: {avg_fps:.2f}")

        print(f"Total Frames Processed: {self.frame_count}")
        print(f"Total HNSW Queries: {self.total_hnsw_queries}")
        print(f"New Persons Created: {self.total_new_persons}")
        print(f"Persons Matched: {self.total_matched_persons}")

        # Calculate efficiency
        if self.frame_count > 0:
            queries_per_frame = self.total_hnsw_queries / self.frame_count
            print(f"HNSW Queries per Frame: {queries_per_frame:.2f}")
            print(f"Efficiency: {(1 - queries_per_frame) * 100:.1f}% reduction in DB queries")

        print(f"Active Tracks: {self.person_tracker.get_active_tracks_count()}")
        print(f"Total Database Entries: {self.hnsw_db.index.get_current_count()}")
        print("="*60)

        DisplayManager.print_statistics(self.fps_list, self.hardware_info)