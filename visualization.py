import cv2
import numpy as np

# ==============================
# Visualization
# ==============================
def visualize_frames(frame_queue, stop_event, global_stats):
    last_frames = {}
    while not stop_event.is_set():
        try:
            while not frame_queue.empty():
                cam_id, frame = frame_queue.get_nowait()
                last_frames[cam_id] = frame

            for cam_id, frame in list(last_frames.items()):
                cv2.imshow(f"{cam_id}", frame)

            # Stats dashboard
            if global_stats:
                stats_img = np.zeros((450, 550, 3), dtype=np.uint8)
                y = 35

                # Title
                cv2.putText(stats_img, "=== STORE ANALYTICS ===", (30, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                y += 50

                # Entry/Exit stats
                entry = global_stats.get('total_entry', 0)
                exit_c = global_stats.get('total_exit', 0)
                inside = max(0, entry - exit_c)

                cv2.rectangle(stats_img, (20, y-5), (530, y+105), (50, 50, 50), -1)
                cv2.rectangle(stats_img, (20, y-5), (530, y+105), (100, 100, 100), 2)

                cv2.putText(stats_img, f"Total Entry:  {entry}", (35, y+25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(stats_img, f"Total Exit:   {exit_c}", (35, y+55),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(stats_img, f"Current Inside: {inside}", (35, y+90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                y += 130

                # Occupancy stats
                cv2.putText(stats_img, "Occupancy Cameras:", (30, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y += 35

                for key, value in sorted(global_stats.items()):
                    if 'occupancy' in key:
                        name = key.replace('_occupancy', '')
                        cv2.putText(stats_img, f"  {name}: {value} people", (45, y),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                        y += 28

                cv2.imshow("Stats Dashboard", stats_img)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()
                break
        except Exception:
            # keep UI responsive if a frame has an issue
            pass
    cv2.destroyAllWindows()