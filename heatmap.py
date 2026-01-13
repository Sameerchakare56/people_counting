import cv2
import numpy as np


HEATMAP_DECAY_RATE = 0.99995  #0.999    #0.97
HEATMAP_RADIUS = 15 #25


def generate_heatmap_blob(heatmap_array, tracked_count, background_frame=None):
    """
    Generate heatmap overlay on the original frame.
    heatmap_array: float32 array (H x W)
    background_frame: original BGR frame (H x W x 3)
    """
    try:
        # If no heatmap data, create empty heatmap
        if heatmap_array is None or heatmap_array.size == 0:
            return None

        h, w = heatmap_array.shape[:2]

        # Create heatmap colored (JET)
        heat_norm = cv2.normalize(heatmap_array, None, 0, 255, cv2.NORM_MINMAX)
        heat_uint8 = heat_norm.astype(np.uint8)
        heat_colored = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)

        # ------------- NEW PART: OVERLAY ON REAL FRAME ----------------
        if background_frame is not None:
            background_frame = cv2.resize(background_frame, (w, h))
            overlay = cv2.addWeighted(background_frame, 0.6, heat_colored, 0.4, 0)
        else:
            # fallback to heatmap only
            overlay = heat_colored

        # Draw count text
        cv2.putText(overlay, f"Tracked: {tracked_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Encode JPEG
        success, encoded = cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return encoded.tobytes() if success else None

    except Exception as e:
        print("Heatmap Overlay error:", e)
        return None

# -----------------------
# Heatmap Generator Class
# -----------------------
# -----------------------
# Heatmap Generator Class
# -----------------------
class HeatmapGenerator:
    """Generates heatmaps for person tracking"""
    def __init__(self, frame_shape, decay_rate=HEATMAP_DECAY_RATE, radius=HEATMAP_RADIUS):
        self.h, self.w = frame_shape[:2]
        self.heatmap = np.zeros((self.h, self.w), dtype=np.float32)
        self.decay_rate = decay_rate
        self.radius = radius
        self.tracked_count = 0

    def update(self, person_locations):
      # 1. Slow decay (keeps heat for long time)
      self.heatmap *= self.decay_rate

    # 2. Count persons
      self.tracked_count = len(person_locations)

    # ------------------------------
    # Correct crowd → heat formula
    # ------------------------------
      if self.tracked_count == 0:
        return  # no heat added if no people

      elif self.tracked_count == 1:
        heat_value = 0.10      # green

      elif 2 <= self.tracked_count <= 3:
        heat_value = 0.25      # yellow/orange

      elif 4 <= self.tracked_count <= 6:
        heat_value = 0.40      # deeper orange

      elif 7 <= self.tracked_count <= 10:
        heat_value = 0.60      # red-ish

      else:  # 10+ people
        heat_value = 1.00      # strong red

    # Add heat to positions
      for (x, y) in person_locations:
        x = max(0, min(x, self.w - 1))
        y = max(0, min(y, self.h - 1))
        cv2.circle(self.heatmap, (x, y), self.radius, heat_value, -1)



    def get_heatmap(self):
        return self.heatmap.copy()

    def get_tracked_count(self):
        return self.tracked_count

    def reset(self):
        self.heatmap = np.zeros((self.h, self.w), dtype=np.float32)
        self.tracked_count = 0
