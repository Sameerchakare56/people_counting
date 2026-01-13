import cv2
import time
import numpy as np
from PIL import Image
import torch
import logging

# ==============================
# Logging Setup
# ==============================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("detection_log.txt")
    ]
)



log = logging.getLogger("DETECTION_PIPELINE")


class DetectionResult:
    """Container for detection results"""

    def __init__(self):
        self.person_boxes = []  # List of (x1, y1, x2, y2)
        self.face_boxes = []  # List of (x1, y1, x2, y2)
        self.face_attributes = []  # List of (gender, age)
        self.fps = 0.0


# ==============================
# Person-Only Detection (FOR TRACKING)
# ==============================
def process_frame_person_only(frame, yolo_face_person, conf=0.5, iou=0.7):
    """
    Fast person detection for tracking pipeline.
    Returns: list of person bboxes [(x1, y1, x2, y2), ...]
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    with torch.no_grad():
        yolo_out = yolo_face_person(pil_img, conf=conf, iou=iou)[0]

    person_boxes = []
    h, w = frame.shape[:2]

    for det in yolo_out.boxes:
        cls_name = yolo_out.names[int(det.cls)]
        if cls_name == "person":
            x1, y1, x2, y2 = det.xyxy[0].cpu().numpy().astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 > x1 and y2 > y1:
                person_boxes.append((x1, y1, x2, y2))

    return person_boxes


# ==============================
# Face + Gender/Age Detection (FOR VISUALIZATION ONLY)
# ==============================
def process_frame_face_attributes(frame, yolo_face_person, insight, conf=0.5, iou=0.7):
    """
    Detect faces and get gender/age attributes.
    Used only when visualization is needed.
    Returns: DetectionResult with face_boxes and face_attributes
    """
    start = time.time()
    result = DetectionResult()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    # YOLO Detection for faces only
    with torch.no_grad():
        yolo_out = yolo_face_person(pil_img, conf=conf, iou=iou)[0]

    face_objs = []
    h, w = frame.shape[:2]

    for det in yolo_out.boxes:
        cls_name = yolo_out.names[int(det.cls)]
        if cls_name == "face":
            x1, y1, x2, y2 = det.xyxy[0].cpu().numpy().astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            if x2 > x1 and y2 > y1:
                result.face_boxes.append((x1, y1, x2, y2))
                face_objs.append(type("Face", (), {"bbox": np.array([x1, y1, x2, y2])}))

    # Gender-Age inference
    if len(face_objs) > 0 and insight is not None:
        try:
            attributes = insight.get_batch(frame, face_objs)
            result.face_attributes = attributes
        except Exception as e:
            log.warning(f"InsightFace error: {e}")
            result.face_attributes = [(0, 0)] * len(face_objs)

    result.fps = 1.0 / (time.time() - start)

    return result


# ==============================
# LEGACY: Dual Detection (DEPRECATED - kept for compatibility)
# ==============================
def process_frame_dual_detection(frame, yolo_face_person, insight=None, conf=0.5, iou=0.7):
    """
    DEPRECATED: Use process_frame_person_only() for tracking instead.
    This function now just returns person boxes for backward compatibility.
    """
    return process_frame_person_only(frame, yolo_face_person, conf, iou)


# ==============================
# Drawing Functions
# ==============================
def draw_detections(frame, result, show_person=True, show_face=True, show_attributes=True):
    """Draw detection results on frame"""
    if show_person:
        for x1, y1, x2, y2 in result.person_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Person", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    if show_face:
        for i, (x1, y1, x2, y2) in enumerate(result.face_boxes):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            if show_attributes and i < len(result.face_attributes):
                gender, age = result.face_attributes[i]
                label = f"{'M' if gender == 1 else 'F'}, {age}"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    cv2.putText(frame, f"FPS: {result.fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    return frame


def draw_face_attributes_on_frame(frame, face_result):
    """
    Draw only face attributes (gender/age) on frame.
    Used for visualization with face detection results.

    Args:
        frame: frame to draw on
        face_result: DetectionResult from process_frame_face_attributes()
    """
    for i, (x1, y1, x2, y2) in enumerate(face_result.face_boxes):
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

        if i < len(face_result.face_attributes):
            gender, age = face_result.face_attributes[i]
            label = f"{'M' if gender == 1 else 'F'}, {age}"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    return frame,gender,age