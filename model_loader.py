import torch
from transformers import AutoModel
from PIL import Image
from attribute import Attribute
from ultralytics import YOLO
import cv2

class ModelConfig:
    """Configuration for model inference"""
    YOLO_CONF = 0.5
    YOLO_IOU = 0.7
    BOX_COLOR = (0, 255, 0)
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.6
    FONT_THICKNESS = 2


def get_hardware_info():
    """Detect available hardware"""
    cuda_available = torch.cuda.is_available()
    return {
        "cuda_available": cuda_available,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU"
    }


def load_models(genderage_onnx_path):
    """
    Load all models: YOLO person detector, YOLO face detector, and gender-age model

    Args:
        genderage_onnx_path: Path to gender-age ONNX model

    Returns:
        tuple: (yolo_face_person, insight_face, hardware_info)
    """
    print("🔥 Loading models...")

    hardware_info = get_hardware_info()
    device = torch.device("cuda" if hardware_info["cuda_available"] else "cpu")
    dtype = torch.float16 if hardware_info["cuda_available"] else torch.float32

    print(f"   Device: {hardware_info['device_name']}")

    # Load YOLO Face-Person Detector
    print("   Loading YOLO Face-Person detector...")
    yolo_face_person = AutoModel.from_pretrained(
        "iitolstykh/YOLO-Face-Person-Detector",
        trust_remote_code=True,
        local_files_only=False,  # Set True if already downloaded
        dtype=dtype
    ).to(device)

    # Load InsightFace Gender-Age Model
    print("   Loading Gender-Age model...")
    insight = Attribute(model_file=genderage_onnx_path)
    insight.prepare(ctx_id=0 if hardware_info["cuda_available"] else -1)

    # Warmup
    print("   Warming up models...")
    dummy = Image.new("RGB", (640, 480))
    with torch.no_grad():
        _ = yolo_face_person(dummy, conf=0.5, iou=0.7)

    print("✅ Models loaded successfully!")

    return yolo_face_person, insight, hardware_info