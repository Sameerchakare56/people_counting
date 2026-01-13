import json


# ==============================
# Configuration
# ==============================
class CameraConfig:
    def __init__(self, cam_id, src, cam_type="occupancy", line_position=None, sections=None, visualize=True):
        self.cam_id = cam_id
        self.src = src
        self.cam_type = cam_type
        self.line_position = line_position or {}
        self.sections = sections or []
        self.visualize = visualize

# Load Camera Configs from JSON
def load_camera_configs(json_path="camera_config_test.json"):
    with open(json_path, "r") as f:
        data = json.load(f)

    configs = []
    for cam in data["cameras"]:
        configs.append(
            CameraConfig(
                cam_id = cam.get("cam_id"),
                src = cam.get("src"),
                cam_type = cam.get("cam_type", "occupancy"),
                line_position = cam.get("line_position", {}),
                sections = cam.get("sections", []),
                visualize = cam.get("visualize", True)
            )
        )
    return configs
