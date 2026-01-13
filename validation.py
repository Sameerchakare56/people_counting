from pydantic import BaseModel
from typing import Optional, List, Dict


# ---------- Camera Data for Dashboard ----------
class CameraData(BaseModel):
    camera_id: str
    timestamp: str
    event_type: str
    occupancy: int
    entered: int
    exited: int
    age_groups: Dict[str, int] = {}  # FIXED (replaces wrong age_group:int)


# ---------- Gender Age Stats ----------
class GenderAgeStats(BaseModel):
    male: int
    female: int
    age_groups: Dict[str, int]


# ---------- Floor Summary Model ----------
class FloorSummary(BaseModel):
    total_entry: int
    total_exit: int
    occupancy: int
    heatmap_image: Optional[str] = None


# ---------- Dashboard Floor Response ----------
class FloorResponse(BaseModel):
    floor_id: str
    summary: FloorSummary
    cameras: List[CameraData]
    gender_age_stats: GenderAgeStats


# ---------- Camera Info for Floor Dashboard ----------
class CameraInfo(BaseModel):
    camera_id: str
    entry: int
    exit: int
    male: int
    female: int
    occupancy: int
    age_groups: Dict[str, int] = {}  # REQUIRED


# ---------- Dashboard Response ----------
class DashboardResponse(BaseModel):
    status: str
    timestamp: str
    floors: List[FloorResponse]


# ---------- FloorData for Floor Dashboard ----------
class FloorData(BaseModel):
    floor: str
    cameras: List[CameraInfo]
