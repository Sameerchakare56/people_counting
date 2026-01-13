import numpy as np
from scipy.spatial import distance as dist
import time
from collections import deque, defaultdict


# ==============================
# Smart Tracker (Optimized) - now stores bbox per object
# ==============================
class SmartTracker:
    def __init__(self, max_lost=30, max_distance=100):
        self.next_id = 1
        self.objects = {}  # id -> centroid (x,y)
        self.bboxes = {}  # id -> bbox (x1,y1,x2,y2)
        self.lost = {}  # id -> lost frames
        self.max_lost = max_lost
        self.max_distance = max_distance

    def update(self, detections):
        """
        detections: list of bboxes [(x1,y1,x2,y2), ...]
        returns: tracked list [(id, (cx,cy), (x1,y1,x2,y2)), ...], new_ids, removed_ids
        """
        removed_ids = []
        new_ids = []

        if len(detections) == 0:
            # increment lost counters and remove if exceeded
            for oid in list(self.lost.keys()):
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    removed_ids.append(oid)
                    self.objects.pop(oid, None)
                    self.bboxes.pop(oid, None)
                    self.lost.pop(oid, None)
            # return current tracked objects
            tracked = [(oid, tuple(self.objects[oid]), tuple(self.bboxes[oid])) for oid in self.objects.keys()]
            return tracked, new_ids, removed_ids

        # compute centroids for detections
        input_centroids = np.array([((x1 + x2) // 2, (y1 + y2) // 2) for (x1, y1, x2, y2) in detections])

        # if no existing tracked objects, register all detections
        if len(self.objects) == 0:
            for i, c in enumerate(input_centroids):
                oid = self.next_id
                self.objects[oid] = tuple(c)
                self.bboxes[oid] = tuple(detections[i])
                self.lost[oid] = 0
                new_ids.append(oid)
                self.next_id += 1
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = np.array([self.objects[o] for o in objectIDs])

            # distance matrix
            D = dist.cdist(objectCentroids, input_centroids)

            # greedy assignment: rows sorted by min distance
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue

                oid = objectIDs[row]
                self.objects[oid] = tuple(input_centroids[col])
                self.bboxes[oid] = tuple(detections[col])
                self.lost[oid] = 0
                used_rows.add(row)
                used_cols.add(col)

            # increment lost for unmatched existing object rows
            for row in set(range(D.shape[0])) - used_rows:
                oid = objectIDs[row]
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    removed_ids.append(oid)
                    self.objects.pop(oid, None)
                    self.bboxes.pop(oid, None)
                    self.lost.pop(oid, None)

            # register new detections for unmatched cols
            for col in set(range(D.shape[1])) - used_cols:
                oid = self.next_id
                self.objects[oid] = tuple(input_centroids[col])
                self.bboxes[oid] = tuple(detections[col])
                self.lost[oid] = 0
                new_ids.append(oid)
                self.next_id += 1

        tracked = [(oid, tuple(self.objects[oid]), tuple(self.bboxes[oid])) for oid in self.objects.keys()]
        return tracked, new_ids, removed_ids


# ==============================
# FIXED: Line Crossing Tracker with Support for Diagonal Lines
# ==============================
class LineCrossingTracker:
    def __init__(self, line_y=None, direction="down", buffer=25, p1=None, p2=None):
        """
        Initialize line crossing tracker

        Args:
            line_y: Y-coordinate for horizontal line (legacy support)
            direction: "down", "up", "forward", or "backward"
            buffer: Buffer zone around the line
            p1: First point of line [x1, y1]
            p2: Second point of line [x2, y2]
        """
        # Support both old (line_y) and new (p1, p2) configurations
        if p1 is not None and p2 is not None:
            self.p1 = np.array(p1)
            self.p2 = np.array(p2)
            self.line_y = int((p1[1] + p2[1]) / 2)  # Average y for compatibility
            self.use_diagonal = True

            # Calculate line parameters for diagonal line
            self.line_vec = self.p2 - self.p1
            self.line_length = np.linalg.norm(self.line_vec)
            if self.line_length > 0:
                self.line_normal = np.array([-self.line_vec[1], self.line_vec[0]]) / self.line_length
            else:
                self.line_normal = np.array([0, 1])
        else:
            self.line_y = line_y if line_y is not None else 270
            self.p1 = np.array([0, self.line_y])
            self.p2 = np.array([640, self.line_y])
            self.use_diagonal = False
            self.line_normal = np.array([0, 1])  # Perpendicular to horizontal line

        self.direction = direction
        self.buffer = buffer
        self.positions = {}
        self.crossed_ids = {}
        self.count = 0
        self.last_side = {}
        self.crossing_cooldown = 2.0  # seconds between allowed crosses per id

        print(f"    🎯 Line initialized: p1={self.p1}, p2={self.p2}, direction={direction}, buffer={buffer}")

    def point_to_line_distance(self, point):
        """
        Calculate signed distance from point to line
        Positive = one side, Negative = other side
        """
        point = np.array(point)
        # Vector from p1 to point
        v = point - self.p1
        # Project onto normal vector
        distance = np.dot(v, self.line_normal)
        return distance

    def update(self, tracked_objects):
        """
        tracked_objects: list of tuples (id, centroid, bbox)
        """
        new_crossings = 0
        current_ids = set()
        current_frame = time.time()

        for oid, center, _bbox in tracked_objects:
            x, y = center
            current_ids.add(oid)

            # Calculate distance to line
            distance = self.point_to_line_distance(center)

            # Determine which side of the line the object is on
            if abs(distance) < self.buffer:
                current_side = 'buffer'
            elif distance > 0:
                current_side = 'positive'  # One side of the line
            else:
                current_side = 'negative'  # Other side of the line

            # Initialize tracking for new objects
            if oid not in self.positions:
                self.positions[oid] = deque(maxlen=20)
                self.last_side[oid] = current_side

            self.positions[oid].append(distance)

            # Check for line crossing
            if oid in self.last_side and self.last_side[oid] in ['positive', 'negative']:
                if current_side in ['positive', 'negative'] and self.last_side[oid] != current_side:

                    # Check cooldown
                    last_cross_time = self.crossed_ids.get(oid, 0)
                    if (current_frame - last_cross_time) > self.crossing_cooldown:

                        # Determine crossing direction based on configuration
                        crossed = False

                        if self.direction in ["down", "forward"]:
                            # negative -> positive crossing
                            if self.last_side[oid] == 'negative' and current_side == 'positive':
                                crossed = True
                                print(f"    ✅ Entry {self.count + 1} | ID {oid} crossed {self.direction.upper()}")

                        elif self.direction in ["up", "backward"]:
                            # positive -> negative crossing
                            if self.last_side[oid] == 'positive' and current_side == 'negative':
                                crossed = True
                                print(f"    ❌ Exit {self.count + 1} | ID {oid} crossed {self.direction.upper()}")

                        if crossed:
                            self.crossed_ids[oid] = current_frame
                            self.count += 1
                            new_crossings += 1

            # Update last known side (only if not in buffer)
            if current_side in ['positive', 'negative']:
                self.last_side[oid] = current_side

        # Cleanup missing ids
        for oid in list(self.positions.keys()):
            if oid not in current_ids:
                del self.positions[oid]
                self.last_side.pop(oid, None)

        return new_crossings


# ==============================
# Section Analytics (Simplified)
# ==============================
class SectionAnalytics:
    def __init__(self, sections):
        self.sections = sections
        self.visit_counts = defaultdict(int)
        self.current_occupancy = defaultdict(set)

    def point_in_polygon(self, point, polygon):
        x, y = point
        n = len(polygon)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside

    def update(self, tracked_objects):
        current_frame_occupancy = defaultdict(set)

        for oid, center, _bbox in tracked_objects:
            for section in self.sections:
                section_name = section['name']
                polygon = section['polygon']

                if self.point_in_polygon(center, polygon):
                    current_frame_occupancy[section_name].add(oid)
                    if oid not in self.current_occupancy[section_name]:
                        self.visit_counts[section_name] += 1

        self.current_occupancy = current_frame_occupancy

    def get_section_stats(self):
        stats = {}
        for section in self.sections:
            section_name = section['name']
            stats[section_name] = {
                'occupancy': len(self.current_occupancy[section_name]),
                'visits': self.visit_counts[section_name]
            }
        return stats