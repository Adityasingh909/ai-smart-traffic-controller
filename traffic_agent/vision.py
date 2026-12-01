"""Image Processing and Vehicle Detection layer for the Smart Traffic Controller.

Pipeline stages (matching the system architecture):
1. Capture Traffic (camera frame / uploaded image / synthetic intersection snapshot)
2. Process Images (resize, normalize, asphalt background estimation, ROI masking)
3. Detect Vehicles (connected-component blob detection via NumPy/PIL, or OpenCV/YOLO if installed)
4. Analyze Density (lane-by-lane vehicle count, bounding boxes, and PCU density)
"""

from __future__ import annotations

import base64
import io
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from traffic_agent.models import Direction, LaneState, VehicleType

try:
    import cv2  # type: ignore
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

try:
    from ultralytics import YOLO  # type: ignore
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False


@dataclass
class DetectedVehicleBox:
    """Bounding box and classification for a detected vehicle."""

    direction: Direction
    x1: int
    y1: int
    x2: int
    y2: int
    vehicle_type: VehicleType
    confidence: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "direction": self.direction.value,
            "bbox": [self.x1, self.y1, self.x2, self.y2],
            "vehicle_type": self.vehicle_type.value,
            "confidence": round(self.confidence, 2),
        }


@dataclass
class VisionDetectionResult:
    """Output of the computer vision traffic analyzer."""

    backend: str
    image_width: int
    image_height: int
    lane_states: Dict[Direction, LaneState]
    detections: List[DetectedVehicleBox] = field(default_factory=list)
    annotated_image_b64: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "backend": self.backend,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "lanes": {d.value: ls.to_dict() for d, ls in self.lane_states.items()},
            "detections": [det.to_dict() for det in self.detections],
            "total_detected": len(self.detections),
            "annotated_image_b64": self.annotated_image_b64,
            "notes": self.notes,
        }


def _connected_components_boxes(mask: np.ndarray, min_area: int = 45) -> List[Tuple[int, int, int, int, int]]:
    """Pure-NumPy connected-component bounding box extractor (4-connectivity)."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    boxes: List[Tuple[int, int, int, int, int]] = []

    ys, xs = np.where(mask)
    if len(ys) == 0:
        return boxes

    # Iterative DFS over foreground pixels
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        stack = [(start_y, start_x)]
        visited[start_y, start_x] = True
        min_y = max_y = start_y
        min_x = max_x = start_x
        area = 0

        while stack:
            cy, cx = stack.pop()
            area += 1
            if cy < min_y:
                min_y = cy
            elif cy > max_y:
                max_y = cy
            if cx < min_x:
                min_x = cx
            elif cx > max_x:
                max_x = cx

            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))

        if area >= min_area:
            boxes.append((min_x, min_y, max_x + 1, max_y + 1, area))

    return boxes


class TrafficVisionDetector:
    """Detects vehicles across 4-way intersection ROIs or single-road camera frames."""

    # Normalized ROIs (x1, y1, x2, y2) on a top-down 4-way intersection camera image
    FOUR_WAY_ROIS: Dict[Direction, Tuple[float, float, float, float]] = {
        Direction.NORTH: (0.37, 0.02, 0.49, 0.36),
        Direction.SOUTH: (0.51, 0.64, 0.63, 0.98),
        Direction.WEST: (0.02, 0.51, 0.36, 0.63),
        Direction.EAST: (0.64, 0.37, 0.98, 0.49),
    }

    def __init__(self, preferred_backend: str = "auto") -> None:
        self.preferred_backend = preferred_backend
        self._yolo_model = None

    @property
    def active_backend(self) -> str:
        if self.preferred_backend == "yolo" and HAS_YOLO:
            return "yolov8"
        if self.preferred_backend == "opencv" and HAS_OPENCV:
            return "opencv_contour"
        if self.preferred_backend == "auto":
            if HAS_YOLO:
                return "yolov8"
            if HAS_OPENCV:
                return "opencv_contour"
        return "pil_numpy_vision"

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        mode: str = "four_way",
        single_direction: Direction = Direction.NORTH,
    ) -> VisionDetectionResult:
        """Process an uploaded image and detect vehicles."""
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return self.analyze_image(img, mode=mode, single_direction=single_direction)

    def analyze_image(
        self,
        img: Image.Image,
        mode: str = "four_way",
        single_direction: Direction = Direction.NORTH,
    ) -> VisionDetectionResult:
        """Analyze a PIL image using the active vision backend."""
        resized = img.resize((640, 640), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.uint8)

        if self.active_backend == "yolov8":
            return self._detect_with_yolo(resized, arr, mode, single_direction)
        if self.active_backend == "opencv_contour":
            return self._detect_with_opencv(resized, arr, mode, single_direction)
        return self._detect_with_pil_numpy(resized, arr, mode, single_direction)

    def _classify_blob(
        self,
        patch: np.ndarray,
        box_w: int,
        box_h: int,
        area: int,
    ) -> Tuple[VehicleType, float]:
        """Classify a detected vehicle blob by footprint and emergency color signature."""
        # Check for emergency light signature (bright red + white/blue roof accents)
        r = patch[:, :, 0].astype(np.float32)
        g = patch[:, :, 1].astype(np.float32)
        b = patch[:, :, 2].astype(np.float32)

        bright_white = np.mean((r > 215) & (g > 215) & (b > 215))
        emergency_red = np.mean((r > 195) & (g < 85) & (b < 95))
        emergency_blue = np.mean((b > 195) & (r < 95) & (g < 140))

        if (bright_white > 0.25 and emergency_red > 0.08) or (
            emergency_red > 0.12 and emergency_blue > 0.05
        ):
            return VehicleType.EMERGENCY, 0.91

        major_dim = max(box_w, box_h)
        minor_dim = max(1, min(box_w, box_h))
        aspect = major_dim / minor_dim

        if area < 150 or minor_dim <= 9:
            return VehicleType.MOTORCYCLE, 0.78
        if major_dim >= 34 or area >= 680:
            if aspect > 1.9:
                return VehicleType.BUS, 0.84
            return VehicleType.TRUCK, 0.82
        return VehicleType.CAR, 0.88

    def _detect_with_pil_numpy(
        self,
        img: Image.Image,
        arr: np.ndarray,
        mode: str,
        single_direction: Direction,
    ) -> VisionDetectionResult:
        """Pure PIL + NumPy foreground/asphalt segmentation and blob detector."""
        w, h = img.size
        gray = np.asarray(img.convert("L").filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32)

        # Estimate local road asphalt tone in each ROI and isolate non-asphalt vehicle bodies
        rois: Dict[Direction, Tuple[float, float, float, float]]
        if mode == "single_lane":
            rois = {single_direction: (0.05, 0.08, 0.95, 0.92)}
        else:
            rois = self.FOUR_WAY_ROIS

        detections: List[DetectedVehicleBox] = []
        lane_states: Dict[Direction, LaneState] = {d: LaneState(direction=d) for d in Direction}

        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)

        for direction, (rx1, ry1, rx2, ry2) in rois.items():
            x1, y1 = int(rx1 * w), int(ry1 * h)
            x2, y2 = int(rx2 * w), int(ry2 * h)
            roi_rgb = arr[y1:y2, x1:x2]
            roi_gray = gray[y1:y2, x1:x2]

            if roi_gray.size == 0:
                continue

            # Road asphalt median luminance + saturation/color contrast
            bg_luma = float(np.median(roi_gray))
            bg_rgb = np.median(roi_rgb.reshape(-1, 3), axis=0)
            rgb_dist = np.linalg.norm(roi_rgb.astype(np.float32) - bg_rgb, axis=2)
            luma_diff = np.abs(roi_gray - bg_luma)

            # Ignore thin white/yellow lane markings by requiring minimum area after morphological close/open
            fg = (rgb_dist > 28.0) | (luma_diff > 26.0)

            # Simple 3x3 binary erosion then dilation (opening) to remove thin lane dashes & noise
            pad = np.pad(fg, 1, mode="constant", constant_values=False)
            eroded = (
                pad[:-2, 1:-1]
                & pad[2:, 1:-1]
                & pad[1:-1, :-2]
                & pad[1:-1, 2:]
                & pad[1:-1, 1:-1]
            )
            pad_e = np.pad(eroded, 1, mode="constant", constant_values=False)
            cleaned = (
                pad_e[:-2, 1:-1]
                | pad_e[2:, 1:-1]
                | pad_e[1:-1, :-2]
                | pad_e[1:-1, 2:]
                | pad_e[1:-1, 1:-1]
            )

            boxes = _connected_components_boxes(cleaned, min_area=55)

            # Draw ROI outline
            draw.rectangle([x1, y1, x2, y2], outline=(96, 165, 250), width=2)
            draw.text((x1 + 4, y1 + 4), direction.value, fill=(147, 197, 253))

            breakdown: Dict[str, int] = {}
            weighted_density = 0.0
            emergency_count = 0

            for bx1, by1, bx2, by2, area in boxes:
                bw = bx2 - bx1
                bh = by2 - by1
                # Filter out overly long thin markings
                if bw < 6 or bh < 6:
                    continue
                if max(bw, bh) > 0.75 * max(x2 - x1, y2 - y1) and min(bw, bh) < 10:
                    continue

                gx1, gy1, gx2, gy2 = x1 + bx1, y1 + by1, x1 + bx2, y1 + by2
                patch = roi_rgb[by1:by2, bx1:bx2]
                vtype, conf = self._classify_blob(patch, bw, bh, area)

                detections.append(
                    DetectedVehicleBox(
                        direction=direction,
                        x1=gx1,
                        y1=gy1,
                        x2=gx2,
                        y2=gy2,
                        vehicle_type=vtype,
                        confidence=conf,
                    )
                )

                breakdown[vtype.value] = breakdown.get(vtype.value, 0) + 1
                weighted_density += vtype.pcu_weight
                if vtype == VehicleType.EMERGENCY:
                    emergency_count += 1

                box_color = (239, 68, 68) if vtype == VehicleType.EMERGENCY else (34, 197, 94)
                draw.rectangle([gx1, gy1, gx2, gy2], outline=box_color, width=2)
                draw.text((gx1, max(0, gy1 - 11)), vtype.value[:3].upper(), fill=box_color)

            lane_states[direction] = LaneState(
                direction=direction,
                vehicle_count=sum(breakdown.values()),
                weighted_density=round(weighted_density, 2),
                has_emergency=emergency_count > 0,
                emergency_count=emergency_count,
                type_breakdown=breakdown,
            )

        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return VisionDetectionResult(
            backend="pil_numpy_vision",
            image_width=w,
            image_height=h,
            lane_states=lane_states,
            detections=detections,
            annotated_image_b64=b64,
            notes="Detected via PIL + NumPy asphalt background segmentation and connected-component blob analysis.",
        )

    def _detect_with_opencv(
        self,
        img: Image.Image,
        arr: np.ndarray,
        mode: str,
        single_direction: Direction,
    ) -> VisionDetectionResult:
        """OpenCV contour-based vehicle detector when cv2 is installed."""
        # Uses adaptive thresholding + morphology + cv2.findContours
        w, h = img.size
        rois = (
            {single_direction: (0.05, 0.08, 0.95, 0.92)}
            if mode == "single_lane"
            else self.FOUR_WAY_ROIS
        )
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        detections: List[DetectedVehicleBox] = []
        lane_states: Dict[Direction, LaneState] = {d: LaneState(direction=d) for d in Direction}

        for direction, (rx1, ry1, rx2, ry2) in rois.items():
            x1, y1, x2, y2 = int(rx1 * w), int(ry1 * h), int(rx2 * w), int(ry2 * h)
            roi = arr[y1:y2, x1:x2]
            gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            median_val = float(np.median(blur))
            diff = cv2.absdiff(blur, np.full_like(blur, int(median_val)))
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            kernel = np.ones((3, 3), np.uint8)
            cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            draw.rectangle([x1, y1, x2, y2], outline=(96, 165, 250), width=2)
            breakdown: Dict[str, int] = {}
            weighted_density = 0.0
            emergency_count = 0

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 55:
                    continue
                bx, by, bw, bh = cv2.boundingRect(cnt)
                gx1, gy1, gx2, gy2 = x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh
                patch = roi[by : by + bh, bx : bx + bw]
                vtype, conf = self._classify_blob(patch, bw, bh, int(area))
                detections.append(
                    DetectedVehicleBox(direction, gx1, gy1, gx2, gy2, vtype, conf)
                )
                breakdown[vtype.value] = breakdown.get(vtype.value, 0) + 1
                weighted_density += vtype.pcu_weight
                if vtype == VehicleType.EMERGENCY:
                    emergency_count += 1
                box_color = (239, 68, 68) if vtype == VehicleType.EMERGENCY else (34, 197, 94)
                draw.rectangle([gx1, gy1, gx2, gy2], outline=box_color, width=2)

            lane_states[direction] = LaneState(
                direction=direction,
                vehicle_count=sum(breakdown.values()),
                weighted_density=round(weighted_density, 2),
                has_emergency=emergency_count > 0,
                emergency_count=emergency_count,
                type_breakdown=breakdown,
            )

        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        return VisionDetectionResult(
            backend="opencv_contour",
            image_width=w,
            image_height=h,
            lane_states=lane_states,
            detections=detections,
            annotated_image_b64=base64.b64encode(buf.getvalue()).decode("ascii"),
            notes="Detected via OpenCV GaussianBlur + morphological contour analysis.",
        )

    def _detect_with_yolo(
        self,
        img: Image.Image,
        arr: np.ndarray,
        mode: str,
        single_direction: Direction,
    ) -> VisionDetectionResult:
        """YOLOv8 inference if ultralytics is installed."""
        if self._yolo_model is None:
            self._yolo_model = YOLO("yolov8n.pt")
        results = self._yolo_model(arr, verbose=False)
        vehicle_classes = {2: VehicleType.CAR, 3: VehicleType.MOTORCYCLE, 5: VehicleType.BUS, 7: VehicleType.TRUCK}
        w, h = img.size
        rois = (
            {single_direction: (0.0, 0.0, 1.0, 1.0)}
            if mode == "single_lane"
            else self.FOUR_WAY_ROIS
        )
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        detections: List[DetectedVehicleBox] = []
        lane_states: Dict[Direction, LaneState] = {d: LaneState(direction=d) for d in Direction}

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in vehicle_classes:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                cx, cy = (x1 + x2) / (2 * w), (y1 + y2) / (2 * h)
                matched_dir = None
                for d, (rx1, ry1, rx2, ry2) in rois.items():
                    if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                        matched_dir = d
                        break
                if matched_dir is None:
                    continue
                vtype = vehicle_classes[cls_id]
                conf = float(box.conf[0])
                detections.append(DetectedVehicleBox(matched_dir, x1, y1, x2, y2, vtype, conf))
                ls = lane_states[matched_dir]
                ls.vehicle_count += 1
                ls.weighted_density += vtype.pcu_weight
                ls.type_breakdown[vtype.value] = ls.type_breakdown.get(vtype.value, 0) + 1
                draw.rectangle([x1, y1, x2, y2], outline=(34, 197, 94), width=2)

        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        return VisionDetectionResult(
            backend="yolov8",
            image_width=w,
            image_height=h,
            lane_states=lane_states,
            detections=detections,
            annotated_image_b64=base64.b64encode(buf.getvalue()).decode("ascii"),
            notes="Detected via Ultralytics YOLOv8 object detector.",
        )

    def render_synthetic_camera_frame(
        self,
        counts: Dict[Direction, int],
        emergency_directions: Optional[List[Direction]] = None,
        seed: int = 42,
    ) -> bytes:
        """Render a crisp top-down 640x640 synthetic traffic camera snapshot for vision testing."""
        rng = random.Random(seed)
        emergency_set = set(emergency_directions or [])
        w, h = 640, 640
        img = Image.new("RGB", (w, h), (38, 88, 52))
        draw = ImageDraw.Draw(img)

        # Draw city blocks and asphalt roads
        road_color = (56, 62, 72)
        draw.rectangle([230, 0, 410, h], fill=road_color)
        draw.rectangle([0, 230, w, 410], fill=road_color)

        # Subtle center lines (broken thin lines so morphological filter ignores them)
        for pos in range(10, 215, 24):
            draw.line([320, pos, 320, pos + 10], fill=(220, 190, 90), width=2)
            draw.line([320, 425 + pos, 320, 435 + pos], fill=(220, 190, 90), width=2)
            draw.line([pos, 320, pos + 10, 320], fill=(220, 190, 90), width=2)
            draw.line([425 + pos, 320, 435 + pos, 320], fill=(220, 190, 90), width=2)

        car_colors = [
            (59, 130, 246),
            (239, 68, 68),
            (245, 158, 11),
            (226, 232, 240),
            (16, 185, 129),
            (168, 85, 247),
        ]

        # Place vehicles cleanly inside each approach ROI in 2 sub-lanes so blobs stay separable
        def place_lane(direction: Direction, count: int) -> None:
            rx1, ry1, rx2, ry2 = self.FOUR_WAY_ROIS[direction]
            x1, y1, x2, y2 = int(rx1 * w), int(ry1 * h), int(rx2 * w), int(ry2 * h)
            is_vertical = direction in (Direction.NORTH, Direction.SOUTH)

            # Grid slots inside the ROI (supports up to ~28 clearly separated vehicles)
            cols = 3 if is_vertical else 9
            rows = 9 if is_vertical else 3
            slots = []
            margin = 8
            usable_w = max(20, (x2 - x1) - 2 * margin)
            usable_h = max(20, (y2 - y1) - 2 * margin)
            cell_w = usable_w / cols
            cell_h = usable_h / rows

            # Order slots nearest stop-line first
            row_indices = list(range(rows - 1, -1, -1)) if direction == Direction.NORTH else list(range(rows))
            col_indices = list(range(cols - 1, -1, -1)) if direction == Direction.WEST else list(range(cols))

            if is_vertical:
                for r_idx in row_indices:
                    for c_idx in range(cols):
                        slots.append((c_idx, r_idx))
            else:
                for c_idx in col_indices:
                    for r_idx in range(rows):
                        slots.append((c_idx, r_idx))

            capped = min(count, len(slots))
            for idx in range(capped):
                c_idx, r_idx = slots[idx]
                cx = x1 + margin + int((c_idx + 0.5) * cell_w)
                cy = y1 + margin + int((r_idx + 0.5) * cell_h)
                vw = 14 if is_vertical else 18
                vh = 18 if is_vertical else 14
                vx1, vy1 = cx - vw // 2, cy - vh // 2
                vx2, vy2 = cx + vw // 2, cy + vh // 2

                if idx == 0 and direction in emergency_set:
                    # Ambulance white body + red cross + blue siren dot
                    draw.rectangle([vx1, vy1, vx2, vy2], fill=(248, 250, 252))
                    draw.rectangle([vx1 + 2, vy1 + 2, vx2 - 2, vy1 + 6], fill=(235, 35, 45))
                    draw.rectangle([vx1 + 2, vy2 - 5, vx2 - 2, vy2 - 2], fill=(40, 100, 245))
                else:
                    color = rng.choice(car_colors)
                    draw.rectangle([vx1, vy1, vx2, vy2], fill=color)

        for d in Direction:
            place_lane(d, counts.get(d, 0))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
