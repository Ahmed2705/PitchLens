"""Convert labeled SoccerNet GSR frames to three-class detection labels."""

import math
from collections import Counter

CLASSES = ("player", "goalkeeper", "referee")
SOURCE_ROLES = {1: "player", 2: "goalkeeper", 3: "referee", 4: "ball", 7: "other"}


def convert_frame(image: dict, annotations: list[dict]) -> tuple[list[tuple], Counter]:
    """Use visible image rectangles and exclude frames with ambiguous supervision."""
    issues = Counter()
    if image.get("is_labeled") is not True or image.get("has_labeled_person") is not True:
        return [], Counter(unlabeled_frame=1)
    if image.get("ignore_regions_x") or image.get("ignore_regions_y"):
        return [], Counter(ignore_region_frame=1)
    width, height = image["width"], image["height"]
    if not isinstance(width, int) or not isinstance(height, int) or min(width, height) <= 0:
        raise ValueError("Invalid annotated image dimensions")
    labels = []
    tracks = {}
    for annotation in annotations:
        if annotation["supercategory"] != "object":
            continue
        role = SOURCE_ROLES.get(annotation["category_id"])
        if role is None or (annotation.get("attributes") or {}).get("role") != role:
            issues["unknown_or_inconsistent_role"] += 1
            continue
        if role not in CLASSES:
            issues[f"excluded_{role}"] += 1
            continue
        box = annotation.get("bbox_image") or {}
        try:
            x, y, w, h = (float(box[key]) for key in ("x", "y", "w", "h"))
            if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
                raise ValueError
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
            if x1 <= x0 or y1 <= y0:
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            issues["invalid_box"] += 1
            continue
        if (x, y, x + w, y + h) != (x0, y0, x1, y1):
            issues["clipped_box"] += 1
        if x0 == 0 or y0 == 0 or x1 == width or y1 == height:
            issues["boundary_box"] += 1
        if h < 12 or w < 4 or not 0.15 <= w / h <= 1.8:
            issues["suspicious_geometry"] += 1
        label = (CLASSES.index(role), (x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
                 (x1 - x0) / width, (y1 - y0) / height)
        track = annotation.get("track_id")
        if label in labels:
            issues["duplicate_box"] += 1
            continue
        if track is not None and track in tracks:
            issues["conflicting_track"] += 1
        if track is not None:
            tracks[track] = label
        labels.append(label)
    if not labels:
        issues["missing_target_boxes"] += 1
    if issues["invalid_box"] or issues["unknown_or_inconsistent_role"] or issues["conflicting_track"]:
        return [], issues
    return labels, issues
