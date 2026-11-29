"""Verify and copy a manifest-pinned detection partition."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import numpy as np


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def linked(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def label_for(image: Path) -> Path:
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def labels_match(raw: bytes, loaded: dict) -> bool:
    """Check that the loader preserved every class and box, allowing row reordering."""
    rows = np.array([line.split() for line in raw.decode().splitlines() if line.strip()],
                    dtype=np.float32).reshape(-1, 5)
    accepted = np.column_stack((loaded["cls"], loaded["bboxes"]))
    return Counter(map(tuple, rows)) == Counter(map(tuple, accepted))


@dataclass(frozen=True)
class Frame:
    image: Path
    image_sha256: str
    label_sha256: str
    group: str
    label_path: Path | None = None

    def verified_payload(self) -> tuple[bytes, bytes]:
        label = self.label_path or label_for(self.image)
        return (verified_bytes(self.image, self.image_sha256),
                verified_bytes(label, self.label_sha256))

    def snapshot(self, destination: Path) -> Frame:
        path = destination / "images" / self.image.name
        return self.snapshot_at(path, label_for(path))

    def snapshot_at(self, image_path: Path, label_path: Path) -> Frame:
        image, label = self.verified_payload()
        image_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(image)
        label_path.write_bytes(label)
        explicit_label = None if label_path == label_for(image_path) else label_path
        return Frame(image_path, self.image_sha256, self.label_sha256, self.group, explicit_label)


def verified_bytes(path: Path, expected: str) -> bytes:
    if linked(path) or not path.is_file():
        raise ValueError(f"Missing or linked evaluation file: {path}")
    data = path.read_bytes()
    if sha256(data) != expected:
        raise ValueError(f"Evaluation file SHA-256 mismatch: {path}")
    return data


def tree_files(directory: Path) -> set[Path]:
    """Inventory both trees, including nested and unsupported files."""
    if linked(directory) or not directory.is_dir():
        raise ValueError(f"Missing or linked evaluation directory: {directory}")
    files = set()
    for path in directory.iterdir():
        if linked(path):
            raise ValueError(f"Unexpected linked evaluation path: {path}")
        if path.is_dir():
            files.update(tree_files(path))
        else:
            files.add(path)
    return files


def manifest_frames(root: Path, rows: list[dict], split: str) -> list[Frame]:
    partition = root / split
    if linked(partition):
        raise ValueError(f"Linked evaluation partition: {partition}")
    frames = {}
    for row in rows:
        if row["split"] != split:
            continue
        image_hash, label_hash = row["sha256"], row["label_sha256"]
        if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in (image_hash, label_hash)):
            raise ValueError("Invalid SHA-256 in the evaluation manifest")
        relative = f"{split}/images/{image_hash}.jpg"
        if row["output"] != relative:
            raise ValueError(f"Unexpected manifest image path: {row['output']}")
        path = root / relative
        if path in frames:
            raise ValueError(f"Duplicate evaluation manifest entry: {path}")
        group = row["group"]
        if not isinstance(group, str) or not group:
            raise ValueError(f"Missing source group for {path}")
        frames[path] = Frame(path, image_hash, label_hash, group)
    if not frames:
        raise ValueError(f"Frozen manifest has no {split} frames")
    expected = set(frames) | {label_for(path) for path in frames}
    actual = tree_files(partition / "images") | tree_files(partition / "labels")
    if actual != expected:
        raise ValueError(f"Evaluation files differ from manifest. Missing: {sorted(expected - actual)}. "
                         f"Unexpected: {sorted(actual - expected)}")
    return [frames[path] for path in sorted(frames)]


def gsr_manifest_frames(root: Path, rows: list[dict], split: str) -> list[Frame]:
    """Verify the split inventory of the pinned GSR 2025 YOLO export."""
    partition, matches = {"train": ("train", {"4", "6", "9"}),
                          "val": ("valid", {"2", "3", "5"}),
                          "test": ("test", {"7", "8", "11"})}[split]
    yolo = root / "yolo"
    if any(linked(path) for path in (yolo, yolo / "images", yolo / "labels")):
        raise ValueError("Linked GSR export directory")
    frames = {}
    for row in rows:
        if row.get("split") != split:
            continue
        sequence, frame = row.get("sequence"), row.get("frame")
        if (not isinstance(sequence, str) or not re.fullmatch(r"SNGS-\d{3}", sequence)
                or type(frame) is not int or not 1 <= frame <= 750
                or row.get("partition") != partition or row.get("game_id") not in matches):
            raise ValueError(f"Invalid official GSR source assignment for {split}")
        stem = f"{sequence}_{frame:06d}"
        image = f"yolo/images/{split}/{stem}.jpg"
        label = f"yolo/labels/{split}/{stem}.txt"
        if (row.get("image") != image or row.get("label") != label
                or row.get("image_member") != f"{sequence}/img1/{frame:06d}.jpg"):
            raise ValueError(f"Unexpected GSR manifest paths for {stem}")
        image_hash, label_hash = row.get("image_sha256"), row.get("label_sha256")
        if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in (image_hash, label_hash)):
            raise ValueError(f"Invalid GSR image or label SHA-256 for {stem}")
        path = root / image
        if path in frames:
            raise ValueError(f"Duplicate GSR manifest entry: {image}")
        frames[path] = Frame(path, image_hash, label_hash, row["game_id"], root / label)
    if not frames:
        raise ValueError(f"Frozen manifest has no {split} frames")
    expected = set(frames) | {frame.label_path for frame in frames.values()}
    actual = tree_files(yolo / "images" / split) | tree_files(yolo / "labels" / split)
    if actual != expected:
        raise ValueError(f"GSR {split} files differ from the manifest")
    return [frames[path] for path in sorted(frames)]
