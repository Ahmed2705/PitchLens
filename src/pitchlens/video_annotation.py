"""Shared decode, dual detection, annotation and frame export loop."""

from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Protocol

import cv2
import numpy as np

from pitchlens.ball_detector import BallDetector, VideoDetectionSettings, combine_detections
from pitchlens.detector import BALL_CLASS_ID, CLASS_NAMES, Detection, Detector


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int


@dataclass(frozen=True)
class AnnotationResult:
    source: VideoInfo
    frames: int
    elapsed_seconds: float
    detections: dict[str, int]
    ball_frames: int

    @property
    def processing_fps(self) -> float:
        return self.frames / self.elapsed_seconds


class FrameWriter(Protocol):
    def write(self, frame: np.ndarray) -> None: ...


WriterFactory = Callable[[VideoInfo], AbstractContextManager[FrameWriter]]
DetectFrame = Callable[[np.ndarray], list[Detection]]
FrameCallback = Callable[[int, float, list[Detection], np.ndarray, VideoInfo], None]
CLI_COLOR = (0, 220, 255)


@dataclass(frozen=True)
class BoxAnnotation:
    label: str
    color: tuple[int, int, int]


PreDrawCallback = Callable[[np.ndarray, int, list[Detection]], list[BoxAnnotation]]


def _draw_label(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, .45
    first, separator, rest = text.partition(' · ')
    cv2.putText(frame, first, origin, font, scale, color, 1)
    if separator:
        # Hershey fonts are ASCII-only. Draw a centered separator explicitly.
        width = cv2.getTextSize(first, font, scale, 1)[0][0]
        x, y = origin
        cv2.circle(frame, (x + width + 5, y - 4), 1, color, -1)
        cv2.putText(frame, rest, (x + width + 10, y), font, scale, color, 1)


def load_video_detectors(
    settings: VideoDetectionSettings,
    device: str,
    *,
    candidate_confidence: float | None = None,
) -> tuple[Detector, BallDetector | None]:
    dedicated = settings.ball_weights is not None
    people = Detector(settings.people_weights, image_size=settings.people_image_size,
                      confidence=settings.people_confidence, candidate_confidence=candidate_confidence,
                      device=device, people_only=dedicated)
    ball = BallDetector(settings.ball_weights, settings.ball_config, device=device) if dedicated else None
    return people, ball


@contextmanager
def open_video(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Video file not found: {path.name}')
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video. The video may be corrupt or use an unsupported codec.')
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError('Invalid video properties. A video with a valid resolution and frame rate is required.')
        yield cap, VideoInfo(fps, width, height, int(count) if math.isfinite(count) and count > 0 else 0)
    finally:
        cap.release()


def probe_video(path: Path) -> VideoInfo:
    """Validate the input and confirm that the first frame can be decoded."""
    with open_video(path) as (cap, info):
        ok, _ = cap.read()
        if not ok:
            raise ValueError('No frames decoded from this video.')
        return info


@contextmanager
def opencv_mp4_writer(path: Path, info: VideoInfo):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), info.fps, (info.width, info.height))
    try:
        if not writer.isOpened():
            raise ValueError('Cannot open MP4 writer')
        yield writer
    finally:
        writer.release()


def annotate_video(
    path: Path,
    detect_people: DetectFrame,
    detect_ball: DetectFrame | None,
    output_writer: WriterFactory,
    *,
    before_draw: PreDrawCallback | None = None,
    on_frame: FrameCallback | None = None,
    original_writer: WriterFactory | None = None,
    colors: tuple[tuple[int, int, int], ...] = (CLI_COLOR,) * len(CLASS_NAMES),
) -> AnnotationResult:
    """Write one annotated frame per decoded frame and optionally report each frame."""
    counts: Counter[str] = Counter()
    frames = ball_frames = 0
    with ExitStack() as resources:
        cap, info = resources.enter_context(open_video(path))
        writer = resources.enter_context(output_writer(info))
        original = resources.enter_context(original_writer(info)) if original_writer else None
        start = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            people = detect_people(frame)
            ball = detect_ball(frame) if detect_ball is not None else None
            detections = combine_detections(people, ball)
            ball_frames += any(d.class_id == BALL_CLASS_ID for d in detections)
            if original is not None:
                original.write(frame)
            annotations = before_draw(frame, frames, detections) if before_draw else None
            if annotations is not None and len(annotations) != len(detections):
                raise ValueError('Box annotations must align with the detections')
            for index, detection in enumerate(detections):
                name = CLASS_NAMES[detection.class_id]
                counts[name] += 1
                x1, y1, x2, y2 = map(round, detection.xyxy)
                annotation = annotations[index] if annotations is not None else BoxAnnotation(
                    name, colors[detection.class_id])
                color = annotation.color
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                _draw_label(frame, f'{annotation.label} {detection.confidence:.2f}', (x1, max(15, y1 - 4)), color)
            writer.write(frame)
            if on_frame is not None:
                on_frame(frames, frames / info.fps, detections, frame, info)
            frames += 1
    if not frames:
        raise ValueError('No frames decoded from this video.')
    return AnnotationResult(info, frames, time.perf_counter() - start, dict(counts), ball_frames)
