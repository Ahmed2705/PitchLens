"""Dashboard media files, browser encoding and detection exports."""

from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
import logging
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import av
import numpy as np

from pitchlens.assisted_team import SiglipEncoder
from pitchlens.automatic_team import load_automatic_team_encoder, player_crop, prepare_automatic_teams
from pitchlens.detector import CLASS_NAMES, Detection, Detector
from pitchlens.tracking import PlayerAssociator
from pitchlens.video_annotation import AnnotationResult, BoxAnnotation, VideoInfo, annotate_video, probe_video

VIDEO_SUFFIXES = ('.mp4', '.avi', '.mov')
CSV_FIELDS = ('frame_index', 'timestamp_seconds', 'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2', 'team')
CLASS_COLORS = ('#56e6a4', '#71c8ff', '#f5c766', '#fa87af')
BOX_COLORS = tuple(tuple(bytes.fromhex(color[1:])[::-1]) for color in CLASS_COLORS)
CONFIDENCE_BINS = 20
TEAM_NAMES = {1: 'Team A', 2: 'Team B', None: 'Unknown'}
TEAM_COLORS = {1: (255, 120, 0), 2: (220, 0, 220), None: (180, 180, 180)}


@dataclass(frozen=True)
class DetectionCharts:
    classes: list[dict]
    activity: list[dict]
    confidence: list[dict]
    bucket_seconds: int
    teams: dict[int | None, int]


@dataclass(frozen=True)
class TeamAnalysis:
    encoder_seconds: float
    preparation_seconds: float
    camera_cuts: int
    warning: str | None


@dataclass(frozen=True)
class DashboardResult:
    temporary: TemporaryDirectory
    original: Path
    annotated: Path
    detections_csv: Path
    summary: AnnotationResult
    charts: DetectionCharts
    team_analysis: TeamAnalysis


class H264Writer:
    """Encode OpenCV BGR frames as a silent, browser-compatible H.264 MP4."""

    def __init__(self, container, stream):
        self.container = container
        self.stream = stream

    def write(self, frame):
        picture = av.VideoFrame.from_ndarray(frame, format='bgr24')
        # 4:2:0 requires even dimensions. OpenCV can decode odd-sized inputs.
        if (picture.width, picture.height) != (self.stream.width, self.stream.height):
            picture = picture.reformat(width=self.stream.width, height=self.stream.height)
        for packet in self.stream.encode(picture):
            self.container.mux(packet)


@contextmanager
def h264_writer(path: Path, info: VideoInfo):
    try:
        with av.open(str(path), 'w', format='mp4', options={'movflags': '+faststart'}) as container:
            rate = Fraction(info.fps).limit_denominator(1001)
            stream = container.add_stream('libx264', rate=rate, options={'preset': 'veryfast', 'crf': '23'})
            stream.width = info.width + info.width % 2
            stream.height = info.height + info.height % 2
            stream.pix_fmt = 'yuv420p'
            stream.codec_context.open()
            yield H264Writer(container, stream)
            for packet in stream.encode():
                container.mux(packet)
    except av.FFmpegError as exc:
        raise RuntimeError(f'H.264 video encoding failed for {path.name}: {exc}') from exc


def can_preview_original(path: Path) -> bool:
    if path.suffix.lower() != '.mp4':
        return False
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                return False
            codec = container.streams.video[0].codec_context
            return codec.name == 'h264' and codec.pix_fmt == 'yuv420p' and all(
                stream.codec_context.name == 'aac' for stream in container.streams.audio
            )
    except av.FFmpegError:
        return False


def summarize_detections(path: Path, summary: AnnotationResult) -> DetectionCharts:
    """Build bounded class, time and confidence buckets from the exported records."""
    bucket_seconds = max(1, math.ceil(summary.frames / summary.source.fps / 120))
    final_bucket = int((summary.frames - 1) / summary.source.fps / bucket_seconds)
    totals: Counter[str] = Counter()
    activity: Counter[tuple[int, str]] = Counter()
    confidence: Counter[tuple[int, str]] = Counter()
    teams: Counter[int | None] = Counter()
    with path.open(encoding='utf-8', newline='') as records:
        for record in csv.DictReader(records):
            name = record['class_name']
            bucket = int(float(record['timestamp_seconds']) / bucket_seconds)
            score = min(CONFIDENCE_BINS - 1, int(float(record['confidence']) * CONFIDENCE_BINS))
            totals[name] += 1
            activity[bucket, name] += 1
            confidence[score, name] += 1
            if name == 'player':
                teams[int(record['team']) if record['team'] else None] += 1
    classes = [{'Class': name.title(), 'Detections': totals[name]} for name in CLASS_NAMES]
    timeline = [
        {'Class': name.title(), 'Time': bucket * bucket_seconds, 'Detections': activity[bucket, name]}
        for bucket in range(final_bucket + 1) for name in CLASS_NAMES
    ]
    histogram = [
        {'Class': name.title(), 'Start': bucket / CONFIDENCE_BINS,
         'End': (bucket + 1) / CONFIDENCE_BINS, 'Detections': confidence[bucket, name]}
        for bucket in range(CONFIDENCE_BINS) for name in CLASS_NAMES
    ]
    return DetectionCharts(classes, timeline, histogram, bucket_seconds, {team: teams[team] for team in TEAM_NAMES})


def analyze_video(
    source: Path,
    people: Detector,
    ball: Detector,
    people_confidence: float,
    ball_confidence: float,
    progress: Callable[[int, int], None],
    *,
    team_snapshot: Path | None = None,
    load_team_encoder: Callable[[Path, str], SiglipEncoder] = load_automatic_team_encoder,
    team_progress: Callable[[str], None] | None = None,
) -> DashboardResult:
    """Run both cached models and keep only complete dashboard artifacts."""
    temporary = TemporaryDirectory(prefix='pitchlens-result-', ignore_cleanup_errors=True)
    root = Path(temporary.name)
    annotated = root / 'annotated.mp4'
    export = root / 'detections.csv'
    keep = False
    try:
        classifier = associator = None
        warning = None
        encoder_seconds = preparation_seconds = 0.
        camera_cuts = 0
        if team_snapshot is not None:
            if team_progress:
                team_progress('Loading SigLIP encoder…')
            start = perf_counter()
            try:
                encoder = load_team_encoder(team_snapshot, people.device)
                encoder_seconds = perf_counter() - start
                if team_progress:
                    team_progress('Fitting Teams…')
                fit_start = perf_counter()
                classifier = prepare_automatic_teams(source, people, team_snapshot, encoder=encoder)
                associator = PlayerAssociator(probe_video(source).fps)
                preparation_seconds = perf_counter() - fit_start
            except Exception as exc:
                warning = f'Team setup failed. Players will be marked Unknown. {exc}'
                logging.warning('PitchLens team setup failed', exc_info=True)

        original = source if can_preview_original(source) else root / 'original.mp4'
        preview = partial(h264_writer, original) if original != source else None
        frame_teams: list[int | None] = []
        with export.open('x', encoding='utf-8', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(CSV_FIELDS)

            def annotate_teams(frame: np.ndarray, index: int, detections: list[Detection]) -> list[BoxAnnotation]:
                nonlocal warning, frame_teams, camera_cuts
                frame_teams = [None] * len(detections)
                if warning is None and classifier is not None and associator is not None:
                    try:
                        tracked, positions = associator.update(frame, index, detections)
                        camera_cuts += tracked.camera_cut
                        labels = classifier.update(frame, tracked)
                        for position, label in zip(positions, labels, strict=True):
                            player = detections[position]
                            # A cached team also needs a usable current detection for this overlay.
                            if (label is not None and player.confidence >= classifier.config.min_detection_confidence
                                    and player_crop(frame, player.xyxy) is not None):
                                frame_teams[position] = label
                    except Exception as exc:
                        frame_teams = [None] * len(detections)
                        warning = f'Team assignment stopped at frame {index + 1:,}. Remaining players are Unknown. {exc}'
                        logging.warning('PitchLens team assignment failed on frame %s', index + 1, exc_info=True)
                return [
                    BoxAnnotation(f'Player · {TEAM_NAMES[team]}', TEAM_COLORS[team]) if box.class_id == 0
                    else BoxAnnotation(CLASS_NAMES[box.class_id].title(), BOX_COLORS[box.class_id])
                    for box, team in zip(detections, frame_teams, strict=True)
                ]

            def record_frame(index, timestamp, detections, _frame, info):
                writer.writerows(
                    (index, timestamp, CLASS_NAMES[box.class_id], box.confidence, *box.xyxy, team)
                    for box, team in zip(detections, frame_teams, strict=True)
                )
                progress(index + 1, info.frame_count)

            summary = annotate_video(
                source, partial(people.detect, confidence=people_confidence),
                partial(ball.detect, confidence=ball_confidence), partial(h264_writer, annotated),
                before_draw=annotate_teams, on_frame=record_frame, original_writer=preview,
            )
        for path in (annotated,) if preview is None else (annotated, original):
            try:
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    if stream.codec_context.name != 'h264' or stream.frames != summary.frames:
                        raise RuntimeError(f'Video encoding produced an incomplete file: {path.name}')
            except (av.FFmpegError, IndexError) as exc:
                raise RuntimeError(f'Cannot verify the encoded video: {path.name}') from exc
        team_analysis = TeamAnalysis(encoder_seconds, preparation_seconds, camera_cuts, warning)
        result = DashboardResult(temporary, original, annotated, export, summary,
                                 summarize_detections(export, summary), team_analysis)
        keep = True
        return result
    finally:
        if not keep:
            temporary.cleanup()
