"""Dashboard media files, browser encoding and detection exports."""

from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import csv

import av
import numpy as np

from pitchlens.automatic_team import load_automatic_team_encoder
from pitchlens.detector import CLASS_NAMES, Detector
from pitchlens.tracking import TrackingConfig
from pitchlens.video_annotation import VideoInfo
from pitchlens.video_processing import CSV_FIELDS, ProcessingSummary, process_video

VIDEO_SUFFIXES = ('.mp4', '.avi', '.mov')
CLASS_COLORS = ('#56e6a4', '#71c8ff', '#f5c766', '#fa87af')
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
    unique_teams: dict[int | None, int]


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
    summary: ProcessingSummary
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


def summarize_detections(path: Path, summary: ProcessingSummary) -> DetectionCharts:
    """Build bounded class, time and confidence buckets from the exported records."""
    bucket_seconds = max(1, math.ceil(summary.frames / summary.source.fps / 120))
    final_bucket = int((summary.frames - 1) / summary.source.fps / bucket_seconds)
    totals: Counter[str] = Counter()
    activity: Counter[tuple[int, str]] = Counter()
    confidence: Counter[tuple[int, str]] = Counter()
    teams: Counter[int | None] = Counter()
    team_votes: dict[tuple[int, str], Counter[int]] = {}
    with path.open(encoding='utf-8', newline='') as records:
        for record in csv.DictReader(records):
            name = record['class_name']
            if name == 'player' and record.get('track_id'):
                track_key = (int(record['segment']), record['track_id'])
                votes = team_votes.setdefault(track_key, Counter())
                if record['team']:
                    votes[int(record['team'])] += 1
            if record.get('detection_counted', '1') not in ('1', 'true', 'True'):
                continue
            bucket = int(float(record['timestamp_seconds']) / bucket_seconds)
            score = min(CONFIDENCE_BINS - 1, int(float(record['confidence']) * CONFIDENCE_BINS))
            totals[name] += 1
            activity[bucket, name] += 1
            confidence[score, name] += 1
            if name == 'player':
                team = int(record['team']) if record['team'] else None
                teams[team] += 1
    unique_teams: Counter[int | None] = Counter(
        max(votes, key=votes.get) if votes else None
        for votes in team_votes.values()
    )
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
    return DetectionCharts(
        classes, timeline, histogram, bucket_seconds,
        {team: teams[team] for team in TEAM_NAMES},
        {team: unique_teams[team] for team in TEAM_NAMES},
    )


def analyze_video(
    source: Path,
    people: Detector,
    ball: Detector,
    people_confidence: float,
    ball_confidence: float,
    progress: Callable[[int, int], None],
    *,
    tracking_config: TrackingConfig | None = None,
    team_snapshot: Path | None = None,
    load_team_encoder=load_automatic_team_encoder,
    team_progress: Callable[[str], None] | None = None,
) -> DashboardResult:
    """Run both cached models and keep only complete dashboard artifacts."""
    temporary = TemporaryDirectory(prefix='pitchlens-result-', ignore_cleanup_errors=True)
    root = Path(temporary.name)
    annotated = root / 'annotated.mp4'
    export = root / 'detections.csv'
    keep = False
    try:
        original = source if can_preview_original(source) else root / 'original.mp4'
        preview = partial(h264_writer, original) if original != source else None
        summary = process_video(
            source, people, ball, partial(h264_writer, annotated), original_writer=preview,
            csv_path=export, people_confidence=people_confidence, ball_confidence=ball_confidence,
            tracking_config=tracking_config, team_snapshot=team_snapshot, progress=progress,
            team_progress=team_progress, load_team_encoder=load_team_encoder,
        )
        for path in (annotated,) if preview is None else (annotated, original):
            try:
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    if stream.codec_context.name != 'h264' or stream.frames != summary.frames:
                        raise RuntimeError(f'Video encoding produced an incomplete file: {path.name}')
            except (av.FFmpegError, IndexError) as exc:
                raise RuntimeError(f'Cannot verify the encoded video: {path.name}') from exc
        team_analysis = TeamAnalysis(
            summary.team_encoder_seconds,
            max(0., summary.team_setup_seconds - summary.team_encoder_seconds),
            summary.camera_cuts,
            summary.team_warning,
        )
        result = DashboardResult(temporary, original, annotated, export, summary,
                                 summarize_detections(export, summary), team_analysis)
        keep = True
        return result
    finally:
        if not keep:
            temporary.cleanup()
