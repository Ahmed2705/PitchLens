"""Shared detection, tracking, team assignment and video export pipeline."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack
import csv
from dataclasses import asdict, dataclass
import json
import logging
import math
from os import SEEK_END
from pathlib import Path
import struct
from time import perf_counter
from typing import BinaryIO, Literal

import cv2
import numpy as np
import torch

from pitchlens.automatic_team import (
    AutomaticTeamClassifier,
    load_automatic_team_encoder,
    prepare_automatic_teams,
)
from pitchlens.ball_detector import BallDetector, combine_detections
from pitchlens.detector import BALL_CLASS_ID, CLASS_NAMES, Detector
from pitchlens.tracking import FrameTracks, Track, Tracker, TrackingConfig
from pitchlens.video_annotation import VideoInfo, WriterFactory, open_video

CSV_FIELDS = (
    'frame_index', 'timestamp_seconds', 'segment', 'camera_cut', 'class_name', 'confidence',
    'x1', 'y1', 'x2', 'y2', 'track_id', 'team', 'observed', 'tracking_provenance', 'detection_counted',
)
TEAM_COLORS = {1: (255, 120, 0), 2: (220, 0, 220), None: (180, 180, 180)}
CLASS_COLORS = ((164, 230, 86), (128, 200, 255), (102, 199, 245), (250, 135, 175))
BALL_OBSERVED_COLOR = (0, 255, 0)
BALL_PREDICTED_COLOR = (0, 140, 255)

ProgressCallback = Callable[[int, int], None]
TeamProgressCallback = Callable[[str], None]
EncoderLoader = Callable[[Path, str], object]
TeamPreparer = Callable[..., AutomaticTeamClassifier]
CompletionStatus = Literal['complete', 'frame_limited', 'unverified']


@dataclass(frozen=True)
class ProcessingSummary:
    source: VideoInfo
    frames: int
    elapsed_seconds: float
    detections: dict[str, int]
    people_candidates_below_output_confidence: int
    unique_tracks: dict[str, int]
    ball_observed_frames: int
    ball_predicted_frames: int
    ball_tracking_segments: int
    camera_cuts: int
    tracking_config: TrackingConfig
    people_tracker: dict[str, object]
    team_setup_seconds: float
    team_encoder_seconds: float
    team_assignment_seconds: float
    team_sample_count: int
    team_cluster_sizes: tuple[int, ...]
    team_status: str
    team_warning: str | None
    device: str
    cuda_peak_allocated_bytes: int | None
    cuda_peak_reserved_bytes: int | None
    completion_status: CompletionStatus = 'unverified'

    @property
    def processing_fps(self) -> float:
        return self.frames / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0


class IncompleteVideoError(ValueError):
    """The source appears to contain frames beyond the decoded output."""


def _box_headers(
    stream: BinaryIO, start: int, end: int, *, top_level: bool = False,
) -> Iterator[tuple[bytes, int, int]]:
    """Yield box types and payload bounds, skipping payloads by seeking."""
    for _ in range(4096):
        if start == end:
            return
        if end - start < 8:
            raise ValueError('Truncated ISO BMFF box header')
        stream.seek(start)
        size, kind = struct.unpack('>I4s', stream.read(8))
        header_size = 8
        if size == 1:
            if end - start < 16:
                raise ValueError('Truncated extended ISO BMFF box header')
            size, = struct.unpack('>Q', stream.read(8))
            header_size = 16
        elif size == 0 and top_level:
            size = end - start
        if kind == b'uuid':
            header_size += 16
        if not header_size <= size <= end - start:
            raise ValueError('Invalid ISO BMFF box size')
        yield kind, start + header_size, start + size
        start += size
    if start != end:
        raise ValueError('ISO BMFF header inspection limit exceeded')


def _has_nonfragmented_movie_header(source: Path) -> bool:
    """Accept a bounded ISO BMFF layout with one movie header and no fragments."""
    try:
        with source.open('rb') as stream:
            end = stream.seek(0, SEEK_END)
            found_movie = False
            for kind, payload, box_end in _box_headers(stream, 0, end, top_level=True):
                if kind == b'moof':
                    return False
                if kind == b'moov':
                    if found_movie or any(child == b'mvex' for child, _, _ in _box_headers(stream, payload, box_end)):
                        return False
                    found_movie = True
            return found_movie
    except (OSError, ValueError, struct.error):
        return False


def _declared_frame_count(source: Path) -> tuple[int | None, bool]:
    """Read a single stream's frame count and whether it can establish completeness."""
    try:
        import av
    except ImportError:
        return None, False
    try:
        with av.open(str(source)) as container:
            if len(container.streams.video) == 1 and container.streams.video[0].frames > 0:
                count = container.streams.video[0].frames
                # PyAV can expose only the initial sample-table count for a
                # fragmented movie, even if its later fragments are absent.
                is_iso_bmff = {'mov', 'mp4', 'm4a', '3gp', '3g2', 'mj2'}.intersection(container.format.name.split(','))
                return count, not is_iso_bmff or _has_nonfragmented_movie_header(source)
    except (av.FFmpegError, OSError):
        pass
    return None, False


def _source_completion(source: Path, capture, info: VideoInfo, frames: int, max_frames: int | None,
                       first_ms: float, last_ms: float) -> CompletionStatus:
    if max_frames == frames:
        return 'frame_limited'
    declared, usable_for_completion = _declared_frame_count(source)
    if usable_for_completion and declared == frames and info.frame_count in (0, frames):
        return 'complete'
    if max(info.frame_count, declared or 0) <= frames:
        return 'unverified'

    # OpenCV and PyAV can report the same stale header. Use a decoded frame
    # beyond the sequential stop as evidence that the analysis missed content.
    valid_timestamps = (math.isfinite(first_ms) and math.isfinite(last_ms)
                        and 0 <= first_ms <= last_ms and (frames == 1 or first_ms < last_ms))
    try:
        if valid_timestamps and capture.set(cv2.CAP_PROP_POS_FRAMES, frames):
            ok, frame = capture.read()
            if ok and frame is not None:
                later_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if math.isfinite(later_ms) and later_ms > last_ms:
                    raise IncompleteVideoError(f'Incomplete source video: sequential decoding stopped after {frames:,} '
                                               'frames, but a later source frame could still be decoded.')
    except cv2.error:
        pass
    return 'unverified'


def _validate_confidence(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be finite and between 0 and 1')


def _tracking_provenance(track: Track | None, class_id: int) -> str:
    if track is None:
        return 'botsort_unmatched_detection' if class_id != BALL_CLASS_ID else 'custom_ball_unselected_detection'
    if class_id == BALL_CLASS_ID:
        return 'custom_single_ball_tracker_observed' if track.observed else 'custom_single_ball_tracker_predicted'
    return 'botsort_observed'


def _draw_tracks(
    frame: np.ndarray,
    tracked: FrameTracks,
    assignments: list[int | None],
    people_confidence: float,
) -> None:
    for start, end in zip(tracked.ball_trajectory, tracked.ball_trajectory[1:]):
        color = BALL_OBSERVED_COLOR if start[2] and end[2] else BALL_PREDICTED_COLOR
        cv2.line(frame, (round(start[0]), round(start[1])), (round(end[0]), round(end[1])), color, 2, cv2.LINE_AA)

    for track, team in zip(tracked.tracks, assignments, strict=True):
        if (track.class_id < BALL_CLASS_ID and track.confidence is not None
                and track.confidence < people_confidence):
            continue
        x1, y1, x2, y2 = map(round, track.xyxy)
        if track.class_id == BALL_CLASS_ID:
            color = BALL_OBSERVED_COLOR if track.observed else BALL_PREDICTED_COLOR
            state = 'observed' if track.observed else 'predicted'
            label = f'Ball {state}'
        elif track.class_id in (0, 1):
            color = TEAM_COLORS.get(team, TEAM_COLORS[None])
            team_name = {1: 'Team A', 2: 'Team B'}.get(team, 'Unknown')
            label = f'{CLASS_NAMES[track.class_id].title()} #{track.track_id} {team_name}'
            if track.confidence is not None:
                label += f' {track.confidence:.2f}'
        else:
            color = CLASS_COLORS[track.class_id]
            label = f'{CLASS_NAMES[track.class_id].title()} #{track.track_id}'
            if track.confidence is not None:
                label += f' {track.confidence:.2f}'
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)


def _track_rows(
    frame_index: int,
    timestamp: float,
    tracked: FrameTracks,
    detections,
    tracker: Tracker,
    assignments: list[int | None],
    people_confidence: float,
    ball_confidence: float,
) -> list[tuple]:
    by_detection: dict[int, Track] = {}
    team_by_detection: dict[int, int | None] = {}
    for track, team in zip(tracked.tracks, assignments, strict=True):
        if track.track_id is not None:
            detection_index = tracker.detection_indices.get((track.class_id, track.track_id))
            if detection_index is not None:
                by_detection[detection_index] = track
                team_by_detection[detection_index] = team
        elif track.class_id == BALL_CLASS_ID and track.observed and tracker.ball_detection_index is not None:
            by_detection[tracker.ball_detection_index] = track
            team_by_detection[tracker.ball_detection_index] = team

    rows = []
    for index, detection in enumerate(detections):
        track = by_detection.get(index)
        team = team_by_detection.get(index)
        # Observation exports retain detector evidence. Tracker-refined boxes remain
        # available in JSONL and in the rendered overlay.
        box = detection.xyxy
        confidence = detection.confidence
        counted = detection.confidence >= (ball_confidence if detection.class_id == BALL_CLASS_ID else people_confidence)
        provenance = _tracking_provenance(track, detection.class_id)
        track_id = track.track_id if track is not None else None
        rows.append((frame_index, timestamp, tracked.segment, int(tracked.camera_cut),
                     CLASS_NAMES[detection.class_id], confidence, *box, track_id if track_id is not None else '',
                     team if team is not None else '', 1, provenance, int(counted)))

    represented = set(by_detection.values())
    for track, team in zip(tracked.tracks, assignments, strict=True):
        if track in represented:
            continue
        provenance = _tracking_provenance(track, track.class_id)
        confidence = track.confidence if track.confidence is not None else ''
        rows.append((frame_index, timestamp, tracked.segment, int(tracked.camera_cut),
                     CLASS_NAMES[track.class_id], confidence, *track.xyxy,
                     track.track_id if track.track_id is not None else '',
                     team if team is not None else '', int(track.observed), provenance,
                     int(track.observed and (track.confidence or 0) >=
                         (ball_confidence if track.class_id == BALL_CLASS_ID else people_confidence))))

    return rows


def process_video(
    source: Path,
    people_detector: Detector,
    ball_detector: BallDetector,
    output_writer: WriterFactory,
    *,
    original_writer: WriterFactory | None = None,
    csv_path: Path,
    jsonl_path: Path | None = None,
    people_confidence: float,
    ball_confidence: float,
    tracking_config: TrackingConfig | None = None,
    team_snapshot: Path | None = None,
    max_frames: int | None = None,
    progress: ProgressCallback | None = None,
    team_progress: TeamProgressCallback | None = None,
    load_team_encoder: EncoderLoader | None = None,
    team_preparer: TeamPreparer | None = None,
    require_even_dimensions: bool = False,
) -> ProcessingSummary:
    """Process a video with fresh tracking/team state and write shared artifacts."""
    _validate_confidence('people_confidence', people_confidence)
    _validate_confidence('ball_confidence', ball_confidence)
    config = tracking_config or TrackingConfig()
    load_team_encoder = load_team_encoder or load_automatic_team_encoder
    team_preparer = team_preparer or prepare_automatic_teams
    candidate_confidence = min(config.person_low, people_confidence)
    if max_frames is not None and (isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1):
        raise ValueError('max_frames must be a positive integer')

    source = Path(source).expanduser().resolve()
    csv_path = Path(csv_path).expanduser().resolve()
    if source == csv_path or (jsonl_path is not None and source == Path(jsonl_path).expanduser().resolve()):
        raise ValueError('Output sidecars must not overwrite the input video.')
    if jsonl_path is not None:
        jsonl_path = Path(jsonl_path).expanduser().resolve()
        if jsonl_path == csv_path:
            raise ValueError('CSV and JSONL outputs must use different paths.')

    team_warning = None
    team_status = 'not_configured'
    team_setup_seconds = 0.0
    encoder_seconds = 0.0
    team_classifier: AutomaticTeamClassifier | None = None
    team_sample_count = 0
    team_cluster_sizes: tuple[int, ...] = ()
    team_encoder = None
    detection_counts: Counter[str] = Counter(dict.fromkeys(CLASS_NAMES, 0))
    unique_tracks: dict[str, set[tuple[int, int, int]]] = {name: set() for name in CLASS_NAMES[:-1]}
    frames = camera_cuts = ball_observed_frames = ball_predicted_frames = 0
    team_assignment_seconds = 0.0
    recovery_candidates = 0

    with open_video(source) as (capture, info):
        if require_even_dimensions and (info.width % 2 or info.height % 2):
            raise ValueError('Video dimensions must be even for MP4 output.')
        tracker = Tracker(info.fps, config)
        if people_detector.device.startswith('cuda') and torch.cuda.is_available():
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(people_detector.device)

        setup_start = perf_counter()
        if team_snapshot is not None:
            try:
                if team_progress:
                    team_progress('Loading SigLIP encoder…')
                encoder_start = perf_counter()
                team_encoder = load_team_encoder(team_snapshot, people_detector.device)
                encoder_seconds = perf_counter() - encoder_start
                if team_progress:
                    team_progress('Fitting Teams…')
                team_classifier = team_preparer(
                    source, people_detector, team_snapshot, max_frames,
                    encoder=team_encoder, confidence=candidate_confidence,
                )
                team_sample_count = team_classifier.sample_count
                team_cluster_sizes = team_classifier.cluster_sizes
                team_status = 'completed'
            except Exception as exc:
                team_status = 'setup_failed'
                team_warning = f'Team setup failed. Players will be marked Unknown. {exc}'
                logging.warning('PitchLens team setup failed', exc_info=True)
        team_setup_seconds = perf_counter() - setup_start

        with ExitStack() as resources:
            csv_file = resources.enter_context(csv_path.open('x', encoding='utf-8', newline=''))
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(CSV_FIELDS)
            jsonl_file = resources.enter_context(jsonl_path.open('x', encoding='utf-8')) if jsonl_path else None
            video_writer = resources.enter_context(output_writer(info))
            original_video_writer = resources.enter_context(original_writer(info)) if original_writer else None
            processing_start = perf_counter()
            first_ms = last_ms = 0.0
            while max_frames is None or frames < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                last_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if frames == 0:
                    first_ms = last_ms
                if original_video_writer is not None:
                    original_video_writer.write(frame)

                people = people_detector.detect(frame, confidence=candidate_confidence)
                balls = ball_detector.detect(frame, confidence=ball_confidence)
                detections = combine_detections(people, balls)
                for detection in detections:
                    if detection.class_id == BALL_CLASS_ID:
                        if detection.confidence >= ball_confidence:
                            detection_counts[CLASS_NAMES[detection.class_id]] += 1
                    elif detection.confidence >= people_confidence:
                        detection_counts[CLASS_NAMES[detection.class_id]] += 1
                    elif detection.class_id in range(BALL_CLASS_ID):
                        recovery_candidates += 1

                tracked = tracker.update(frame, detections)
                assignments: list[int | None] = [None] * len(tracked.tracks)
                if team_classifier is not None:
                    try:
                        team_start = perf_counter()
                        assignments = team_classifier.update(frame, tracked)
                        team_assignment_seconds += perf_counter() - team_start
                    except Exception as exc:
                        team_warning = f'Team assignment stopped at frame {frames + 1:,}. Remaining players are Unknown. {exc}'
                        logging.warning('PitchLens team assignment failed on frame %s', frames + 1, exc_info=True)
                        team_classifier = None
                        team_status = 'assignment_failed'

                for track in tracked.tracks:
                    if track.class_id in range(BALL_CLASS_ID) and track.track_id is not None:
                        unique_tracks[CLASS_NAMES[track.class_id]].add((tracked.segment, track.class_id, track.track_id))
                ball_tracks = [track for track in tracked.tracks if track.class_id == BALL_CLASS_ID]
                ball_observed_frames += sum(track.observed for track in ball_tracks)
                ball_predicted_frames += sum(not track.observed for track in ball_tracks)
                camera_cuts += int(tracked.camera_cut)

                timestamp = frames / info.fps
                csv_writer.writerows(_track_rows(
                    frames, timestamp, tracked, detections, tracker, assignments,
                    people_confidence, ball_confidence,
                ))
                if jsonl_file is not None:
                    track_rows = []
                    for track, team in zip(tracked.tracks, assignments, strict=True):
                        row = asdict(track)
                        row['team'] = team
                        row['tracking_provenance'] = _tracking_provenance(track, track.class_id)
                        track_rows.append(row)
                    record = {
                        'frame_index': tracked.frame_index,
                        'segment': tracked.segment,
                        'camera_cut': tracked.camera_cut,
                        'tracks': track_rows,
                        'ball_trajectory': tracked.ball_trajectory,
                        'ball_observation_ambiguous': tracked.ball_observation_ambiguous,
                    }
                    jsonl_file.write(json.dumps(record, allow_nan=False) + '\n')

                _draw_tracks(frame, tracked, assignments, people_confidence)
                video_writer.write(frame)
                frames += 1
                if progress is not None:
                    progress(frames, info.frame_count)

            elapsed = perf_counter() - processing_start
            if frames < 1:
                raise ValueError('No frames decoded from this video.')
            completion_status = _source_completion(source, capture, info, frames, max_frames, first_ms, last_ms)

    people_tracker = tracker.people[0]
    tracker_summary = {
        'backend': type(people_tracker).__name__,
        'gmc_method': getattr(people_tracker.args, 'gmc_method', None),
        'with_reid': getattr(people_tracker.args, 'with_reid', False),
    }
    cuda_allocated = cuda_reserved = None
    if people_detector.device.startswith('cuda') and torch.cuda.is_available():
        cuda_allocated = int(torch.cuda.max_memory_allocated(people_detector.device))
        cuda_reserved = int(torch.cuda.max_memory_reserved(people_detector.device))

    return ProcessingSummary(
        source=info,
        frames=frames,
        elapsed_seconds=elapsed,
        detections=dict(detection_counts),
        people_candidates_below_output_confidence=recovery_candidates,
        unique_tracks={name: len(values) for name, values in unique_tracks.items()},
        ball_observed_frames=ball_observed_frames,
        ball_predicted_frames=ball_predicted_frames,
        ball_tracking_segments=tracker.ball_tracking_segments,
        camera_cuts=camera_cuts,
        tracking_config=config,
        people_tracker=tracker_summary,
        team_setup_seconds=team_setup_seconds,
        team_encoder_seconds=encoder_seconds,
        team_assignment_seconds=team_assignment_seconds,
        team_sample_count=team_sample_count,
        team_cluster_sizes=team_cluster_sizes,
        team_status=team_status,
        team_warning=team_warning,
        device=people_detector.device,
        cuda_peak_allocated_bytes=cuda_allocated,
        cuda_peak_reserved_bytes=cuda_reserved,
        completion_status=completion_status,
    )
