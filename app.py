"""Local PitchLens Streamlit dashboard. Launch from the repository root."""

import argparse
import json
import logging
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Lock
import time

import streamlit as st

os.environ.setdefault('ULTRALYTICS_SAFE_LOAD', '1')

from pitchlens.automatic_team import load_automatic_team_encoder
from pitchlens.ball_detector import DETECTION_CONFIG, VideoDetectionSettings, add_detection_arguments, video_detection_settings
from pitchlens.dashboard_analysis import CLASS_COLORS, TEAM_NAMES, VIDEO_SUFFIXES, DashboardResult, analyze_video
from pitchlens.detector import CLASS_NAMES
from pitchlens.tracking import TrackingConfig
from pitchlens.video_annotation import load_video_detectors, probe_video


@st.cache_resource(show_spinner=False)
def cached_detectors(settings: VideoDetectionSettings, tracking_config: TrackingConfig):
    people, ball = load_video_detectors(
        settings, 'auto',
        candidate_confidence=min(tracking_config.person_low, settings.people_confidence),
    )
    if ball is None:
        raise ValueError('The final dashboard profile requires dedicated ball weights.')
    # Ultralytics predictors contain mutable state shared across sessions.
    return people, ball, Lock()


@st.cache_resource(show_spinner=False)
def cached_team_encoder(snapshot: Path, device: str):
    return load_automatic_team_encoder(snapshot, device)


def load_settings() -> tuple[VideoDetectionSettings, Path]:
    parser = argparse.ArgumentParser()
    add_detection_arguments(parser)
    args = parser.parse_args(['--detector-profile', 'final'])
    if storage := os.getenv('PITCHLENS_STORAGE_ROOT'):
        args.storage_root = Path(storage)
    settings = video_detection_settings(args)
    storage_root = args.storage_root or Path(json.loads(DETECTION_CONFIG.read_text(encoding='utf-8-sig'))['storage_root'])
    snapshot = storage_root.expanduser() / 'models' / 'pretrained' / 'siglip-base-patch16-224'
    return settings, snapshot.resolve()


def load_tracking_config() -> TrackingConfig:
    path = Path(__file__).resolve().parent / 'configs' / 'tracking.json'
    try:
        values = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(values, dict):
            raise ValueError('expected a JSON object')
        config = TrackingConfig(**values)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f'Invalid tracking configuration ({path}): {exc}') from exc
    if config.people_tracker != 'botsort':
        raise ValueError('The shared dashboard engine requires BoT-SORT in configs/tracking.json.')
    return config


def sample_videos() -> dict[str, Path]:
    default = Path(os.getenv('PITCHLENS_STORAGE_ROOT') or 'E:/PitchLensStorage') / 'footage'
    directory = Path(os.getenv('PITCHLENS_SAMPLE_DIR') or default).expanduser()
    try:
        return {path.name: path for path in sorted(directory.iterdir()) if path.is_file()
                and path.suffix.lower() in VIDEO_SUFFIXES}
    except OSError:
        return {}


def clear_result() -> None:
    if result := st.session_state.pop('analysis_result', None):
        result.temporary.cleanup()


def select_source(upload, sample: Path | None):
    key = ('upload', upload.file_id) if upload is not None else ('sample', sample)
    if st.session_state.get('source_key') != key:
        clear_result()
        if old := st.session_state.pop('source_temp', None):
            old.cleanup()
        st.session_state.pop('source', None)
        st.session_state.pop('source_error', None)
        st.session_state.source_key = key
        temporary = None
        keep = False
        try:
            if upload is not None:
                suffix = Path(upload.name).suffix.lower()
                if suffix not in VIDEO_SUFFIXES:
                    raise ValueError('Choose a video in MP4, AVI or MOV format.')
                temporary = TemporaryDirectory(prefix='pitchlens-upload-', ignore_cleanup_errors=True)
                path = Path(temporary.name) / f'upload{suffix}'
                with path.open('xb') as file:
                    upload.seek(0)
                    shutil.copyfileobj(upload, file)
                name = Path(upload.name).name
            elif sample is not None:
                path, name = sample, sample.name
            else:
                return None
            st.session_state.source = (path, name, probe_video(path))
            st.session_state.source_temp = temporary
            keep = True
        except (OSError, ValueError) as exc:
            st.session_state.source_error = f'Cannot use this video. {exc}'
        finally:
            if temporary is not None and not keep:
                temporary.cleanup()
    if error := st.session_state.get('source_error'):
        st.error(error)
    return st.session_state.get('source')


def run_dashboard_analysis(source: Path, settings: VideoDetectionSettings, team_snapshot: Path,
                           thresholds: tuple[float, float],
                           tracking_config: TrackingConfig | None = None) -> None:
    bar = st.progress(0, text='Loading the people and ball detectors…')
    last_update = 0.0

    def update_progress(done: int, expected: int) -> None:
        nonlocal last_update
        now = time.monotonic()
        if done == 1 or done == expected or now - last_update >= .25:
            last_update = now
            if expected > 0:
                bar.progress(min(.99, done / expected), text=f'Processing frame {done:,} of {expected:,}…')
            else:
                bar.progress(0, text=f'Processed {done:,} frames…')

    try:
        tracking_config = tracking_config or load_tracking_config()
        people, ball, lock = cached_detectors(settings, tracking_config)
        bar.progress(0, text=f'Preparing video analysis on {people.device}…')
        # The local dashboard shares this detector bundle across sessions. The
        # lock covers both cached detector and SigLIP calls, including team fit.
        with lock:
            result = analyze_video(source, people, ball, *thresholds, update_progress,
                                   tracking_config=tracking_config,
                                   team_snapshot=team_snapshot, load_team_encoder=cached_team_encoder,
                                   team_progress=lambda message: bar.progress(0, text=message))
        clear_result()
        st.session_state.analysis_result = result
        st.session_state.analysis_thresholds = thresholds
        bar.progress(1.0, text=f'Analysis complete · {result.summary.frames:,} frames')
    except KeyboardInterrupt:
        bar.empty()
        st.warning('Analysis was interrupted. Run Analysis to try again.')
    except Exception as exc:
        bar.empty()
        logging.exception('PitchLens analysis failed')
        st.error(f'Analysis failed. {exc}')


def render_charts(result: DashboardResult) -> None:
    charts = result.charts
    names = [name.title() for name in CLASS_NAMES]
    palette = {'domain': names, 'range': list(CLASS_COLORS)}
    color = {'field': 'Class', 'type': 'nominal', 'scale': palette}
    detections = {'field': 'Detections', 'type': 'quantitative', 'axis': {'tickMinStep': 1}}
    base = {'height': 230, 'config': {'view': {'stroke': 'transparent'}}}
    left, right = st.columns((1, 1.6), gap='medium')
    with left.container(border=True):
        st.markdown('**Detection distribution**')
        st.vega_lite_chart(spec={**base, 'data': {'values': charts.classes},
                                'mark': {'type': 'bar', 'cornerRadiusEnd': 4},
                                'encoding': {'x': detections,
                                             'y': {'field': 'Class', 'type': 'nominal', 'sort': names, 'title': None},
                                             'color': {**color, 'legend': None},
                                             'tooltip': ['Class', 'Detections']}}, width='stretch')
    with right.container(border=True):
        st.markdown('**Detection activity over time**')
        st.vega_lite_chart(spec={**base, 'data': {'values': charts.activity},
                                'mark': {'type': 'line', 'strokeWidth': 2, 'point': True},
                                'encoding': {'x': {'field': 'Time', 'type': 'quantitative', 'title': 'Video time (s)'},
                                             'y': detections, 'color': color,
                                             'tooltip': ['Time', 'Class', 'Detections']}}, width='stretch')
        st.caption(f'Counts per {charts.bucket_seconds}-second interval.')
    with st.container(border=True):
        st.markdown('**Detection confidence distribution**')
        st.vega_lite_chart(spec={**base, 'data': {'values': charts.confidence},
                                'mark': {'type': 'bar', 'opacity': .76},
                                'encoding': {
                                    'x': {'field': 'Start', 'bin': 'binned', 'type': 'quantitative',
                                          'title': 'Confidence', 'scale': {'domain': [0, 1]}},
                                    'x2': {'field': 'End'}, 'y': detections, 'color': color,
                                    'tooltip': ['Start', 'End', 'Class', 'Detections']}}, width='stretch')


def render_result(result: DashboardResult, thresholds: tuple[float, float]) -> None:
    summary = result.summary
    st.subheader('Analysis results')
    st.caption(f'{summary.frames:,} frames processed  ·  {summary.elapsed_seconds:.2f} s  ·  '
               f'{summary.processing_fps:.2f} processing FPS  ·  '
               f'People threshold {thresholds[0]:.2f}  ·  Ball threshold {thresholds[1]:.2f}')
    if summary.source.frame_count and summary.frames != summary.source.frame_count:
        st.warning(f'The decoder read {summary.frames:,} frames. The source metadata lists '
                   f'{summary.source.frame_count:,} frames.')
    for column, row in zip(st.columns(4), result.charts.classes, strict=True):
        column.metric(f'{row["Class"]} detection instances', f'{row["Detections"]:,}', border=True)
    track_labels = ('Unique player tracks', 'Unique goalkeeper tracks', 'Unique referee tracks',
                    'Ball tracking segments')
    track_values = (
        summary.unique_tracks['player'], summary.unique_tracks['goalkeeper'],
        summary.unique_tracks['referee'], summary.ball_tracking_segments,
    )
    for column, (label, value) in zip(st.columns(4), zip(track_labels, track_values, strict=True), strict=True):
        column.metric(label, f'{value:,}', border=True)
    for column, (team, name) in zip(st.columns(3), TEAM_NAMES.items(), strict=True):
        column.metric(f'{name} player detection instances', f'{result.charts.teams[team]:,}', border=True)
    for column, (team, name) in zip(st.columns(3), TEAM_NAMES.items(), strict=True):
        column.metric(f'{name} unique player tracks', f'{result.charts.unique_teams[team]:,}', border=True)
    team_run = result.team_analysis
    if team_run.warning:
        st.warning(team_run.warning)
    if team_run.preparation_seconds:
        st.caption(f'SigLIP encoder access {team_run.encoder_seconds:.3f} s  ·  '
                   f'Team preparation {team_run.preparation_seconds:.2f} s  ·  '
                   f'Camera cuts {team_run.camera_cuts}')
    tracker = summary.people_tracker
    st.caption(f"{tracker['backend']}  ·  GMC {tracker['gmc_method']}  ·  "
               f"ReID {'enabled' if tracker['with_reid'] else 'disabled'}  ·  "
               f"Device {summary.device}")
    if summary.cuda_peak_allocated_bytes is not None:
        allocated = summary.cuda_peak_allocated_bytes / (1024 * 1024)
        reserved = summary.cuda_peak_reserved_bytes / (1024 * 1024)
        st.caption(f'Peak GPU memory {allocated:.0f} MiB allocated / {reserved:.0f} MiB reserved')
    left, right = st.columns(2, gap='medium')
    with left:
        st.markdown('**Original video**')
        st.video(str(result.original))
    with right:
        st.markdown('**Annotated video**')
        st.video(str(result.annotated))
    downloads = st.columns(2)
    downloads[0].download_button('Download detections CSV', result.detections_csv.read_bytes(),
                                 'pitchlens-detections.csv', 'text/csv', on_click='ignore', width='stretch')
    downloads[1].download_button('Download annotated MP4', result.annotated.read_bytes(),
                                 'pitchlens-annotated.mp4', 'video/mp4', on_click='ignore', width='stretch')
    if not any(summary.detections.values()):
        st.info('No detections met the selected thresholds. The annotated video and detection export are available.')
    render_charts(result)


def main() -> None:
    st.set_page_config(page_title='PitchLens', page_icon='⚽', layout='wide')
    st.html("""
    <style>
      [data-testid="stMainBlockContainer"] { max-width: 1360px; padding-top: 2.4rem; }
      .pitchlens-header {
        padding: 1.7rem 2rem 1.5rem; margin-bottom: .6rem; border: 1px solid #293f3d; border-radius: 16px;
        background: radial-gradient(ellipse at 90% 20%, #1c4337 0%, transparent 55%), #111e22;
      }
      .pitchlens-header h1 { color: #eaf5f0; font-size: clamp(2rem, 4vw, 3rem); padding: 0; }
      .pitchlens-header p { color: #a6bbb5; margin: .25rem 0 0; }
      [data-testid="stMetric"] { background: #142126; border-top: 2px solid #56e6a4; }
      [data-testid="stVideo"] { border-radius: 10px; }
    </style>
    <header class="pitchlens-header"><h1>PitchLens</h1><p>Football video detection</p></header>
    """)
    try:
        settings, team_snapshot = load_settings()
        tracking_config = load_tracking_config()
    except (OSError, ValueError) as exc:
        st.error(f'Cannot read the final detection profile. {exc}')
        return
    source_column, controls = st.columns((1.6, 1), gap='medium')
    with source_column.container(border=True):
        st.subheader('Video input')
        upload = st.file_uploader('Upload football footage', type=[suffix[1:] for suffix in VIDEO_SUFFIXES])
        samples = sample_videos()
        sample = st.selectbox('Or choose a sample', samples, index=None, placeholder='Select a sample video',
                              disabled=not samples or upload is not None)
        source = select_source(upload, samples.get(sample))
        if source is not None:
            _, name, info = source
            duration = f'{info.frame_count / info.fps:.2f} s' if info.frame_count else 'Duration unavailable'
            st.text(name)
            st.caption(f'{duration}  ·  {info.width:,} × {info.height:,}  ·  {info.fps:.2f} FPS')
    with controls.container(border=True):
        st.subheader('Detection settings')
        people = st.slider('Player, goalkeeper and referee confidence', .01, 1.0,
                           settings.people_confidence, .01, format='%.2f')
        ball = st.slider('Ball confidence', .01, 1.0, settings.ball_config.confidence, .01, format='%.2f')
        run = st.button('Run Analysis', type='primary', disabled=source is None, width='stretch')
    if run and source is not None:
        run_dashboard_analysis(source[0], settings, team_snapshot, (people, ball), tracking_config)
    if result := st.session_state.get('analysis_result'):
        thresholds = st.session_state.analysis_thresholds
        if thresholds != (people, ball):
            st.info('Run Analysis to apply the updated confidence thresholds.')
        render_result(result, thresholds)


if __name__ == '__main__':
    main()
