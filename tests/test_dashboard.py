"""Exercise the dashboard against short generated media and deterministic detectors."""

from contextlib import nullcontext
import csv
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pitchlens.ball_detector import BallDetectorConfig, VideoDetectionSettings
from pitchlens.detector import Detection
from pitchlens.automatic_team import AutomaticTeamConfig, AutomaticTeamClassifier
from pitchlens import video_annotation, video_processing
from pitchlens.tracking import Tracker, TrackingConfig
from pitchlens.video_annotation import VideoInfo, opencv_mp4_writer, probe_video
from pitchlens.video_processing import CSV_FIELDS, TEAM_COLORS

HAS_DASHBOARD = all(importlib.util.find_spec(name) is not None for name in ('av', 'streamlit'))
if HAS_DASHBOARD:
    import av
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from pitchlens.dashboard_analysis import analyze_video


class StubDetector:
    device = 'cpu'

    def __init__(self, ids):
        self.ids = ids
        self.frames = []
        self.thresholds = []

    def detect(self, frame, *, confidence):
        self.frames.append(frame.copy())
        self.thresholds.append(confidence)
        return [Detection((3., 7., 21., 25.), class_id, .75) for class_id in self.ids]


@unittest.skipUnless(HAS_DASHBOARD, 'Install the dashboard extra to run media and UI tests')
class DashboardTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'fixture.mp4'
        with opencv_mp4_writer(self.source, VideoInfo(10., 96, 64, 3)) as writer:
            for intensity in (30, 60, 90):
                writer.write(np.full((64, 96, 3), intensity, dtype=np.uint8))

    def verify_h264(self, path, frames=3):
        with av.open(str(path)) as video:
            self.assertEqual(video.streams.video[0].codec_context.name, 'h264')
            self.assertEqual(video.streams.video[0].codec_context.pix_fmt, 'yuv420p')
            self.assertFalse(video.streams.audio)
            self.assertEqual(len(list(video.decode(video=0))), frames)

    def test_dual_pipeline_outputs_and_actual_charts(self):
        people, ball = StubDetector([0, 1, 2]), StubDetector([3])
        updates = []
        before = self.source.read_bytes()
        result = analyze_video(self.source, people, ball, .3, .2,
                               lambda done, total: updates.append((done, total)))
        self.addCleanup(result.temporary.cleanup)
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(updates, [(1, 3), (2, 3), (3, 3)])
        self.assertEqual(people.thresholds, [.1] * 3)
        self.assertEqual(ball.thresholds, [.2] * 3)
        for people_frame, ball_frame in zip(people.frames, ball.frames, strict=True):
            np.testing.assert_array_equal(people_frame, ball_frame)
        self.verify_h264(result.annotated)
        self.verify_h264(result.original)
        self.assertNotEqual(result.original, self.source)
        with av.open(str(result.annotated)) as video:
            annotated = next(video.decode(video=0)).to_ndarray(format='bgr24')
        with av.open(str(result.original)) as video:
            original = next(video.decode(video=0)).to_ndarray(format='bgr24')
        self.assertFalse(np.array_equal(annotated, original))
        with result.detections_csv.open(newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            self.assertEqual(tuple(reader.fieldnames), CSV_FIELDS)
            rows = list(reader)
        self.assertEqual(len(rows), 12)
        self.assertEqual(
            tuple(rows[7][key] for key in ('frame_index', 'timestamp_seconds', 'class_name', 'confidence',
                                            'track_id', 'team', 'observed', 'tracking_provenance',
                                            'detection_counted')),
            ('1', '0.1', 'ball', '0.75', '', '', '1', 'custom_single_ball_tracker_observed', '1'),
        )
        self.assertEqual(list(result.summary.detections.values()), [3] * 4)
        self.assertEqual(result.charts.teams, {1: 0, 2: 0, None: 3})
        for chart in (result.charts.classes, result.charts.activity, result.charts.confidence):
            self.assertEqual(sum(row['Detections'] for row in chart), len(rows))

    def test_invalid_video_and_empty_results(self):
        invalid = self.root / 'bad.mov'
        invalid.write_bytes(b'invalid video')
        with self.assertRaisesRegex(ValueError, 'Cannot open video'):
            probe_video(invalid)
        result = analyze_video(self.source, StubDetector([]), StubDetector([]), .25, .15, lambda *_: None)
        self.addCleanup(result.temporary.cleanup)
        self.verify_h264(result.annotated)
        self.assertEqual(result.detections_csv.read_text(encoding='utf-8').splitlines(), [','.join(CSV_FIELDS)])
        self.assertEqual([row['Detections'] for row in result.charts.classes], [0] * 4)

    def test_avi_and_mov_inputs_get_browser_playable_previews(self):
        for suffix, codec in (('avi', 'mpeg4'), ('mov', 'libx264')):
            with self.subTest(container=suffix):
                source = self.root / f'fixture.{suffix}'
                with av.open(str(source), 'w', format=suffix) as media:
                    stream = media.add_stream(codec, rate=10)
                    stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
                    frame = av.VideoFrame.from_ndarray(np.zeros((64, 96, 3), np.uint8), format='bgr24')
                    for packet in stream.encode(frame) + stream.encode():
                        media.mux(packet)
                self.assertEqual(probe_video(source), VideoInfo(10., 96, 64, 1))
                result = analyze_video(source, StubDetector([]), StubDetector([]), .25, .15, lambda *_: None)
                self.addCleanup(result.temporary.cleanup)
                self.verify_h264(result.original, frames=1)
                self.verify_h264(result.annotated, frames=1)

    def test_encoding_failure_and_interruption_remove_partial_results(self):
        for error in (RuntimeError('Encoder failed'), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                temporary = TemporaryDirectory(dir=self.root)
                output = Path(temporary.name)
                with patch('pitchlens.dashboard_analysis.TemporaryDirectory', return_value=temporary):
                    if isinstance(error, RuntimeError):
                        with patch('pitchlens.dashboard_analysis.h264_writer', side_effect=error):
                            with self.assertRaisesRegex(RuntimeError, 'Encoder failed'):
                                analyze_video(self.source, StubDetector([]), StubDetector([]), .25, .15, lambda *_: None)
                    else:
                        def interrupt(*_):
                            raise error
                        with self.assertRaises(KeyboardInterrupt):
                            analyze_video(self.source, StubDetector([]), StubDetector([]), .25, .15, interrupt)
                self.assertFalse(output.exists())
                self.assertTrue(self.source.is_file())

    def test_streamlit_sample_navigation_and_model_error(self):
        app_path = Path(__file__).resolve().parents[1] / 'app.py'
        with patch.dict(os.environ, {'PITCHLENS_SAMPLE_DIR': str(self.root)}):
            app = AppTest.from_file(str(app_path)).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.button[0].disabled)
            self.assertEqual([slider.value for slider in app.slider], [.25, .15])
            app.selectbox[0].select(self.source.name).run()
            self.assertFalse(app.button[0].disabled)
            self.assertIn('96 × 64', app.caption[0].value)
            with patch('pitchlens.video_annotation.load_video_detectors',
                       side_effect=FileNotFoundError('Test checkpoint missing')), self.assertLogs(level='ERROR'):
                app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn('Test checkpoint missing', app.error[0].value)
            self.assertNotIn('analysis_result', app.session_state)

    def test_team_annotations_exports_counts_and_mid_video_fallback(self):
        players = [
            Detection((3., 7., 20., 60.), 0, .87),
            Detection((26., 7., 48., 60.), 0, .91),
            Detection((51., 7., 68., 60.), 0, .35),
            Detection((70., 7., 86., 25.), 0, .99),
        ]
        people = Mock(device='cpu')
        people.detect.return_value = [players[0], Detection((1., 1., 10., 15.), 1, .7), *players[1:],
                                      Detection((71., 11., 87., 30.), 2, .7)]
        ball = StubDetector([3])
        classifier = SimpleNamespace(config=AutomaticTeamConfig(), sample_count=16, cluster_sizes=(8, 8))

        def assign_teams(_frame, tracked):
            if classifier.update.call_count > 1:
                raise RuntimeError('test inference failure')
            teams = []
            for track in tracked.tracks:
                if track.class_id != 0:
                    teams.append(None)
                elif track.xyxy[0] < 25:
                    teams.append(1)
                elif track.xyxy[0] < 50:
                    teams.append(2)
                elif track.xyxy[0] < 70:
                    teams.append(1)
                else:
                    teams.append(None)
            return teams

        classifier.update = Mock(side_effect=assign_teams)
        with (patch('pitchlens.video_processing.prepare_automatic_teams', return_value=classifier),
              patch('pitchlens.tracking.is_hard_cut', return_value=False),
              patch.object(video_processing.cv2, 'putText', wraps=cv2.putText) as draw,
              patch.object(video_processing.cv2, 'rectangle', wraps=cv2.rectangle) as rectangles,
              self.assertLogs(level='WARNING')):
            result = analyze_video(self.source, people, ball, .25, .15, lambda *_: None,
                                   team_snapshot=self.root, load_team_encoder=Mock())
        self.addCleanup(result.temporary.cleanup)
        self.verify_h264(result.annotated)
        self.assertIn('frame 2', result.team_analysis.warning)
        self.assertIn('test inference failure', result.team_analysis.warning)
        self.assertEqual(classifier.update.call_count, 2)
        self.assertEqual(people.detect.call_count, 3)
        with result.detections_csv.open(newline='', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 21)
        self.assertEqual(result.charts.teams, {1: 2, 2: 1, None: 9})
        self.assertEqual(result.charts.unique_teams, {1: 2, 2: 1, None: 1})
        self.assertEqual(result.summary.detections, {'player': 12, 'goalkeeper': 3, 'referee': 3, 'ball': 3})
        self.assertEqual(result.summary.team_sample_count, 16)
        self.assertEqual(result.summary.team_cluster_sizes, (8, 8))
        self.assertEqual(result.summary.team_status, 'assignment_failed')
        first_frame = [row for row in rows if row['frame_index'] == '0']
        for class_name in ('player', 'goalkeeper', 'referee'):
            self.assertTrue(all(row['track_id'] and row['tracking_provenance'] == 'botsort_observed'
                                for row in first_frame if row['class_name'] == class_name))
        rendered_labels = [call.args[1] for call in draw.call_args_list]
        for expected in ('Player #', 'Goalkeeper #', 'Referee #', 'Ball observed'):
            self.assertTrue(any(label.startswith(expected) for label in rendered_labels), expected)
        rendered_colors = [call.args[3] for call in rectangles.call_args_list]
        self.assertEqual(TEAM_COLORS, {1: (255, 120, 0), 2: (220, 0, 220), None: (180, 180, 180)})
        for color in TEAM_COLORS.values():
            self.assertIn(color, rendered_colors)

    def test_team_setup_failures_keep_normal_exports(self):
        for stage, error in (
            ('missing', FileNotFoundError('Missing SigLIP snapshot')),
            ('invalid', RuntimeError('Invalid checkpoint')),
            ('fit', ValueError('Insufficient player crops')),
            ('fit', RuntimeError('UMAP error')),
            ('fit', ValueError('Inseparable clusters')),
        ):
            with self.subTest(stage=stage, error=error):
                loader = Mock(side_effect=error if stage in ('missing', 'invalid') else None)
                with (patch('pitchlens.video_processing.prepare_automatic_teams',
                            side_effect=error if stage == 'fit' else None),
                      self.assertLogs(level='WARNING')):
                    result = analyze_video(self.source, StubDetector([0, 1, 2]), StubDetector([3]), .25, .15,
                                           lambda *_: None, team_snapshot=self.root, load_team_encoder=loader)
                self.addCleanup(result.temporary.cleanup)
                self.verify_h264(result.annotated)
                self.assertIn(str(error), result.team_analysis.warning)
                self.assertEqual(result.summary.team_status, 'setup_failed')
                self.assertEqual(result.charts.teams, {1: 0, 2: 0, None: 3})
                with result.detections_csv.open(newline='', encoding='utf-8') as file:
                    self.assertEqual([row['team'] for row in csv.DictReader(file)], [''] * 12)

    def test_cached_streamlit_candidates_do_not_exceed_output_threshold(self):
        from app import cached_detectors

        cached_detectors.clear()
        self.addCleanup(cached_detectors.clear)
        settings = VideoDetectionSettings(
            self.root, self.root / 'people.pt', 640, .25, self.root / 'ball.pt', BallDetectorConfig(),
        )
        config = TrackingConfig(person_low=.60, person_high=.70, person_new=.70)
        with patch('app.load_video_detectors', return_value=(StubDetector([]), StubDetector([]))) as load:
            cached_detectors(settings, config)
        self.assertEqual(load.call_args.kwargs['candidate_confidence'], .25)

    def test_dashboard_uses_production_detectors_and_configured_storage(self):
        from app import load_settings

        root = self.root.resolve()
        with patch.dict(os.environ, {'PITCHLENS_STORAGE_ROOT': str(root)}):
            settings, snapshot = load_settings()
        self.assertTrue(settings.people_weights.as_posix().endswith('/detection-candidate-v2-640/weights/best.pt'))
        self.assertEqual((settings.people_image_size, settings.people_confidence), (640, .25))
        self.assertEqual(settings.ball_weights, root / 'models/pretrained/yolo-sn-ball-opt.pt')
        self.assertEqual(settings.ball_config, BallDetectorConfig(image_size=960, confidence=.15))
        self.assertEqual(snapshot, root / 'models/pretrained/siglip-base-patch16-224')

    def test_samples_follow_configured_storage_and_explicit_override(self):
        from app import load_settings, sample_videos
        from pitchlens.ball_detector import DETECTION_CONFIG

        values = json.loads(DETECTION_CONFIG.read_bytes())
        default = Path(values['storage_root']).resolve()
        alternate = self.root / 'alternate'
        footage = alternate / 'footage'
        footage.mkdir(parents=True)
        sample = footage / 'alternate.mp4'
        sample.touch()
        with patch.dict(os.environ, {'PITCHLENS_STORAGE_ROOT': '', 'PITCHLENS_SAMPLE_DIR': ''}):
            settings, _ = load_settings()
            self.assertEqual(settings.storage_root, default)
            with patch.object(Path, 'iterdir', autospec=True, return_value=iter(())) as list_samples:
                self.assertEqual(sample_videos(settings.storage_root), {})
            list_samples.assert_called_once_with(default / 'footage')

            alternate_config = self.root / 'detection.json'
            alternate_config.write_text(json.dumps({**values, 'storage_root': str(alternate)}), encoding='utf-8')
            with patch('pitchlens.ball_detector.DETECTION_CONFIG', alternate_config):
                settings, _ = load_settings()
            self.assertEqual(sample_videos(settings.storage_root), {sample.name: sample})
            self.assertEqual(sample_videos(self.root / 'missing-storage'), {})
            with patch.dict(os.environ, {'PITCHLENS_SAMPLE_DIR': str(self.root)}):
                self.assertEqual(sample_videos(settings.storage_root), {self.source.name: self.source})

    def test_dashboard_reports_early_stop_and_removes_incomplete_results(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        app_path = Path(__file__).resolve().parents[1] / 'app.py'
        capture = Mock()
        frame = np.zeros((64, 96, 3), np.uint8)
        capture.get.side_effect = [0., 100.]
        capture.set.return_value = True
        capture.read.side_effect = [(True, frame), (False, None), (True, frame.copy())]
        temporary = TemporaryDirectory(dir=self.root)
        self.addCleanup(temporary.cleanup)
        with (patch.dict(os.environ, {'PITCHLENS_SAMPLE_DIR': str(self.root)}),
              patch('pitchlens.video_annotation.load_video_detectors',
                    return_value=(StubDetector([]), StubDetector([]))),
              patch('pitchlens.automatic_team.load_automatic_team_encoder', side_effect=FileNotFoundError('test snapshot')),
              patch('pitchlens.video_processing.logging.warning')):
            app = AppTest.from_file(str(app_path)).run()
            app.selectbox[0].select(self.source.name).run()
            app.button[0].click().run()
            self.assertTrue(app.get('download_button'))
            previous = app.session_state['analysis_result'].annotated
            with (patch('pitchlens.video_processing.open_video',
                        return_value=nullcontext((capture, VideoInfo(10., 96, 64, 3)))),
                  patch('pitchlens.video_processing._declared_frame_count', return_value=(None, False)),
                  patch('pitchlens.dashboard_analysis.TemporaryDirectory', return_value=temporary)):
                app.button[0].click().run()
        self.assertIn('Incomplete source video', app.error[0].value)
        self.assertFalse(app.get('download_button'))
        self.assertFalse(previous.exists())
        self.assertFalse(Path(temporary.name).exists())

    def test_dashboard_labels_results_when_source_completeness_is_unverified(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        app_path = Path(__file__).resolve().parents[1] / 'app.py'
        capture = Mock()
        capture.get.return_value = 0.
        capture.set.return_value = False
        capture.read.side_effect = [(True, np.zeros((64, 96, 3), np.uint8)), (False, None)]
        with (patch.dict(os.environ, {'PITCHLENS_SAMPLE_DIR': str(self.root)}),
              patch('pitchlens.video_annotation.load_video_detectors',
                    return_value=(StubDetector([]), StubDetector([]))),
              patch('pitchlens.automatic_team.load_automatic_team_encoder', side_effect=FileNotFoundError('test snapshot')),
              patch('pitchlens.video_processing.logging.warning'),
              patch('pitchlens.video_processing.open_video',
                    return_value=nullcontext((capture, VideoInfo(10., 96, 64, 0))))):
            app = AppTest.from_file(str(app_path)).run()
            app.selectbox[0].select(self.source.name).run()
            app.button[0].click().run()
        self.assertFalse(app.error)
        self.assertTrue(app.get('download_button'))
        result = app.session_state['analysis_result']
        self.addCleanup(result.temporary.cleanup)
        self.assertEqual(result.summary.completion_status, 'unverified')
        self.assertTrue(any('Source completeness could not be verified' in warning.value for warning in app.warning))

    def test_zero_detection_result_shows_an_accurate_empty_state(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        app_path = Path(__file__).resolve().parents[1] / 'app.py'
        people, ball = StubDetector([]), StubDetector([])
        classifier = AutomaticTeamClassifier(Mock())
        classifier.prototypes = np.eye(2, dtype=np.float32)
        with (patch.dict(os.environ, {'PITCHLENS_SAMPLE_DIR': str(self.root)}),
              patch('pitchlens.video_annotation.load_video_detectors', return_value=(people, ball)),
              patch('pitchlens.automatic_team.load_automatic_team_encoder', return_value=Mock()),
              patch('pitchlens.video_processing.prepare_automatic_teams', return_value=classifier)):
            app = AppTest.from_file(str(app_path)).run()
            app.selectbox[0].select(self.source.name).run()
            app.button[0].click().run()
        self.assertFalse(app.exception)
        messages = [element.value for element in app.info]
        self.assertTrue(any('No detections met the selected thresholds' in text for text in messages))
        self.assertTrue(any('detection export are available' in text for text in messages))

    def test_cut_reconfirms_the_same_teams_in_the_export(self):
        source = self.root / 'cuts.mp4'
        with opencv_mp4_writer(source, VideoInfo(10., 96, 64, 42)) as writer:
            for intensity in (0, 255, 0):
                for _ in range(14):
                    writer.write(np.full((64, 96, 3), intensity, dtype=np.uint8))
        people = Mock(device='cpu')
        people.detect.return_value = [Detection((3., 7., 20., 60.), 0, .90),
                                      Detection((27., 7., 45., 60.), 0, .90)]
        encoder = Mock(return_value=np.eye(2, dtype=np.float32))
        classifier = AutomaticTeamClassifier(encoder)
        classifier.prototypes = np.eye(2, dtype=np.float32)
        with patch('pitchlens.video_processing.prepare_automatic_teams', return_value=classifier):
            result = analyze_video(source, people, StubDetector([]), .25, .15, lambda *_: None,
                                   team_snapshot=self.root, load_team_encoder=Mock())
        self.addCleanup(result.temporary.cleanup)
        self.assertIsNone(result.team_analysis.warning)
        self.assertEqual(result.summary.team_status, 'completed')
        self.assertEqual(result.team_analysis.camera_cuts, 2)
        self.assertEqual(result.charts.teams, {1: 6, 2: 6, None: 72})
        self.assertEqual(encoder.call_count, 6)
        with result.detections_csv.open(newline='', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        for i in (0, 14, 28):
            self.assertEqual([row['team'] for row in rows[2*i:2*i + 28]], [''] * 24 + ['1', '2'] * 2)

    def test_streamlit_uses_cached_models_and_keeps_results_between_reruns(self):
        self.addCleanup(st.cache_resource.clear)
        st.cache_resource.clear()
        app_path = Path(__file__).resolve().parents[1] / 'app.py'
        people, ball = StubDetector([0, 1, 2]), StubDetector([3])
        second_source = self.root / 'second.mp4'
        second_source.write_bytes(self.source.read_bytes())
        with (patch.dict(os.environ, {'PITCHLENS_SAMPLE_DIR': str(self.root)}),
              patch('pitchlens.video_annotation.load_video_detectors', return_value=(people, ball)) as load,
              patch('pitchlens.automatic_team.load_automatic_team_encoder') as load_encoder,
              patch('pitchlens.video_processing.prepare_automatic_teams') as fit,
              patch('pitchlens.video_processing.Tracker', wraps=Tracker) as tracker):
            def fitted(*_args, **_kwargs):
                model = AutomaticTeamClassifier(Mock())
                model.prototypes = np.eye(2, dtype=np.float32)
                return model

            fit.side_effect = fitted
            app = AppTest.from_file(str(app_path)).run()
            app.selectbox[0].select(self.source.name).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual([(metric.label, metric.value) for metric in app.metric], [
                ('Player detection instances', '3'),
                ('Goalkeeper detection instances', '3'),
                ('Referee detection instances', '3'),
                ('Ball detection instances', '3'),
                ('Unique player tracks', '1'),
                ('Unique goalkeeper tracks', '1'),
                ('Unique referee tracks', '1'),
                ('Ball tracking segments', '1'),
                ('Team A player detection instances', '0'),
                ('Team B player detection instances', '0'),
                ('Unknown player detection instances', '3'),
            ])
            captions = [caption.value for caption in app.caption]
            self.assertTrue(any('3 frames processed' in caption and 'processing FPS' in caption for caption in captions))
            self.assertTrue(any('Team preparation' in caption and 'Camera cuts 0' in caption for caption in captions))
            markdown = [element.value for element in app.markdown]
            self.assertIn('**Detection distribution**', markdown)
            self.assertIn('**Detection confidence distribution**', markdown)
            self.assertNotIn('**Detection activity over time**', markdown)
            self.assertFalse(any(caption.startswith('Counts per ') for caption in captions))
            self.assertEqual(len(app.get('vega_lite_chart')) + len(app.get('arrow_vega_lite_chart')), 2)
            self.assertEqual([button.label for button in app.get('download_button')],
                             ['Download detections CSV', 'Download annotated MP4'])
            previous = app.session_state['analysis_result'].annotated
            app.slider[0].set_value(.50).run()
            self.assertEqual(app.session_state['analysis_result'].annotated, previous)
            self.assertEqual(people.thresholds, [.1] * 3)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(previous.exists())
            self.assertEqual(people.thresholds, [.1] * 6)
            app.selectbox[0].select(second_source.name).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.warning)
            self.assertEqual([call.args[0] for call in fit.call_args_list], [self.source, self.source, second_source])
            self.assertEqual(tracker.call_count, 3)
            load_encoder.assert_called_once()
            load.assert_called_once()
            latest = app.session_state['analysis_result'].annotated
            app.selectbox[0].set_value(None).run()
            self.assertFalse(latest.exists())
            self.assertTrue(self.source.exists())
