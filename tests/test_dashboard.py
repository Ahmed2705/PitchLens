"""Exercise the dashboard against short generated media and deterministic detectors."""

import csv
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pitchlens.detector import Detection
from pitchlens.automatic_team import AutomaticTeamConfig, AutomaticTeamClassifier
from pitchlens.tracking import PlayerAssociator
from pitchlens import video_annotation
from pitchlens.video_annotation import VideoInfo, opencv_mp4_writer, probe_video

HAS_DASHBOARD = all(importlib.util.find_spec(name) is not None for name in ('av', 'streamlit'))
if HAS_DASHBOARD:
    import av
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from pitchlens.dashboard_analysis import CSV_FIELDS, TEAM_COLORS, analyze_video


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
        self.assertEqual(people.thresholds, [.3] * 3)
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
        self.assertEqual(rows[7], dict(zip(CSV_FIELDS, ('1', '0.1', 'ball', '0.75', '3.0', '7.0', '21.0', '25.0', ''))))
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
        classifier = SimpleNamespace(config=AutomaticTeamConfig(), update=Mock(side_effect=[
            [1, 2, 1, 2], RuntimeError('test inference failure'),
        ]))
        with (patch('pitchlens.dashboard_analysis.prepare_automatic_teams', return_value=classifier),
              patch('pitchlens.tracking.is_hard_cut', return_value=False),
              patch.object(video_annotation, '_draw_label', wraps=video_annotation._draw_label) as draw,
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
        self.assertEqual([row['team'] for row in rows], ['1', '', '2', '', '', '', ''] + [''] * 14)
        self.assertEqual(result.charts.teams, {1: 1, 2: 1, None: 10})
        self.assertEqual(result.summary.detections, {'player': 12, 'goalkeeper': 3, 'referee': 3, 'ball': 3})
        for row, box, call in zip(rows[:7], [*people.detect.return_value, Detection((3., 7., 21., 25.), 3, .75)],
                                  draw.call_args_list[:7], strict=True):
            self.assertEqual(tuple(float(row[key]) for key in ('x1', 'y1', 'x2', 'y2')), box.xyxy)
            self.assertEqual(float(row['confidence']), box.confidence)
            label, color = call.args[1], call.args[3]
            if box.class_id == 0:
                team = int(row['team']) if row['team'] else None
                self.assertEqual(color, TEAM_COLORS[team])
                name = {1: 'Team A', 2: 'Team B', None: 'Unknown'}[team]
                self.assertEqual(label, f'Player · {name} {box.confidence:.2f}')
            else:
                self.assertEqual(label, f'{row["class_name"].title()} {box.confidence:.2f}')

    def test_team_setup_failures_keep_normal_exports(self):
        for stage, error in (
            ('missing', FileNotFoundError('Missing SigLIP snapshot')),
            ('invalid', RuntimeError('Invalid checkpoint')),
            ('fit', ValueError('Insufficient player crops')),
            ('fit', RuntimeError('UMAP error')),
            ('fit', ValueError('Inseparable clusters')),
            ('tracker', RuntimeError('Tracker failed')),
        ):
            with self.subTest(stage=stage, error=error):
                loader = Mock(side_effect=error if stage in ('missing', 'invalid') else None)
                with (patch('pitchlens.dashboard_analysis.prepare_automatic_teams',
                            side_effect=error if stage == 'fit' else None),
                      patch('pitchlens.tracking.BOTSORT',
                            side_effect=error if stage == 'tracker' else None),
                      self.assertLogs(level='WARNING')):
                    result = analyze_video(self.source, StubDetector([0, 1, 2]), StubDetector([3]), .25, .15,
                                           lambda *_: None, team_snapshot=self.root, load_team_encoder=loader)
                self.addCleanup(result.temporary.cleanup)
                self.verify_h264(result.annotated)
                self.assertIn(str(error), result.team_analysis.warning)
                self.assertEqual(result.charts.teams, {1: 0, 2: 0, None: 3})
                with result.detections_csv.open(newline='', encoding='utf-8') as file:
                    self.assertEqual([row['team'] for row in csv.DictReader(file)], [''] * 12)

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
        with patch('pitchlens.dashboard_analysis.prepare_automatic_teams', return_value=classifier):
            result = analyze_video(source, people, StubDetector([]), .25, .15, lambda *_: None,
                                   team_snapshot=self.root, load_team_encoder=Mock())
        self.addCleanup(result.temporary.cleanup)
        self.assertIsNone(result.team_analysis.warning)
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
              patch('pitchlens.dashboard_analysis.prepare_automatic_teams') as fit,
              patch('pitchlens.dashboard_analysis.PlayerAssociator', side_effect=PlayerAssociator) as assoc):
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
            self.assertEqual([metric.value for metric in app.metric], ['3'] * 4 + ['0', '0', '3'])
            self.assertEqual(len(app.get('vega_lite_chart')) + len(app.get('arrow_vega_lite_chart')), 3)
            previous = app.session_state['analysis_result'].annotated
            app.slider[0].set_value(.50).run()
            self.assertEqual(app.session_state['analysis_result'].annotated, previous)
            self.assertEqual(people.thresholds, [.25] * 3)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(previous.exists())
            self.assertEqual(people.thresholds, [.25] * 3 + [.50] * 3)
            app.selectbox[0].select(second_source.name).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.warning)
            self.assertEqual([call.args[0] for call in fit.call_args_list], [self.source, self.source, second_source])
            self.assertEqual(assoc.call_count, 3)
            load_encoder.assert_called_once()
            load.assert_called_once()
            latest = app.session_state['analysis_result'].annotated
            app.selectbox[0].set_value(None).run()
            self.assertFalse(latest.exists())
            self.assertTrue(self.source.exists())
