"""Shared processing engine integration tests using generated short clips."""

from contextlib import contextmanager, redirect_stdout
import csv
from io import StringIO
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pitchlens.automatic_team import AutomaticTeamClassifier, AutomaticTeamConfig
from pitchlens.detector import Detection
from pitchlens.tracking import FrameTracks, Track, TrackingConfig
from pitchlens.video_annotation import VideoInfo, open_video, opencv_mp4_writer
from pitchlens.video_processing import (
    CSV_FIELDS, IncompleteVideoError, _declared_frame_count, _draw_tracks, _has_nonfragmented_movie_header,
    _track_rows, process_video,
)
from scripts import track_video


class SequenceDetector:
    device = 'cpu'

    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def detect(self, frame, *, confidence):
        self.calls.append((frame.copy(), confidence))
        return self.outputs[min(len(self.calls) - 1, len(self.outputs) - 1)]


class ColorEncoder:
    def __call__(self, crops):
        return np.asarray([
            [1., 0.] if float(crop[:, :, 2].mean()) > float(crop[:, :, 0].mean()) else [0., 1.]
            for crop in crops
        ], dtype=np.float32)


class VideoProcessingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'fixture.mp4'

    def write_video(self, frames):
        height, width = frames[0].shape[:2]
        with opencv_mp4_writer(self.source, VideoInfo(10., width, height, len(frames))) as writer:
            for frame in frames:
                writer.write(frame)

    def process(self, people, ball, name='first', **kwargs):
        video = self.root / f'{name}.mp4'
        csv_path = self.root / f'{name}.csv'
        jsonl_path = self.root / f'{name}.jsonl'
        options = {
            'people_confidence': .25,
            'ball_confidence': .15,
            'tracking_config': TrackingConfig(),
        }
        options.update(kwargs)
        summary = process_video(
            self.source, people, ball, lambda info: opencv_mp4_writer(video, info),
            csv_path=csv_path, jsonl_path=jsonl_path,
            **options,
        )
        return summary, video, csv_path, jsonl_path

    @contextmanager
    def mock_source(self, reported_frames, timestamps, *, declared_frames=None, seek_timestamp=None,
                    count_covers_source=True):
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        capture = Mock()
        reads = [(True, frame.copy()) for _ in timestamps] + [(False, None)]
        capture.set.return_value = seek_timestamp is not None
        if seek_timestamp is not None:
            reads.append((True, frame))
        capture.read.side_effect = reads
        self.source.touch()

        def video_property(prop):
            properties = {cv2.CAP_PROP_FPS: 10., cv2.CAP_PROP_FRAME_WIDTH: 96., cv2.CAP_PROP_FRAME_HEIGHT: 64.,
                          cv2.CAP_PROP_FRAME_COUNT: float(reported_frames)}
            return next(timestamp_values) if prop == cv2.CAP_PROP_POS_MSEC else properties[prop]

        timestamp_values = iter(timestamps if seek_timestamp is None else [*timestamps, seek_timestamp])
        capture.get.side_effect = video_property
        with (patch('pitchlens.video_annotation.cv2.VideoCapture', return_value=capture),
              patch('pitchlens.video_processing._declared_frame_count',
                    return_value=(declared_frames, declared_frames is not None and count_covers_source))):
            yield capture

    def test_normal_completion_with_metadata_matching_source(self):
        self.write_video([np.zeros((64, 96, 3), dtype=np.uint8)] * 3)
        summary, *_ = self.process(SequenceDetector([[]]), SequenceDetector([[]]))
        self.assertEqual((summary.frames, summary.completion_status), (3, 'complete'))

    def test_unknown_frame_count_is_unverified(self):
        with self.mock_source(0, [0., 100.]) as capture:
            summary, *_ = self.process(SequenceDetector([[]]), SequenceDetector([[]]))
        self.assertEqual((summary.frames, summary.completion_status), (2, 'unverified'))
        capture.set.assert_not_called()

    def test_inaccurate_or_conflicting_metadata_is_unverified(self):
        cases = [(3, [0.], 1), (3, [0., 200.], 3), (1, [0., 100.], 2), (3, [0.], None)]
        for index, (reported, timestamps, declared) in enumerate(cases):
            with self.subTest(reported=reported, timestamps=timestamps, declared=declared):
                with self.mock_source(reported, timestamps, declared_frames=declared):
                    summary, *_ = self.process(SequenceDetector([[]]), SequenceDetector([[]]), name=f'case{index}')
                self.assertEqual((summary.frames, summary.completion_status), (len(timestamps), 'unverified'))

    def test_declared_count_requires_a_positive_frame_total_for_one_video_stream(self):
        stream = SimpleNamespace(frames=3)
        container = SimpleNamespace(streams=SimpleNamespace(video=[stream]), format=SimpleNamespace(name='avi'))

        @contextmanager
        def open_container(_):
            yield container

        with patch.dict('sys.modules', {'av': SimpleNamespace(open=open_container, FFmpegError=OSError)}):
            self.assertEqual(_declared_frame_count(self.source), (3, True))
            for count in (0, -1):
                stream.frames = count
                self.assertEqual(_declared_frame_count(self.source), (None, False))
            stream.frames = 3
            container.streams.video.append(SimpleNamespace(frames=3))
            self.assertEqual(_declared_frame_count(self.source), (None, False))

    def test_confirmed_early_stop_releases_capture_and_writers(self):
        for index, (reported, declared, eligible) in enumerate(((3, 3, True), (3, None, False), (1, 3, False))):
            with (self.subTest(reported=reported, declared=declared, eligible=eligible),
                  self.mock_source(reported, [0.], declared_frames=declared, seek_timestamp=100.,
                                   count_covers_source=eligible) as capture):
                writer = Mock()
                with (patch('pitchlens.video_annotation.cv2.VideoWriter', return_value=writer),
                      self.assertRaisesRegex(IncompleteVideoError, 'Incomplete source video')):
                    self.process(SequenceDetector([[]]), SequenceDetector([[]]), name=f'incomplete{index}')
                capture.release.assert_called_once()
                writer.release.assert_called_once()

    def test_explicit_frame_limit_is_reported_without_an_extra_decode(self):
        with self.mock_source(3, [0.], declared_frames=3) as capture:
            summary, *_ = self.process(SequenceDetector([[]]), SequenceDetector([[]]), max_frames=1)
        self.assertEqual((summary.frames, summary.completion_status), (1, 'frame_limited'))
        capture.read.assert_called_once()

    def test_stale_avi_frame_count_does_not_discard_decodable_frames(self):
        import av

        original = self.root / 'original.avi'
        writer = cv2.VideoWriter(str(original), cv2.VideoWriter_fourcc(*'MJPG'), 10., (96, 64))
        try:
            self.assertTrue(writer.isOpened(), 'The OpenCV AVI MJPEG encoder is required for this fixture')
            for intensity in (0, 30, 60):
                writer.write(np.full((64, 96, 3), intensity, dtype=np.uint8))
        finally:
            writer.release()
        with av.open(str(original)) as container:
            self.assertEqual(container.streams.video[0].frames, 3)
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 3)

        data = bytearray(original.read_bytes())
        # AVI main header dwTotalFrames and stream header dwLength.
        for header, offset in ((b'avih', 16), (b'strh', 32)):
            count_offset = data.index(header) + 8 + offset
            self.assertEqual(struct.unpack_from('<I', data, count_offset)[0], 3)
            struct.pack_into('<I', data, count_offset, 8)
        self.source = self.root / 'stale.avi'
        self.source.write_bytes(data)
        with av.open(str(self.source)) as container:
            self.assertEqual(container.streams.video[0].frames, 8)
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 3)
        with open_video(self.source) as (capture, info):
            self.assertEqual(info.frame_count, 8)
            self.assertEqual(sum(1 for _ in iter(lambda: capture.read()[0], False)), 3)

        summary, video, *_ = self.process(SequenceDetector([[]]), SequenceDetector([[]]))
        self.assertEqual((summary.frames, summary.completion_status), (3, 'unverified'))
        with av.open(str(video)) as container:
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 3)

    @staticmethod
    def write_fragmented_mp4(path, *, empty_movie_header, keyframe_interval):
        import av

        movflags = '+frag_keyframe+default_base_moof'
        if empty_movie_header:
            movflags += '+empty_moov'
        interval = str(keyframe_interval)
        with av.open(str(path), 'w', format='mp4', options={'movflags': movflags}) as container:
            stream = container.add_stream('libx264', rate=10, options={
                'g': interval, 'keyint_min': interval, 'sc_threshold': '0', 'bf': '0',
            })
            stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
            for intensity in range(0, 180, 30):
                frame = av.VideoFrame.from_ndarray(np.full((64, 96, 3), intensity, np.uint8), format='bgr24')
                container.mux(stream.encode(frame))
            container.mux(stream.encode())

    def test_fragment_prefix_is_unverified_in_both_cli_modes(self):
        import av

        original = self.root / 'six-frames.mp4'
        self.write_fragmented_mp4(original, empty_movie_header=True, keyframe_interval=1)
        with av.open(str(original)) as container:
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 6)

        data = original.read_bytes()
        offset, fragments = 0, []
        while offset < len(data):
            size, kind = struct.unpack_from('>I4s', data, offset)
            self.assertGreaterEqual(size, 8)
            if kind == b'moof':
                fragments.append(offset)
            offset += size
        self.assertEqual(len(fragments), 6)
        self.source.write_bytes(data[:fragments[3]])
        with av.open(str(self.source)) as container:
            self.assertEqual(container.streams.video[0].frames, 0)
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 3)
        with open_video(self.source) as (_, info):
            self.assertEqual(info.frame_count, 3)

        self.assert_unverified_cli_results()

    def assert_unverified_cli_results(self):
        import av

        for use_pyav in (True, False):
            with self.subTest(use_pyav=use_pyav):
                output = self.root / f'cli-{use_pyav}.mp4'
                args = ['track_video.py', '--input', str(self.source), '--output', str(output),
                        '--siglip-snapshot', str(self.root / 'missing-siglip')]
                models = (SequenceDetector([[]]), SequenceDetector([[]]))
                with (patch.dict('sys.modules', {'av': av if use_pyav else None}),
                      patch('sys.argv', args), patch.object(track_video, 'load_video_detectors', return_value=models),
                      patch('pitchlens.video_processing.logging.warning'), redirect_stdout(StringIO())):
                    track_video.main()
                self.assertTrue(all(output.with_suffix(suffix).is_file() for suffix in ('.mp4', '.csv', '.jsonl', '.json')))
                report = json.loads(output.with_suffix('.json').read_bytes())
                self.assertEqual((report['frames'], report['completion_status']), (3, 'unverified'))

    def test_initial_sample_table_does_not_certify_fragmented_mp4_completion(self):
        import av
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        original = self.root / 'initial-and-later.mp4'
        self.write_fragmented_mp4(original, empty_movie_header=False, keyframe_interval=3)
        data = original.read_bytes()

        def fixture_boxes(start, end):
            offset = start
            while offset < end:
                size, kind = struct.unpack_from('>I4s', data, offset)
                self.assertTrue(8 <= size <= end - offset)
                yield kind, offset, size
                offset += size
            self.assertEqual(offset, end)

        boxes = list(fixture_boxes(0, len(data)))
        extensions = [offset for kind, offset, _ in boxes if kind == b'moof']
        self.assertEqual(len(extensions), 1)
        first_fragment = extensions[0]
        _, movie_offset, movie_size = next(box for box in boxes if box[0] == b'moov')
        self.assertLessEqual(movie_offset + movie_size, first_fragment)
        self.assertIn(b'mvex', {kind for kind, _, _ in fixture_boxes(movie_offset + 8, movie_offset + movie_size)})
        with av.open(str(original)) as container:
            self.assertEqual(container.streams.video[0].frames, 3)
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 6)

        self.source.write_bytes(data[:first_fragment])
        with patch.dict('sys.modules', {'av': None}):
            self.assertFalse(_has_nonfragmented_movie_header(self.source))
        with av.open(str(self.source)) as container:
            self.assertEqual(container.streams.video[0].frames, 3)
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 3)
        with open_video(self.source) as (capture, info):
            self.assertEqual(info.frame_count, 3)
            self.assertEqual(sum(1 for _ in iter(lambda: capture.read()[0], False)), 3)
        self.assert_unverified_cli_results()

        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        app_path = Path(__file__).resolve().parents[1] / 'app.py'
        models = (SequenceDetector([[]]), SequenceDetector([[]]))
        with (patch.dict(os.environ, {'PITCHLENS_SAMPLE_DIR': str(self.root)}),
              patch('pitchlens.video_annotation.load_video_detectors', return_value=models),
              patch('pitchlens.automatic_team.load_automatic_team_encoder', side_effect=FileNotFoundError('test snapshot')),
              patch('pitchlens.video_processing.logging.warning')):
            app = AppTest.from_file(str(app_path), default_timeout=10).run()
            app.selectbox[0].select(self.source.name).run()
            app.button[0].click().run()
        self.assertFalse(app.error)
        self.assertTrue(app.get('download_button'))
        result = app.session_state['analysis_result']
        self.addCleanup(result.temporary.cleanup)
        self.assertEqual((result.summary.frames, result.summary.completion_status), (3, 'unverified'))
        self.assertTrue(any('Source completeness could not be verified' in warning.value for warning in app.warning))
        self.assertEqual([item.proto.text for item in app.get('progress')], ['Analysis processed · 3 frames'])

    def test_movie_header_inspection_skips_payload_and_validates_box_sizes(self):
        def box(kind, payload, *, extended=False):
            if extended:
                return struct.pack('>I4sQ', 1, kind, 16 + len(payload)) + payload
            return struct.pack('>I4s', 8 + len(payload), kind) + payload

        marker_in_payload = box(b'mdat', b'mvex')
        normal_movie = box(b'moov', box(b'free', b'mvex', extended=True), extended=True)
        cases = {
            'extended sizes and payload markers': (marker_in_payload + normal_movie, True),
            'extended mvex': (box(b'moov', box(b'mvex', b'', extended=True)), False),
            'truncated extended header': (struct.pack('>I4sI', 1, b'moov', 0), False),
            'oversized box': (normal_movie + struct.pack('>I4s', 100, b'mdat'), False),
            'oversized child': (box(b'moov', struct.pack('>I4s', 100, b'free')), False),
            'undersized box': (struct.pack('>I4s', 4, b'free') + normal_movie, False),
            'zero-sized final mdat': (normal_movie + struct.pack('>I4s', 0, b'mdat') + b'mvex', True),
        }
        for description, (contents, expected) in cases.items():
            with self.subTest(description=description):
                self.source.write_bytes(contents)
                self.assertEqual(_has_nonfragmented_movie_header(self.source), expected)

    def test_full_person_and_ball_tracking_exports_counts_and_provenance(self):
        frames = [np.full((120, 180, 3), 35, dtype=np.uint8) for _ in range(5)]
        self.write_video(frames)
        people_detections = [
            Detection((10., 10., 42., 100.), 0, .92),
            Detection((65., 10., 97., 100.), 1, .90),
            Detection((120., 10., 152., 100.), 2, .88),
        ]
        people = SequenceDetector([people_detections] * 5)
        ball = SequenceDetector([
            [Detection((85., 77., 93., 85.), 3, .80)],
            [Detection((88., 77., 96., 85.), 3, .78)],
            [], [], [],
        ])
        draw_text = cv2.putText
        with patch('pitchlens.video_processing.cv2.putText', wraps=draw_text) as labels:
            summary, video, csv_path, jsonl_path = self.process(people, ball)

        self.assertEqual(summary.frames, 5)
        self.assertEqual(summary.detections, {'player': 5, 'goalkeeper': 5, 'referee': 5, 'ball': 2})
        self.assertEqual(summary.unique_tracks, {'player': 1, 'goalkeeper': 1, 'referee': 1})
        self.assertEqual(summary.ball_observed_frames, 2)
        self.assertEqual(summary.ball_predicted_frames, 2)
        self.assertEqual(summary.ball_tracking_segments, 1)
        self.assertEqual(summary.people_tracker, {
            'backend': 'BOTSORT', 'gmc_method': 'sparseOptFlow', 'with_reid': False,
        })
        self.assertAlmostEqual(summary.processing_fps, 5 / summary.elapsed_seconds)
        self.assertEqual([call[1] for call in people.calls], [.1] * 5)
        self.assertEqual([call[1] for call in ball.calls], [.15] * 5)

        with csv_path.open(newline='', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(tuple(rows[0]), CSV_FIELDS)
        self.assertEqual(len(rows), 19)
        for class_name in ('player', 'goalkeeper', 'referee'):
            class_rows = [row for row in rows if row['class_name'] == class_name]
            self.assertEqual(len(class_rows), 5)
            self.assertTrue(all(row['track_id'] for row in class_rows))
            self.assertTrue(all(row['tracking_provenance'] == 'botsort_observed' for row in class_rows))
            self.assertTrue(all(row['observed'] == '1' for row in class_rows))
        ball_rows = [row for row in rows if row['class_name'] == 'ball']
        self.assertEqual(sum(row['detection_counted'] == '1' for row in ball_rows), 2)
        self.assertEqual(sum(row['observed'] == '0' for row in ball_rows), 2)
        self.assertEqual(sum(row['tracking_provenance'] == 'custom_single_ball_tracker_predicted'
                             for row in ball_rows), 2)
        self.assertTrue(any('Ball observed' in call.args[1] for call in labels.call_args_list))
        self.assertTrue(any('Ball predicted' in call.args[1] for call in labels.call_args_list))

        with jsonl_path.open(encoding='utf-8') as file:
            records = [json.loads(line) for line in file]
        self.assertEqual(len(records), 5)
        self.assertEqual({row['class_id'] for row in records[0]['tracks']}, {0, 1, 2, 3})
        self.assertTrue(all('team' in row and 'tracking_provenance' in row for row in records[0]['tracks']))
        capture = cv2.VideoCapture(str(video))
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
        finally:
            capture.release()

    def test_csv_observation_rows_keep_detector_boxes_and_confidence(self):
        detector = Detection((10., 10., 30., 50.), 0, .92)
        tracked = FrameTracks(0, 0, False, (Track((11., 12., 32., 52.), 0, 7, .88, True),), ())
        tracker = Mock(detection_indices={(0, 7): 0}, ball_detection_index=None)
        row = _track_rows(0, 0., tracked, [detector], tracker, [None], .25, .15)[0]
        self.assertEqual(row[5], .92)
        self.assertEqual(row[6:10], detector.xyxy)
        self.assertEqual(row[10], 7)

    def test_low_confidence_person_tracks_stay_hidden_from_video_overlay(self):
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        tracked = FrameTracks(0, 0, False, (
            Track((5., 5., 25., 60.), 0, 1, .20, True),
            Track((35., 5., 55., 60.), 0, 2, .90, True),
            Track((70., 40., 78., 48.), 3, None, .30, True),
        ), ())
        with patch('pitchlens.video_processing.cv2.rectangle') as rectangle:
            _draw_tracks(frame, tracked, [None, None, None], .25)
        self.assertEqual(rectangle.call_count, 2)

    def test_ball_tracking_segment_count_includes_same_frame_reacquisition(self):
        self.write_video([np.full((120, 180, 3), 35, dtype=np.uint8) for _ in range(4)])
        ball = SequenceDetector([
            [Detection((20., 70., 28., 78.), 3, .8)], [], [],
            [Detection((130., 70., 138., 78.), 3, .8)],
        ])
        summary, _, _, _ = self.process(SequenceDetector([[]] * 4), ball, 'reacquire')
        self.assertEqual(summary.ball_observed_frames, 2)
        self.assertEqual(summary.ball_predicted_frames, 2)
        self.assertEqual(summary.ball_tracking_segments, 2)

    def test_team_sampling_uses_the_shared_output_candidate_floor(self):
        self.write_video([np.zeros((120, 180, 3), dtype=np.uint8)])
        people = SequenceDetector([[]])
        classifier = AutomaticTeamClassifier(Mock())
        classifier.prototypes = np.eye(2, dtype=np.float32)
        classifier.sample_count = 16
        classifier.cluster_sizes = (8, 8)
        preparer = Mock(return_value=classifier)
        config = TrackingConfig(person_low=.60, person_high=.70, person_new=.70)
        self.process(
            people, SequenceDetector([[]]), 'team-threshold',
            people_confidence=.70, tracking_config=config, team_snapshot=self.root,
            load_team_encoder=Mock(), team_preparer=preparer,
        )
        self.assertEqual([call[1] for call in people.calls], [.60])
        self.assertEqual(preparer.call_args.kwargs['confidence'], .60)

    def test_each_video_analysis_gets_independent_tracker_state(self):
        self.write_video([np.zeros((120, 180, 3), dtype=np.uint8) for _ in range(2)])
        detections = [Detection((10., 10., 42., 100.), 0, .92)]
        first = self.process(SequenceDetector([detections] * 2), SequenceDetector([[], []]), 'one')
        second = self.process(SequenceDetector([detections] * 2), SequenceDetector([[], []]), 'two')
        self.assertEqual(first[0].unique_tracks, {'player': 1, 'goalkeeper': 0, 'referee': 0})
        self.assertEqual(second[0].unique_tracks, first[0].unique_tracks)
        with first[3].open(encoding='utf-8') as file:
            first_id = json.loads(next(file))['tracks'][0]['track_id']
        with second[3].open(encoding='utf-8') as file:
            second_id = json.loads(next(file))['tracks'][0]['track_id']
        self.assertEqual(first_id, second_id)

    def test_cut_resets_team_confirmation_but_keeps_clip_prototypes(self):
        frames = []
        for _ in range(5):
            frame = np.zeros((120, 180, 3), dtype=np.uint8)
            frame[10:100, 10:42] = (10, 10, 220)
            frame[10:100, 80:112] = (220, 10, 10)
            frames.append(frame)
        self.write_video(frames)
        people_detections = [
            Detection((10., 10., 42., 100.), 0, .92),
            Detection((80., 10., 112., 100.), 0, .92),
        ]
        classifier = AutomaticTeamClassifier(ColorEncoder(), AutomaticTeamConfig(retry_interval=1))
        classifier.prototypes = np.eye(2, dtype=np.float32)
        classifier.sample_count = 16
        classifier.cluster_sizes = (8, 8)
        prototypes = classifier.prototypes
        with patch('pitchlens.tracking.is_hard_cut', side_effect=[False, True, False, False]):
            summary, _, csv_path, _ = self.process(
                SequenceDetector([people_detections] * 5), SequenceDetector([[]] * 5), 'cuts',
                team_snapshot=self.root,
                load_team_encoder=Mock(return_value=classifier.encoder),
                team_preparer=Mock(return_value=classifier),
            )
        self.assertEqual(summary.camera_cuts, 1)
        self.assertIs(classifier.prototypes, prototypes)
        with csv_path.open(newline='', encoding='utf-8') as file:
            rows = [row for row in csv.DictReader(file) if row['class_name'] == 'player']
        teams_by_frame = {
            frame: [row['team'] for row in rows if int(row['frame_index']) == frame]
            for frame in range(5)
        }
        self.assertEqual(teams_by_frame[0], ['', ''])
        self.assertEqual(set(teams_by_frame[1]), {'1', '2'})
        self.assertEqual(teams_by_frame[2], ['', ''])
        self.assertEqual(set(teams_by_frame[3]), {'1', '2'})
        self.assertEqual(set(teams_by_frame[4]), {'1', '2'})
        self.assertEqual(summary.unique_tracks['player'], 4)

    def test_shared_engine_rejects_invalid_confidence(self):
        self.write_video([np.zeros((120, 180, 3), dtype=np.uint8)])
        people = SequenceDetector([[]])
        ball = SequenceDetector([[]])
        with self.assertRaisesRegex(ValueError, 'ball_confidence'):
            self.process(people, ball, 'wrong-threshold', ball_confidence=1.1)


if __name__ == '__main__':
    unittest.main()
