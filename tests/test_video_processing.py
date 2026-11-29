"""Shared processing engine integration tests using generated short clips."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pitchlens.automatic_team import AutomaticTeamClassifier, AutomaticTeamConfig
from pitchlens.detector import Detection
from pitchlens.tracking import FrameTracks, Track, TrackingConfig
from pitchlens.video_annotation import VideoInfo, opencv_mp4_writer
from pitchlens.video_processing import CSV_FIELDS, _draw_tracks, _track_rows, process_video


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
        row = _track_rows(0, 0., tracked, [detector], tracker, [None], .25, .15, 'botsort')[0]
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

    def test_shared_engine_rejects_non_botsort_and_invalid_confidence(self):
        self.write_video([np.zeros((120, 180, 3), dtype=np.uint8)])
        people = SequenceDetector([[]])
        ball = SequenceDetector([[]])
        with self.assertRaisesRegex(ValueError, 'requires BoT-SORT'):
            self.process(people, ball, 'wrong-tracker', tracking_config=TrackingConfig(people_tracker='bytetrack'))
        with self.assertRaisesRegex(ValueError, 'ball_confidence'):
            self.process(people, ball, 'wrong-threshold', ball_confidence=1.1)


if __name__ == '__main__':
    unittest.main()
