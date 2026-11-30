"""Automatic team fitting and runner contracts without model weights."""

import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pitchlens import automatic_team, siglip_encoder
from pitchlens.automatic_team import (
    AutomaticTeamClassifier, AutomaticTeamConfig, fit_crops, player_crop, prepare_automatic_teams,
)
from pitchlens.detector import Detection
from pitchlens.tracking import FrameTracks, Track
from pitchlens.video_annotation import VideoInfo, opencv_mp4_writer
from pitchlens.video_processing import CSV_FIELDS
from scripts import track_video


class AutomaticTeamTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((120, 240, 3), dtype=np.uint8)
        self.player = Track((20., 15., 50., 86.), 0, 1, .9, True)

    def test_crop_filters_small_or_invalid_boxes_and_nonplayers(self):
        self.frame[:] = (20, 90, 170)
        crop = player_crop(self.frame, self.player.xyxy)
        self.assertEqual(crop.shape, (34, 22, 3))
        for box in ((0, 0, 15, 15), (-1, 12, 40, 65), (1, 50, 45, 40), (1, 2, 82, 42)):
            self.assertIsNone(player_crop(self.frame, box))
        people = [Detection(self.player.xyxy, 0, .8), Detection((70, 15, 100, 86), 1, .9),
                  Detection((110, 15, 140, 86), 2, .9), Detection((150, 15, 180, 86), 0, .3)]
        selected = fit_crops(self.frame, people, AutomaticTeamConfig())
        self.assertEqual(len(selected), 1)
        self.assertFalse(np.shares_memory(selected[0], self.frame))
        self.assertEqual(fit_crops(self.frame, people + [Detection(self.player.xyxy, 1, .9)], AutomaticTeamConfig()), [])

    def test_fit_uses_umap_then_two_clusters_in_siglip_space(self):
        vectors = np.array([[1., .1]] * 8 + [[.1, 1.]] * 8, np.float32)
        projected = np.column_stack([vectors, np.zeros(16)])
        reducer = Mock()
        reducer.return_value.fit_transform.return_value = projected
        kmeans = Mock()
        kmeans.return_value.fit_predict.return_value = np.array([0] * 8 + [1] * 8)
        classifier = AutomaticTeamClassifier(Mock(return_value=vectors))
        with patch.dict('sys.modules', {'umap': SimpleNamespace(UMAP=reducer),
                                        'sklearn.cluster': SimpleNamespace(KMeans=kmeans)}):
            classifier.fit([self.frame] * 16)
        self.assertEqual(reducer.call_args.kwargs['n_components'], 3)
        self.assertEqual(kmeans.call_args.kwargs['n_clusters'], 2)
        self.assertIs(kmeans.return_value.fit_predict.call_args.args[0], projected)
        self.assertEqual(classifier.cluster_sizes, (8, 8))
        self.assertEqual(classifier.prototypes.argmax(axis=1).tolist(), [0, 1])

    def test_ambiguous_tracks_retry_then_cache_and_cut_clears_only_track_evidence(self):
        encoder = Mock(side_effect=[[[1, 1]], [[1, 0]], [[1, 0]], [[0, 1]], [[0, 1]]])
        classifier = AutomaticTeamClassifier(encoder, AutomaticTeamConfig(retry_interval=2))
        classifier.prototypes = np.eye(2, dtype=np.float32)
        tracks = (self.player, replace(self.player, class_id=1), replace(self.player, class_id=2),
                  replace(self.player, track_id=2, confidence=.15))

        def update(index, segment=0, cut=False):
            return classifier.update(self.frame, FrameTracks(index, segment, cut, tracks, ()))

        self.assertEqual(update(0), [None] * 4)
        self.assertEqual(update(1), [None] * 4)
        self.assertEqual(update(2), [None] * 4)
        self.assertEqual(update(4), [1, None, None, None])
        self.assertEqual(update(5), [1, None, None, None])
        self.assertEqual(update(6, 1, True), [None] * 4)
        self.assertEqual(update(8, 1), [2, None, None, None])
        self.assertEqual(encoder.call_count, 5)
        np.testing.assert_array_equal(classifier.prototypes, np.eye(2))

    def test_insufficient_samples_and_missing_checkpoint_fail(self):
        encoder = Mock()
        with self.assertRaisesRegex(ValueError, 'at least 16 reliable player crops'):
            AutomaticTeamClassifier(encoder).fit([self.frame])
        encoder.assert_not_called()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(FileNotFoundError, 'Missing SigLIP snapshot'):
                prepare_automatic_teams(Path('input.mp4'), Mock(), Path(temp))

    def test_preloaded_encoder_is_reused_and_fit_failure_is_reported(self):
        encoder = Mock()
        detector = Mock()
        detector.detect.return_value = []
        with tempfile.TemporaryDirectory() as temp:
            snapshot = Path(temp)
            for name in ('config.json', 'preprocessor_config.json', 'model.safetensors'):
                (snapshot / name).touch()
            with (patch('pitchlens.automatic_team.cv2.VideoCapture') as capture,
                  patch('pitchlens.automatic_team.SiglipEncoder') as constructor,
                  patch('pitchlens.automatic_team.AutomaticTeamClassifier.fit', autospec=True) as fit):
                capture.return_value.get.return_value = 1
                capture.return_value.read.return_value = (True, self.frame)
                first = prepare_automatic_teams(Path('clip.mp4'), detector, snapshot,
                                                encoder=encoder, confidence=.60)
                second = prepare_automatic_teams(Path('clip.mp4'), detector, snapshot,
                                                 encoder=encoder, confidence=.60)
                self.assertIsNot(first, second)
                self.assertIs(first.encoder, encoder)
                self.assertIs(second.encoder, encoder)
                self.assertEqual(fit.call_count, 2)
                self.assertEqual([call.kwargs['confidence'] for call in detector.detect.call_args_list], [.60, .60])
                fit.side_effect = RuntimeError('UMAP failed')
                with self.assertRaisesRegex(RuntimeError, 'Cannot fit SigLIP/UMAP team clusters.*UMAP failed'):
                    prepare_automatic_teams(Path('clip.mp4'), detector, snapshot,
                                            encoder=encoder, confidence=.60)
                constructor.assert_not_called()

    def test_loader_uses_extracted_encoder_and_preserves_initialization_error(self):
        self.assertIs(automatic_team.SiglipEncoder, siglip_encoder.SiglipEncoder)
        self.assertIs(automatic_team.normalized, siglip_encoder.normalized)
        with tempfile.TemporaryDirectory() as temp:
            snapshot = Path(temp)
            for name in ('config.json', 'preprocessor_config.json', 'model.safetensors'):
                (snapshot / name).touch()
            with patch.object(automatic_team, 'SiglipEncoder') as constructor:
                encoder = automatic_team.load_automatic_team_encoder(snapshot, 'cpu')
                self.assertIs(encoder, constructor.return_value)
                constructor.assert_called_once_with(snapshot.resolve(), 'cpu', batch_size=8, mean_pool=True)

                error = ValueError('invalid model weights')
                constructor.side_effect = error
                with self.assertRaisesRegex(RuntimeError, 'Cannot initialize SigLIP.*invalid model weights') as raised:
                    automatic_team.load_automatic_team_encoder(snapshot, 'cpu')
                self.assertIs(raised.exception.__cause__, error)

    def test_default_confirmation_retains_prototypes_across_two_cuts(self):
        cfg = AutomaticTeamConfig()
        self.assertEqual((cfg.min_detection_confidence, cfg.min_similarity, cfg.min_margin,
                          cfg.min_observations, cfg.retry_interval), (.4, .65, .035, 2, 12))
        encoder = Mock(return_value=np.eye(2, dtype=np.float32))
        classifier = AutomaticTeamClassifier(encoder)
        classifier.prototypes = np.eye(2, dtype=np.float32)
        players = (self.player, replace(self.player, track_id=2, xyxy=(100., 15., 130., 86.)))
        for shot, start in enumerate((0, 20, 40)):
            for offset, expected in ((0, [None, None]), (11, [None, None]), (12, [1, 2]), (13, [1, 2])):
                frame = FrameTracks(start + offset, shot, bool(shot and offset == 0), players, ())
                self.assertEqual(classifier.update(self.frame, frame), expected)
        self.assertEqual(encoder.call_count, 6)
        np.testing.assert_array_equal(classifier.prototypes, np.eye(2))

    def test_shared_cli_initializes_automatic_teams_and_preserves_export_schema(self):
        encoder = Mock(return_value=[[1, 0], [0, 1], [1, 1]])
        classifier = AutomaticTeamClassifier(encoder, AutomaticTeamConfig(min_observations=1))
        classifier.prototypes = np.eye(2, dtype=np.float32)
        classifier.sample_count = 16
        classifier.cluster_sizes = (8, 8)
        people = Mock(device='cpu')
        people.detect.return_value = [
            Detection(self.player.xyxy, 0, .9), Detection((120., 15., 150., 86.), 0, .9),
            Detection((70., 15., 100., 86.), 0, .9),
        ]
        ball = Mock(device='cpu')
        ball.detect.return_value = [Detection((180., 20., 185., 25.), 3, .9)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            source, output, snapshot = root / 'input.mp4', root / 'test.mp4', root / 'siglip'
            with opencv_mp4_writer(source, VideoInfo(30., 240, 120, 1)) as writer:
                writer.write(self.frame)
            argv = ['track_video.py', '--input', str(source), '--output', str(output),
                    '--siglip-snapshot', str(snapshot), '--max-frames', '1']
            with (patch('sys.argv', argv),
                  patch.object(track_video, 'load_video_detectors', return_value=(people, ball)),
                  patch('pitchlens.video_processing.load_automatic_team_encoder', return_value=encoder) as load,
                  patch('pitchlens.video_processing.prepare_automatic_teams', return_value=classifier) as fit,
                  patch('builtins.print')):
                track_video.main()
            load.assert_called_once_with(snapshot, 'cpu')
            fit.assert_called_once_with(source, people, snapshot, 1, encoder=encoder, confidence=.1)
            encoder.assert_called_once()
            row = json.loads(output.with_suffix('.jsonl').read_text())
            summary = json.loads(output.with_suffix('.json').read_text())
            with output.with_suffix('.csv').open(newline='', encoding='utf-8') as file:
                records = csv.DictReader(file)
                self.assertEqual(tuple(records.fieldnames), CSV_FIELDS)
                self.assertEqual([record['team'] for record in records], ['1', '2', '', ''])
        self.assertEqual([track['team'] for track in row['tracks']], [1, 2, None, None])
        self.assertEqual({track['class_id'] for track in row['tracks']}, {0, 3})
        self.assertEqual(set(row), {'frame_index', 'segment', 'camera_cut', 'tracks',
                                    'ball_trajectory', 'ball_observation_ambiguous'})
        self.assertEqual([track['tracking_provenance'] for track in row['tracks']],
                         ['botsort_observed'] * 3 + ['custom_single_ball_tracker_observed'])
        self.assertEqual(summary['team'], {
            'configuration': {'method': 'siglip_umap_kmeans', 'siglip_snapshot': str(snapshot)},
            'outcome': {'status': 'completed', 'sample_count': 16, 'cluster_sizes': [8, 8], 'warning': None},
        })
