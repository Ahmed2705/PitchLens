import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from pitchlens.pass_detection import PassConfig, PassDetector
from pitchlens.possession import PossessionAnalytics


def player(x=50., track_id=1, team='A', cls=0, observed=True):
    return {'class_id': cls, 'track_id': track_id, 'team': team, 'observed': observed,
            'xyxy': [x - 5, 30., x + 5, 70.]}


def ball(x, y=70., observed=True):
    return {'class_id': 3, 'track_id': None, 'observed': observed, 'xyxy': [x - 2, y - 2, x + 2, y + 2]}


def confirmed(track, segment=0):
    return {'state': 'confirmed', 'owner': {'segment': segment, 'class_id': track['class_id'],
                                            'track_id': track['track_id'], 'team': track['team']}}


def endpoint_possession(tracks, sample, segment):
    """Mark centered, observed contacts as confirmed in the synthetic fixtures."""
    if sample is None or not sample['observed']:
        return None
    center = (sum(sample['xyxy'][::2]) / 2, sum(sample['xyxy'][1::2]) / 2)
    for track in tracks:
        box = track['xyxy']
        if (track['class_id'] in (0, 1) and track['observed']
                and center == ((box[0] + box[2]) / 2, box[3])):
            return confirmed(track, segment)
    return None


class PossessionBackedPassRegressionTests(unittest.TestCase):
    def setUp(self):
        self.passes = PassDetector(20, ('A', 'B'), PassConfig(contact_based=False))
        self.players = [player(), player(150., 2)]

    def sequence(self, balls, *, start=0, players=None, segment=0, report_possession=True):
        group = self.players if players is None else players
        return [self.passes.update(
            start + index, segment, False, [*group, *([sample] if sample else [])],
            possession=endpoint_possession(group, sample, segment) if report_possession else None,
        ) for index, sample in enumerate(balls)]

    def standard(self):
        return [ball(x) for x in (50., 50., 76., 98., 121., 150., 150.)]

    def test_same_team_pass_and_statistics_without_pitch(self):
        outputs = self.sequence(self.standard())
        self.assertTrue(all(not frame['events'] for frame in outputs[:-1]))
        event, = outputs[-1]['events']
        self.assertEqual(event['classification'], 'likely_successful_pass')
        self.assertEqual(event['outcome'], 'completed_pass')
        self.assertTrue(event['evidence']['source_possession_confirmed'])
        self.assertTrue(event['evidence']['receiver_possession_confirmed'])
        self.assertEqual((event['source']['track_id'], event['receiver']['track_id']), (1, 2))
        self.assertEqual((event['release_frame'], event['reception_frame'], event['confirmation_frame']), (2, 5, 6))
        self.assertEqual(event['observed_travel_samples'], 3)
        self.assertAlmostEqual(event['duration_seconds'], .15)
        self.assertAlmostEqual(event['max_observation_gap_seconds'], .05)
        self.assertEqual([sample['frame_index'] for sample in event['evidence']['observed_trajectory']], [1, 2, 3, 4, 5])
        self.assertEqual(event['evidence']['reception_contact_distance'], 0.)
        report = json.loads(json.dumps(self.passes.finish(), allow_nan=False))
        self.assertEqual(report['events'], [event])
        self.assertEqual(report['teams'][0]['detected_passes'], 1)
        self.assertEqual(report['teams'][0]['completed_passes'], 1)
        self.assertEqual(report['tracks'][0]['completed_passes'], 1)
        self.assertEqual(report['tracks'][0]['detected_passes'], 1)
        self.assertEqual(report['tracks'][1]['received_passes'], 1)
        self.assertEqual(report['observed_ball_coverage_pct'], 100.)

    def test_opponent_turnover_and_unknown_team(self):
        for other, expected in (('B', 'possible_turnover'), (None, 'unclassified_transfer')):
            with self.subTest(team=other):
                self.setUp()
                self.players[1]['team'] = other
                event, = self.sequence(self.standard())[-1]['events']
                self.assertEqual(event['classification'], expected)
                self.assertEqual(event['receiver']['team'], other)
                stats = self.passes.finish()
                self.assertEqual(stats['likely_successful_passes'], 0)
                self.assertEqual(stats['tracks'][0][f'{expected}s_from'], 1)
                if other == 'B':
                    self.assertEqual(event['outcome'], 'interception')
                    self.assertEqual(stats['teams'][1]['possible_turnovers_to'], 1)
                    self.assertEqual(stats['teams'][1]['interceptions'], 1)

    def test_inconsistent_team_on_supported_contact_is_unclassified(self):
        for index, sample in enumerate(self.standard()):
            first_team = 'B' if index == 1 else 'A'
            players = [player(team=first_team), self.players[1]]
            result = self.passes.update(index, 0, False, [*players, sample],
                                        possession=endpoint_possession(players, sample, 0))
        event, = result['events']
        self.assertEqual(event['classification'], 'unclassified_transfer')
        self.assertIsNone(event['source']['team'])

    def test_goalkeeper_eligible_and_referee_excluded(self):
        self.players[0]['class_id'] = 1
        event, = self.sequence(self.standard())[-1]['events']
        self.assertEqual(event['source']['class_id'], 1)
        self.setUp()
        self.players[0]['class_id'] = 2
        self.assertFalse(any(frame['events'] for frame in self.sequence(self.standard())))

    def test_no_transfer_during_possession_dribble_or_camera_pan(self):
        for frame in range(15):
            offset = 8. * frame
            tracks = [player(50 + offset), player(150 + offset, 2), ball(50 + offset)]
            result = self.passes.update(frame, 0, False, tracks, possession=confirmed(tracks[0]))
            self.assertFalse(result['events'])
        self.assertEqual(self.passes.finish()['rejected_candidates'], 0)
        self.setUp()
        # The player moves away from a stationary image point and another arrives.
        for index, source_x in enumerate((50, 50, 75, 85, 100, 120, 130)):
            receiver_x = 150 if index < 5 else 50
            players = [player(source_x), player(receiver_x, 2)]
            result = self.sequence([ball(50.)], start=index, players=players)[0]
            self.assertFalse(result['events'])
        self.assertEqual(self.passes.finish()['rejection_reasons'], {'insufficient_travel': 1})

    def test_unsupported_ambiguous_or_predicted_source_cannot_launch(self):
        samples = self.standard()
        for source, first in (
            (self.players, [ball(50., observed=False)] * 2),
            ([*self.players, player(52., 3, 'B')], samples[:2]),
            ([player(observed=False), self.players[1]], samples[:2]),
            ([self.players[1]], samples[:2]),
        ):
            with self.subTest(source=source, first=first):
                self.setUp()
                self.sequence(first, players=source)
                outputs = self.sequence(samples[2:], start=2)
                self.assertFalse(any(frame['events'] for frame in outputs))

    def test_confirmed_possession_can_corroborate_but_not_override_ambiguity(self):
        possession = {'state': 'confirmed', 'owner': {'segment': 0, 'class_id': 0, 'track_id': 1}}
        self.passes.update(0, 0, False, [*self.players, ball(50.)], possession=possession)
        result = self.sequence([ball(x) for x in (76., 98., 121., 150., 150.)], start=1)[-1]
        self.assertEqual(len(result['events']), 1)
        self.setUp()
        self.passes.update(0, 0, False, [*self.players, player(52., 3), ball(50.)], possession=possession)
        result = self.sequence([ball(x) for x in (76., 98., 121., 150., 150.)], start=1)[-1]
        self.assertFalse(result['events'])

    def test_ambiguous_or_fleeting_receiver_never_confirms(self):
        for tracks in ([*self.players, player(151., 3)], self.players):
            with self.subTest(tracks=tracks):
                self.setUp()
                self.sequence(self.standard()[:5])
                run = self.sequence([ball(150.), None], start=5, players=tracks)
                self.assertFalse(any(frame['events'] for frame in run))
                self.assertEqual(self.passes.finish()['completed_passes'], 0)

    def test_same_player_recontact_and_direct_nearest_switch_do_not_count(self):
        outputs = self.sequence([ball(x) for x in (50., 50., 76., 98., 50., 50.)])
        self.assertEqual(outputs[4]['rejection_reason'], 'source_recontact')
        self.assertFalse(any(frame['events'] for frame in outputs))
        self.setUp()
        outputs = self.sequence([ball(x) for x in (50., 50., 150., 150.)])
        self.assertFalse(any(frame['events'] for frame in outputs))

    def test_insufficient_travel_and_too_few_intermediate_samples(self):
        close = [player(), player(72., 2)]
        samples = [ball(50.), ball(50.), ball(60., 100.), ball(62., 112.), ball(60., 120.), ball(72.)]
        self.assertEqual(self.sequence(samples, players=close)[-1]['rejection_reason'], 'insufficient_travel')
        self.passes = PassDetector(10, ('A', 'B'), PassConfig(contact_based=False))
        result = self.sequence([ball(x) for x in (50., 50., 80., 150.)])[-1]
        self.assertEqual(result['rejection_reason'], 'insufficient_travel_samples')

    def test_short_gap_needs_observed_travel_on_both_sides(self):
        samples = [ball(50.), ball(50.), ball(76.), ball(95., observed=False), ball(102.),
                   ball(121.), ball(150.), ball(150.)]
        event, = self.sequence(samples)[-1]['events']
        self.assertTrue(event['evidence']['bridged_missing_ball'])
        self.assertEqual(event['observed_travel_samples'], 3)
        self.assertAlmostEqual(event['max_observation_gap_seconds'], .10)
        self.assertNotIn(3, [p['frame_index'] for p in event['evidence']['observed_trajectory']])
        self.setUp()
        samples = [ball(50.), ball(50.), ball(76.), None, ball(121.), ball(150.)]
        self.assertEqual(self.sequence(samples)[-1]['rejection_reason'], 'insufficient_travel')
        self.setUp()
        samples = [ball(50.), ball(50.), ball(76.), ball(98.), None, ball(150.)]
        self.assertEqual(self.sequence(samples)[-1]['rejection_reason'], 'observation_gap_at_reception')

    def test_excessive_gap_and_expired_flight_are_counted_once(self):
        self.sequence([ball(50.), ball(50.), ball(76.), *([None] * 6), ball(121.), ball(150.), ball(150.)])
        self.assertEqual(self.passes.finish()['rejection_reasons'], {'observation_gap': 1})
        self.passes = PassDetector(20, ('A', 'B'), PassConfig(contact_based=False, max_transfer_seconds=.25))
        self.sequence([ball(50.), ball(50.), *([ball(100.)] * 8), ball(150.), ball(150.)])
        self.assertEqual(self.passes.finish()['rejection_reasons'], {'transfer_timeout': 1})
        self.setUp()
        self.sequence(self.standard()[:4])
        self.assertEqual(self.passes.finish()['rejection_reasons'], {'clip_end': 1})
        self.assertEqual(self.passes.finish()['rejection_reasons'], {'clip_end': 1})

    def test_cuts_cancel_and_reused_ids_stay_separate(self):
        self.sequence(self.standard()[:4])
        cut = self.passes.update(4, 1, True, [*self.players, ball(121.)])
        self.assertEqual(cut['rejection_reason'], 'camera_cut')
        self.assertFalse(self.sequence(self.standard()[5:], start=5, segment=1)[-1]['events'])
        self.sequence(self.standard(), start=7, segment=1)
        self.sequence(self.standard(), start=14, segment=2)
        report = self.passes.finish()
        self.assertEqual([e['segment'] for e in report['events']], [1, 2])
        self.assertEqual([t['segment'] for t in report['tracks']], [1, 1, 2, 2])

    def test_consecutive_transfers_and_duplicate_prevention(self):
        self.players.append(player(250., 3))
        self.sequence(self.standard())
        second = self.sequence([ball(x) for x in (176., 198., 221., 250., 250., 250., 250.)], start=7)
        event, = second[4]['events']
        self.assertEqual(event['event_id'], 2)
        self.assertEqual((event['source']['track_id'], event['receiver']['track_id']), (2, 3))
        self.assertFalse(any(frame['events'] for frame in second[5:]))

    def test_actual_timestamps_and_frame_rates(self):
        for fps in (12, 24, 60):
            with self.subTest(fps=fps):
                self.passes = PassDetector(fps, ('A', 'B'), PassConfig(contact_based=False))
                locations = [50. if t < .12 else 74. + (t - .12) * 250 if t < .32 else 150.
                             for t in (index / fps for index in range(fps))]
                self.sequence([ball(x) for x in locations])
                self.assertEqual(self.passes.finish()['likely_successful_passes'], 1)
        self.setUp()
        for index, (sample, stamp) in enumerate(zip(self.standard(), (7., 7.06, 7.10, 7.19, 7.23, 7.28, 7.36))):
            output = self.passes.update(index, 0, False, [*self.players, sample], timestamp_seconds=stamp,
                                        possession=endpoint_possession(self.players, sample, 0))
        event, = output['events']
        self.assertAlmostEqual(event['release_timestamp_seconds'], 7.10)
        self.assertAlmostEqual(event['reception_timestamp_seconds'], 7.28)
        self.assertAlmostEqual(event['duration_seconds'], .18)

    def test_invalid_inputs_and_tracking_discontinuity(self):
        for override in ({'max_normalized_contact_distance': math.nan}, {'min_contact_margin': .6},
                         {'min_transfer_seconds': 5.}, {'min_travel_samples': 1}):
            with self.assertRaises(ValueError):
                PassConfig(**override)
        with self.assertRaises(ValueError):
            PassDetector(0, ('A', 'B'))
        self.sequence(self.standard()[:4])
        output = self.passes.update(4, 0, False, [*self.players, ball(121.)], timestamp_seconds=math.nan)
        self.assertEqual(output['rejection_reason'], 'invalid_timing')
        self.setUp()
        self.sequence(self.standard()[:4])
        self.assertEqual(self.sequence([ball(math.inf)], start=4)[0]['rejection_reason'], 'invalid_ball')
        self.setUp()
        self.sequence(self.standard()[:4])
        result = self.sequence([ball(121.), ball(150.), ball(150.)], start=4, players=self.players[1:])
        self.assertEqual(result[1]['rejection_reason'], 'source_track_lost')
        self.assertFalse(any(frame['events'] for frame in result))

    def test_observed_ambiguity_flag_rejects_and_running_possession_is_preserved(self):
        possession = PossessionAnalytics(20, ('A', 'B'))
        control = PossessionAnalytics(20, ('A', 'B'))
        for index, sample in enumerate(self.standard()):
            tracks = [*self.players, sample]
            ambiguous = index == 4
            if index == 0:
                for frame in range(3):
                    held = possession.update(frame, 0, False, tracks)
                    control.update(frame, 0, False, tracks)
                self.passes.update(2, 0, False, tracks, possession=held)
            frame = index + 3
            shared = possession.update(frame, 0, False, tracks, ambiguous_ball=ambiguous)
            result = self.passes.update(frame, 0, False, tracks, ambiguous_ball=ambiguous, possession=shared)
            self.assertEqual(shared, control.update(frame, 0, False, tracks, ambiguous_ball=ambiguous))
            if ambiguous:
                self.assertEqual(result['rejection_reason'], 'ambiguous_ball')
        report = self.passes.finish()
        self.assertEqual(report['detected_transfers'], 0)
        self.assertEqual(report['observed_ball_frames'], 8)
        self.assertEqual(report['usable_ball_frames'], 7)

    def test_missing_possession_does_not_infer_either_endpoint(self):
        self.assertFalse(any(frame['events'] for frame in self.sequence(self.standard(), report_possession=False)))
        self.assertEqual(self.passes.finish()['detected_transfers'], 0)
        self.setUp()
        self.sequence(self.standard()[:5])
        self.assertFalse(any(frame['events'] for frame in self.sequence(
            self.standard()[5:], start=5, report_possession=False)))
        self.assertEqual(self.passes.finish()['completed_passes'], 0)

    def test_observed_flight_without_receiver_is_unclassified_at_timeout(self):
        self.passes = PassDetector(20, ('A', 'B'), PassConfig(contact_based=False, max_transfer_seconds=.3))
        self.players = [player()]
        run = self.sequence([ball(x) for x in (50., 50., 76., 98., 121., 145., 165., 180., 195., 210., 225.)])
        event, = [event for frame in run for event in frame['events']]
        self.assertEqual(event['outcome'], 'unclassified_transfer')
        self.assertIsNone(event['receiver'])
        self.assertIsNone(event['reception_frame'])
        self.assertIsNone(event['duration_seconds'])
        self.assertEqual(event['evidence']['unclassified_reason'], 'receiver_unconfirmed')
        self.assertEqual(self.passes.finish()['completed_passes'], 0)

    def test_short_source_track_gap_cannot_rename_source(self):
        self.sequence(self.standard()[:3])
        self.sequence([ball(98.)], start=3, players=[self.players[1]])
        values = self.sequence([ball(110.), ball(130.), ball(150.), ball(150.)], start=4)
        event, = values[-1]['events']
        self.assertEqual(event['source']['track_id'], 1)
        self.assertTrue(event['evidence']['bridged_missing_source'])
        self.assertNotIn(3, [point['frame_index'] for point in event['evidence']['observed_trajectory']])

        self.setUp()
        self.sequence(self.standard()[:3])
        results = self.sequence(self.standard()[3:], start=3, players=[player(track_id=3), self.players[1]])
        self.assertEqual(results[2]['rejection_reason'], 'source_track_lost')
        self.assertFalse(any(frame['events'] for frame in results))

    def test_receiver_track_change_during_contact_cancels_flight(self):
        self.sequence(self.standard()[:6])
        results = self.sequence([ball(150.)] * 3, start=6, players=[self.players[0], player(150., 3)])
        self.assertEqual(results[0]['rejection_reason'], 'receiver_identity_changed')
        self.assertFalse(any(frame['events'] for frame in results))

    def test_unconfirmed_player_near_travel_cannot_steal_reception(self):
        self.players.append(player(98., 3, 'B'))
        self.sequence(self.standard()[:2])
        values = self.sequence(self.standard()[2:5], start=2, report_possession=False)
        self.assertFalse(any(frame['events'] for frame in values))
        event, = self.sequence(self.standard()[5:], start=5)[-1]['events']
        self.assertEqual(event['receiver']['track_id'], 2)

    def test_source_can_leave_after_observed_distinct_reception(self):
        self.sequence(self.standard()[:6])
        event, = self.sequence(self.standard()[6:], start=6, players=self.players[1:])[-1]['events']
        self.assertEqual(event['source']['track_id'], 1)
        self.assertTrue(event['evidence']['source_left_after_reception'])

    def test_runner_exports_pass_without_pitch_and_clears_overlay(self):
        import cv2
        import numpy as np
        from pitchlens.detector import Detection
        from scripts import track_video

        path = [50., 50., 50., 76., 98., 121., 150., 150., 150., 150.]
        locations = path + path + [150.] * 30
        capture = Mock()
        capture.get.side_effect = {cv2.CAP_PROP_FPS: 20., cv2.CAP_PROP_FRAME_WIDTH: 320.,
                                   cv2.CAP_PROP_FRAME_HEIGHT: 180., cv2.CAP_PROP_POS_MSEC: 0.}.__getitem__
        capture.read.side_effect = [(True, np.full((180, 320, 3), 20 if i < len(path) else 220, dtype=np.uint8))
                                    for i in range(len(locations))] + [(False, None)]
        detector = Mock(device='cpu', image_size=960)
        current = []

        def detect(_frame):
            index = len(current)
            current.append(index)
            items = [*self.players, ball(locations[index])]
            return [Detection(tuple(item['xyxy']), item['class_id'], .95) for item in items]

        detector.detect.side_effect = detect
        team_classifier = Mock(config=track_video.TeamConfig())
        team_classifier.update.side_effect = lambda _, tracked: [1 if t.class_id == 0 else None for t in tracked.tracks]
        shown = []
        draw = track_video.draw_pass_event

        def capture_overlay(frame, event, teams):
            shown.append((current[-1], event['event_id']))
            draw(frame, event, teams)

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'transfers.mp4'
            args = ['track_video.py', '--legacy-analytics', '--input', 'fixture.mp4', '--output', str(output),
                    '--weights', 'fixture.pt', '--team-mode', 'color']
            with (patch.object(sys, 'argv', args), patch.object(cv2, 'VideoCapture', return_value=capture),
                  patch.object(cv2, 'VideoWriter', return_value=Mock()),
                  patch.object(track_video, 'Detector', return_value=detector),
                  patch.object(track_video, 'TeamClassifier', return_value=team_classifier),
                  patch.object(track_video, 'draw_pass_event', side_effect=capture_overlay), patch('builtins.print')):
                track_video.main()
            rows = [json.loads(line) for line in output.with_suffix('.jsonl').read_text().splitlines()]
            summary = json.loads(output.with_suffix('.json').read_text())
        self.assertNotIn('pitch', summary)
        self.assertTrue(rows[10]['camera_cut'])
        events = [event for row in rows for event in row['passes']['events']]
        self.assertEqual(events, summary['passes']['events'])
        self.assertEqual([(e['segment'], e['confirmation_frame']) for e in events], [(0, 7), (1, 17)])
        self.assertTrue(all(e['evidence']['receiver_contact_signal'] == 'relative_control' for e in events))
        self.assertEqual([(frame, event) for frame, event in shown if event == 1], [(7, 1), (8, 1), (9, 1)])
        self.assertEqual([(frame, event) for frame, event in shown if event == 2],
                         [(i, 2) for i in range(17, 42)])


class ContactBasedPassTests(unittest.TestCase):
    def replay(self, path, *, players=None, cuts=(), possessions=None, scale=None):
        detector = PassDetector(20, ('A', 'B'))
        for index, xy in enumerate(path):
            group = players(index) if players else [player(), player(150., 2)]
            observed = xy is not None and len(xy) == 2
            ball_track = ball(*xy[:2], observed=observed) if xy is not None else None
            pitch_ball = None
            if scale is not None:
                for item in group:
                    x1, _, x2, y2 = item['xyxy']
                    item['pitch'] = {'status': 'valid', 'xy_m': [scale((x1 + x2) / 2, index), y2 / 50]}
                if observed:
                    pitch_ball = {'status': 'valid', 'xy_m': [scale(xy[0], index), xy[1] / 50]}
            detector.update(index, int(any(i <= index for i in cuts)), index in cuts,
                            [*group, *([ball_track] if ball_track else [])],
                            possession=possessions(index, group) if possessions else None, pitch_ball=pitch_ball)
        return detector.finish()

    @staticmethod
    def normal():
        return [(x, 70.) for x in (50., 50., 76., 100., 122., 150., 150., 150.)]

    def test_spatial_and_temporal_contacts_replace_possession_requirement(self):
        event, = self.replay(self.normal())['events']
        self.assertEqual(event['outcome'], 'completed_pass')
        self.assertEqual(event['evidence']['source_contact_signal'], 'relative_control')
        self.assertEqual(event['evidence']['receiver_contact_signal'], 'relative_control')
        self.assertFalse(event['evidence']['source_possession_confirmed'])
        self.assertFalse(event['evidence']['receiver_possession_confirmed'])
        self.assertEqual((event['source']['track_id'], event['receiver']['track_id']), (1, 2))

    def test_opponent_control_and_unknown_team(self):
        for team, outcome in [('B', 'interception'), (None, 'unclassified_transfer')]:
            with self.subTest(outcome=outcome):
                result = self.replay(self.normal(), players=lambda _: [player(), player(150., 2, team)])
                event, = result['events']
                self.assertEqual(event['outcome'], outcome)
                self.assertEqual(result['completed_passes'], 0)

    def test_dribbling_and_straight_flyby(self):
        dribble = [(50. + i * 6, 70.) for i in range(12)]
        self.assertEqual(self.replay(dribble, players=lambda i: [player(50. + i * 6), player(160., 2)])['events'], [])
        flyby = [(x, 70.) for x in (50., 50., 76., 100., 123., 140., 151., 166., 189., 215.)]
        self.assertEqual(self.replay(flyby)['events'], [])

    def test_internal_ball_gap_recovery_is_separate_from_observations(self):
        path = [(x, 70.) for x in (50., 50., 76., 98., 122., 135., 150., 150.)]
        path[3] = (260., 70., 'tracker_prediction')
        event, = self.replay(path)['events']
        evidence = event['evidence']
        self.assertNotIn(3, [point['frame_index'] for point in evidence['observed_trajectory']])
        recovered, = evidence['estimated_trajectory']
        self.assertEqual(recovered['frame_index'], 3)
        self.assertEqual(recovered['provenance'], 'interpolated')
        self.assertAlmostEqual(recovered['xy_px'][0], 99.)
        self.assertAlmostEqual(recovered['gap_fraction_of_limit'], .5)
        self.assertEqual(self.replay([*path[:3], *([None] * 5), *path[4:]])['events'], [])
        self.assertEqual(self.replay([None, None, *path[2:]])['events'], [])
        self.assertEqual(self.replay([*path[:6], (150., 70., 'prediction'), (150., 70.)])['events'], [])

    def test_recovery_does_not_bridge_implausible_jump_or_cut(self):
        path = [(50., 70.), (50., 70.), (76., 70.), None, (300., 70.), (150., 70.), (150., 70.)]
        result = self.replay(path)
        self.assertEqual(result['events'], [])
        self.assertEqual(result['rejection_reasons'], {'discontinuous_ball_gap': 1})
        self.assertEqual(self.replay(self.normal(), cuts=(4,))['events'], [])

    def test_rekeyed_receiver_and_source_are_never_aliased(self):
        result = self.replay(self.normal(), players=lambda i: [player(), player(150., 2 if i < 6 else 3)])
        self.assertEqual(result['events'], [])
        self.assertEqual(result['rejection_reasons'], {'receiver_identity_changed': 1})
        result = self.replay(self.normal(), players=lambda i: [player(track_id=1 if i < 4 else 3), player(150., 2)])
        self.assertEqual(result['events'], [])
        self.assertEqual(result['rejection_reasons'], {'source_track_lost': 1})

    def test_image_relative_motion_handles_camera_pan(self):
        shifted = [(x + i * 8, y) for i, (x, y) in enumerate(self.normal())]
        sent = self.replay(shifted, players=lambda i: [player(50. + i * 8), player(150. + i * 8, 2)])
        self.assertEqual(sent['completed_passes'], 1)
        staying = [(50. + i * 8, 70.) for i in range(15)]
        self.assertEqual(self.replay(staying, players=lambda i: [player(50. + i * 8), player(150. + i * 8, 2)])['events'], [])

    def test_valid_pitch_transform_can_resolve_pan_cancelling_image_travel(self):
        offsets = [0, 0, -26, -50, -72, -100, -100, -100]
        world_path = self.normal()
        path = [(world_x + pan, y) for (world_x, y), pan in zip(world_path, offsets)]
        # Lift image coordinates so fast panning does not clip the passer.
        path = [(x + 120, y) for x, y in path]
        players = lambda i: [player(170. + offsets[i]), player(270. + offsets[i], 2)]
        self.assertEqual(self.replay(path, players=players)['completed_passes'], 0)
        run = self.replay(path, players=players, scale=lambda x, i: (x - offsets[i]) / 45.)
        event, = run['events']
        self.assertEqual(event['evidence']['source_contact_space'], 'pitch')
        self.assertEqual(event['evidence']['reception_contact_space'], 'pitch')
        self.assertEqual(event['evidence']['travel_coordinate_space'], 'pitch')

    def test_one_touch_can_connect_two_passes_but_deflection_cannot(self):
        path = [(50., 70.), (50., 70.), (76., 70.), (100., 70.), (122., 70.), (150., 70.),
                (150., 98.), (150., 125.), (150., 145.), (150., 170.), (150., 170.)]
        third = player(150., 3)
        third['xyxy'] = [145., 130., 155., 170.]
        result = self.replay(path, players=lambda _: [player(), player(150., 2), third])
        first, second = result['events']
        self.assertEqual(first['evidence']['receiver_contact_signal'], 'one_touch')
        self.assertAlmostEqual(first['evidence']['reception_turn_degrees'], 90.)
        self.assertEqual((first['source']['track_id'], first['receiver']['track_id']), (1, 2))
        self.assertEqual((second['source']['track_id'], second['receiver']['track_id']), (2, 3))
        opponent = self.replay(path, players=lambda _: [player(), player(150., 2, 'B'), third])
        self.assertEqual(opponent['events'], [])
        self.assertEqual(opponent['rejection_reasons'], {'possible_deflection': 1})
        rebound = [*path[:6], (127., 70.), (101., 70.), (76., 70.), (50., 70.), (50., 70.)]
        self.assertEqual(self.replay(rebound)['rejection_reasons'], {'possible_deflection': 1})
