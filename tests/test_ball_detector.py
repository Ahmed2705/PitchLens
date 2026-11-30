"""Ball checkpoint and tracking-runner contracts without pretrained weights."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from pitchlens import video_annotation
from pitchlens.ball_detector import (
    BallDetector, BallDetectorConfig, combine_detections, video_detection_settings,
)
from pitchlens.detector import CLASS_NAMES, Detection, Detector
from pitchlens.tracking import Tracker
from pitchlens.video_annotation import VideoInfo, opencv_mp4_writer, probe_video
from scripts import annotate_video, track_video


class BallDetectorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'ball.pt'
        self.path.touch()
        self.model = Mock(task='detect', names={0: 'ball'})
        patcher = patch('pitchlens.detector.YOLO', return_value=self.model)
        self.loader = patcher.start()
        self.addCleanup(patcher.stop)

    def test_checkpoint_class_remap_and_original_frame_coordinates(self):
        class Boxes:
            xyxy = torch.tensor([[-5., 12., 130., 55.], [1., 1., 5., 5.]])
            cls = torch.tensor([0., 0.])
            conf = torch.tensor([.75, .125])

            def __len__(self):
                return 2

        self.model.predict.return_value = [SimpleNamespace(boxes=Boxes())]
        model = BallDetector(self.path, BallDetectorConfig(image_size=1280), device='cpu')
        result = model.detect(np.zeros((60, 100, 3), dtype=np.uint8))
        self.assertEqual(result, [Detection((0., 12., 100., 55.), 3, .75)])
        self.assertEqual(self.model.predict.call_args.kwargs['imgsz'], 1280)
        self.assertEqual(self.model.predict.call_args.kwargs['conf'], .15)
        self.model.predict.return_value = [SimpleNamespace(boxes=None)]
        self.assertEqual(model.detect(np.zeros((60, 100, 3), dtype=np.uint8)), [])

    def test_invalid_inference_configuration(self):
        for overrides in ({'confidence': -1}, {'confidence': True}, {'confidence': float('nan')},
                          {'image_size': 961}, {'image_size': 960.0}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                BallDetectorConfig(**overrides)

    def test_missing_and_incompatible_checkpoints_fail_clearly(self):
        config = BallDetectorConfig()
        with self.assertRaisesRegex(FileNotFoundError, 'Dedicated ball checkpoint not found'):
            BallDetector(self.path.with_name('missing.pt'), config, device='cpu')
        self.loader.assert_not_called()
        self.model.task = 'segment'
        with self.assertRaisesRegex(RuntimeError, 'one-class detection model'):
            BallDetector(self.path, config, device='cpu')
        self.model.task, self.model.names = 'detect', {0: 'player'}
        with self.assertRaisesRegex(RuntimeError, 'one-class detection model'):
            BallDetector(self.path, config, device='cpu')
        self.loader.side_effect = OSError('invalid checkpoint archive')
        with self.assertRaisesRegex(RuntimeError, 'invalid checkpoint archive'):
            BallDetector(self.path, config, device='cpu')

    def test_combining_preserves_people_and_drops_general_ball_even_if_dedicated_is_empty(self):
        general = [Detection((1., 2., 3., 4.), cls, .75) for cls in (0, 3, 2, 1)]
        dedicated = [Detection((x, 10., x + 4., 14.), 3, .875) for x in (10., 20.)]
        people = [general[0], *general[2:]]
        for count in (0, 1, 2):
            with self.subTest(count=count):
                self.assertEqual(combine_detections(general, dedicated[:count]), people + dedicated[:count])


class BallTrackingRunnerTests(unittest.TestCase):
    def test_production_defaults(self):
        defaults = video_detection_settings()
        self.assertTrue(defaults.people_weights.as_posix().endswith('/detection-candidate-v2-640/weights/best.pt'))
        self.assertEqual((defaults.people_image_size, defaults.people_confidence), (640, .25))
        self.assertEqual(defaults.ball_weights, defaults.storage_root / 'models/pretrained/yolo-sn-ball-opt.pt')
        self.assertEqual((defaults.ball_config.image_size, defaults.ball_config.confidence), (960, .15))

    def test_custom_people_weights_keep_production_inference_settings(self):
        defaults = video_detection_settings()
        custom = video_detection_settings(weights=Path('custom.pt'))
        self.assertEqual(custom.people_weights, Path('custom.pt').resolve())
        self.assertEqual((custom.people_image_size, custom.people_confidence), (640, .25))
        self.assertEqual((custom.ball_weights, custom.ball_config), (defaults.ball_weights, defaults.ball_config))

    def test_storage_root_and_independent_inference_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            relocated = video_detection_settings(storage_root=root)
            self.assertEqual(relocated.storage_root, root)
            self.assertEqual(relocated.people_weights, video_detection_settings().people_weights)
            self.assertEqual(relocated.ball_weights, root / 'models/pretrained/yolo-sn-ball-opt.pt')
            config = root / 'ball.json'
            config.write_text('{"confidence": 0.20}', encoding='utf-8')
            self.assertEqual(video_detection_settings(ball_config=config).ball_config,
                             BallDetectorConfig(image_size=960, confidence=.20))
            config.write_text('{"image_size": 1280, "confidence": 0.20}', encoding='utf-8')
            custom = video_detection_settings(
                storage_root=root, people_image_size=704, people_confidence=.3,
                ball_weights=root / 'custom-ball.pt', ball_config=config,
            )
            self.assertEqual(custom.people_weights, relocated.people_weights)
            self.assertEqual(custom.ball_weights, root / 'custom-ball.pt')
            self.assertEqual((custom.people_image_size, custom.people_confidence), (704, .3))
            self.assertEqual((custom.ball_config.image_size, custom.ball_config.confidence), (1280, .2))

    def test_invalid_inference_overrides_are_rejected(self):
        for options in ({'people_image_size': 641}, {'people_confidence': 1.1}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'Invalid people detector settings'):
                video_detection_settings(**options)
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'ball.json'
            for data in ([], {'image_size': 961}, {'confidence': 1.1}, {'unknown': 1}):
                config.write_text(json.dumps(data), encoding='utf-8')
                with self.subTest(data=data), self.assertRaisesRegex(ValueError, 'Invalid dedicated ball configuration'):
                    video_detection_settings(ball_config=config)

    def test_dual_inference_feeds_botsort_recovery_and_only_dedicated_ball(self):
        class Boxes:
            def __init__(self, classes, scores):
                self.cls = torch.tensor(classes)
                self.conf = torch.tensor(scores)
                self.xyxy = torch.tensor([[10. + 20*i, 10., 20. + 20*i, 30.] for i in range(len(classes))])

            def __len__(self):
                return len(self.cls)

        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        people = Mock(task='detect', names=dict(enumerate(CLASS_NAMES)))
        people.predict.side_effect = [
            [SimpleNamespace(boxes=Boxes([0, 1, 2, 3], [.9, .8, .7, .99]))],
            [SimpleNamespace(boxes=Boxes([0], [.19]))],
            [],
        ]
        ball = Mock(task='detect', names={0: 'ball'})
        ball.predict.side_effect = [[SimpleNamespace(boxes=Boxes([0], [.8]))],
                                    [SimpleNamespace(boxes=Boxes([0], [.2]))], []]
        with tempfile.TemporaryDirectory() as tmp, patch('pitchlens.detector.YOLO', side_effect=[people, ball]) as loader:
            path = Path(tmp) / 'local.pt'
            path.touch()
            person_detector = Detector(path, image_size=640, confidence=.25, candidate_confidence=.1,
                                       people_only=True, device='cpu')
            ball_detector = BallDetector(path, BallDetectorConfig(), device='cpu')
            tracker = Tracker(30.)
            first, second, empty = [combine_detections(person_detector.detect(frame), ball_detector.detect(frame))
                                    for _ in range(3)]
            self.assertEqual(loader.call_count, 2)
        self.assertEqual([item.class_id for item in first], [0, 1, 2, 3])
        self.assertEqual(first[-1].xyxy, (10., 10., 20., 30.))
        self.assertEqual([item.class_id for item in second], [0, 3])
        self.assertEqual(empty, [])
        first_tracks = tracker.update(frame, first).tracks
        second_tracks = tracker.update(frame, second).tracks
        self.assertEqual([item.class_id for item in first_tracks], [0, 1, 2, 3])
        self.assertEqual([item.class_id for item in second_tracks], [0, 3])
        self.assertEqual(first_tracks[0].track_id, second_tracks[0].track_id)
        self.assertLess(second_tracks[0].confidence, person_detector.confidence)
        self.assertFalse(second_tracks[-1].observed)
        people_args, ball_args = people.predict.call_args.kwargs, ball.predict.call_args.kwargs
        self.assertEqual((people_args['imgsz'], people_args['conf'], people_args['classes']), (640, .1, [0, 1, 2]))
        self.assertEqual((ball_args['imgsz'], ball_args['conf']), (960, .15))


class AnnotationResourceTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.source = Path(temporary) / 'source.mp4'
        self.source.touch()
        self.output = self.source.with_name('annotated.mp4')
        self.info = VideoInfo(10., 96, 64, 1)
        properties = {cv2.CAP_PROP_FPS: self.info.fps, cv2.CAP_PROP_FRAME_WIDTH: self.info.width,
                      cv2.CAP_PROP_FRAME_HEIGHT: self.info.height, cv2.CAP_PROP_FRAME_COUNT: self.info.frame_count}
        self.capture = Mock(get=Mock(side_effect=properties.__getitem__), isOpened=Mock(return_value=True))
        self.writer = Mock(isOpened=Mock(return_value=True))
        self.enterContext(patch.object(video_annotation.cv2, 'VideoCapture', return_value=self.capture))
        self.enterContext(patch.object(video_annotation.cv2, 'VideoWriter', return_value=self.writer))

    def test_callback_sees_drawn_frame_and_releases_resources_on_error(self):
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        self.capture.read.return_value = (True, frame)
        people = [Detection((2., 2., 20., 58.), 0, .9)]
        ball = [Detection((45., 38., 51., 44.), 3, .8)]

        def on_frame(index, timestamp, detections, annotated, info):
            self.assertEqual((index, timestamp, detections, info), (0, 0., people + ball, self.info))
            self.assertIs(annotated, frame)
            self.writer.write.assert_called_once_with(frame)
            np.testing.assert_array_equal(annotated[2, 2], (0, 220, 255))
            raise RuntimeError('callback failed')

        with self.assertRaisesRegex(RuntimeError, 'callback failed'):
            video_annotation.annotate_video(self.source, Mock(return_value=people), Mock(return_value=ball),
                                            lambda info: opencv_mp4_writer(self.output, info), on_frame=on_frame)
        self.capture.release.assert_called_once_with()
        self.writer.release.assert_called_once_with()

    def test_empty_video_and_failed_opens_release_resources(self):
        detect = Mock()
        for reader_ok, writer_ok, error in (
            (True, True, 'No frames decoded'),
            (False, True, 'Cannot open video'),
            (True, False, 'Cannot open MP4 writer'),
        ):
            with self.subTest(error=error):
                self.capture.reset_mock()
                self.writer.reset_mock()
                self.capture.isOpened.return_value = reader_ok
                self.writer.isOpened.return_value = writer_ok
                self.capture.read.return_value = (False, None)
                with self.assertRaisesRegex(ValueError, error):
                    video_annotation.annotate_video(self.source, detect, detect,
                                                    lambda info: opencv_mp4_writer(self.output, info))
                self.capture.release.assert_called_once_with()
                self.assertEqual(self.writer.release.call_count, int(reader_ok))
                self.writer.write.assert_not_called()
        detect.assert_not_called()


class AnnotationCliTests(unittest.TestCase):
    def setup_annotation_run(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        source = root / 'input.mp4'
        output = root / 'output.mp4'
        with opencv_mp4_writer(source, VideoInfo(10., 96, 64, 1)) as writer:
            writer.write(np.zeros((64, 96, 3), dtype=np.uint8))
        self.enterContext(patch('sys.argv', ['annotate_video.py', '--input', str(source), '--output', str(output)]))
        model = Mock(device='cpu', image_size=640, confidence=.25)
        model.detect.return_value = []
        loader = self.enterContext(patch.object(annotate_video, 'load_video_detectors', return_value=(model, model)))
        return source, (output, output.with_suffix('.jpg'), output.with_suffix('.json')), loader

    def test_all_existing_outputs_are_protected_before_loading_detectors(self):
        source, outputs, load = self.setup_annotation_run()
        for occupied in [(path,) for path in outputs] + [outputs]:
            with self.subTest(occupied=occupied):
                for path in occupied:
                    path.write_bytes(b'keep')
                with self.assertRaises(FileExistsError):
                    annotate_video.main()
                self.assertEqual(set(source.parent.iterdir()), {source, *occupied})
                for path in occupied:
                    self.assertEqual(path.read_bytes(), b'keep')
                    path.unlink()
        load.assert_not_called()

    def test_failed_contact_sheet_and_failed_summary_leave_no_artifacts(self):
        source, _, _ = self.setup_annotation_run()
        with (patch.object(cv2, 'imwrite', return_value=False),
              self.assertRaisesRegex(OSError, 'Cannot write contact sheet')):
            annotate_video.main()
        self.assertEqual(set(source.parent.iterdir()), {source})
        with (patch.object(Path, 'write_text', side_effect=OSError('summary disk error')),
              self.assertRaisesRegex(OSError, 'summary disk error')):
            annotate_video.main()
        self.assertEqual(set(source.parent.iterdir()), {source})

    def test_late_annotation_collision_rolls_back_only_owned_outputs(self):
        source, outputs, _ = self.setup_annotation_run()
        original_link = annotate_video.OutputTransaction._link

        def collide(transaction, staged, destination):
            if destination == outputs[1]:
                destination.write_bytes(b'late JPEG')
            original_link(transaction, staged, destination)

        with (patch.object(annotate_video.OutputTransaction, '_link', autospec=True, side_effect=collide),
              self.assertRaises(FileExistsError)):
            annotate_video.main()
        self.assertEqual(set(source.parent.iterdir()), {source, outputs[1]})
        self.assertEqual(outputs[1].read_bytes(), b'late JPEG')

    def test_annotates_video_with_production_defaults_and_independent_weights_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = root / 'input.mp4'
            with opencv_mp4_writer(source, VideoInfo(10., 96, 64, 1)) as writer:
                writer.write(np.zeros((64, 96, 3), dtype=np.uint8))
            for weights in (None, root / 'custom.pt'):
                with self.subTest(weights=weights):
                    output = root / ('custom.mp4' if weights else 'production.mp4')
                    argv = ['annotate_video.py', '--input', str(source), '--output', str(output),
                            '--storage-root', str(root), '--device', 'cpu']
                    if weights:
                        argv.extend(('--weights', str(weights)))
                    expected_people = weights or video_detection_settings().people_weights
                    expected_ball = root / 'models/pretrained/yolo-sn-ball-opt.pt'
                    people = Mock(device='cpu', image_size=640, confidence=.25)
                    people.detect.return_value = [
                        Detection((2., 2., 20., 58.), 0, .9),
                        Detection((24., 2., 42., 58.), 1, .85),
                        Detection((68., 2., 86., 58.), 2, .8),
                    ]
                    ball = Mock(device='cpu')
                    ball.detect.return_value = [Detection((45., 38., 51., 44.), 3, .8)]
                    with (patch('sys.argv', argv),
                          patch('pitchlens.video_annotation.Detector', return_value=people) as load_people,
                          patch('pitchlens.video_annotation.BallDetector', return_value=ball) as load_ball,
                          patch.object(video_annotation.cv2, 'putText', wraps=cv2.putText) as labels,
                          redirect_stdout(StringIO())):
                        annotate_video.main()
                    load_people.assert_called_once_with(expected_people, image_size=640, confidence=.25,
                                                        candidate_confidence=None, device='cpu', people_only=True,
                                                        require_safe_loading=True)
                    load_ball.assert_called_once_with(expected_ball, BallDetectorConfig(), device='cpu',
                                                      require_safe_loading=True)
                    self.assertEqual(probe_video(output).frame_count, 1)
                    self.assertEqual([call.args[1] for call in labels.call_args_list],
                                     ['player 0.90', 'goalkeeper 0.85', 'referee 0.80', 'ball 0.80'])
                    sheet = cv2.imread(str(output.with_suffix('.jpg')))
                    self.assertIsNotNone(sheet)
                    self.assertEqual(sheet.shape, (360, 640, 3))
                    report = json.loads(output.with_suffix('.json').read_text(encoding='utf-8'))
                    self.assertEqual(report['detector_profile'], 'final')
                    self.assertEqual(report['weights'], str(expected_people))
                    self.assertEqual(report['dedicated_ball'], {
                        'weights': str(expected_ball), 'image_size': 960, 'confidence': .15,
                    })
                    self.assertEqual(report['detections'], {'player': 1, 'goalkeeper': 1, 'referee': 1, 'ball': 1})
                    self.assertEqual(report['frames_with_ball_detection'], 1)

    def test_annotation_rejects_removed_profiles_and_invalid_settings(self):
        argv = ['annotate_video.py', '--input', 'input.mp4', '--output', 'unused-output.mp4']
        for options, message in (
            (('--detector-profile', 'legacy'), 'unrecognized arguments: --detector-profile legacy'),
            (('--detector-profile', 'gsr'), 'unrecognized arguments: --detector-profile gsr'),
            (('--people-image-size', '641'), 'Invalid people detector settings'),
        ):
            with (self.subTest(options=options), patch('sys.argv', [*argv, *options]),
                  patch.object(annotate_video, 'load_video_detectors') as load,
                  redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as raised):
                annotate_video.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(message, error.getvalue())
            load.assert_not_called()


class SharedCliTests(unittest.TestCase):
    def test_default_cli_writes_shared_tracking_artifacts(self):
        class StubDetector:
            device = 'cpu'
            image_size = 640

            def __init__(self, detections):
                self.detections = detections
                self.thresholds = []

            def detect(self, _frame, *, confidence):
                self.thresholds.append(confidence)
                return self.detections

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'input.mp4'
            output = root / 'shared.mp4'
            with opencv_mp4_writer(source, VideoInfo(10., 96, 64, 2)) as writer:
                for intensity in (20, 40):
                    writer.write(np.full((64, 96, 3), intensity, dtype=np.uint8))
            people = StubDetector([
                Detection((2., 2., 20., 58.), 0, .9),
                Detection((34., 2., 52., 58.), 1, .9),
                Detection((68., 2., 86., 58.), 2, .9),
            ])
            ball = StubDetector([Detection((45., 38., 51., 44.), 3, .8)])
            args = ['track_video.py', '--input', str(Path('~') / source.name), '--output', str(output),
                    '--siglip-snapshot', str(root / 'missing-siglip'), '--device', 'cpu']
            with (patch.dict(os.environ, {'HOME': str(root), 'USERPROFILE': str(root)}),
                  patch('sys.argv', args),
                  patch.object(track_video, 'load_video_detectors', return_value=(people, ball)) as load,
                  redirect_stdout(StringIO()), self.assertLogs(level='WARNING')):
                track_video.main()

            self.assertTrue(output.is_file())
            self.assertEqual(probe_video(output).frame_count, 2)
            self.assertEqual(people.thresholds, [.1, .1])
            self.assertEqual(ball.thresholds, [.15, .15])
            load.assert_called_once()
            self.assertEqual(load.call_args.args[0], video_detection_settings())
            self.assertEqual(load.call_args.kwargs['candidate_confidence'], .1)
            summary = json.loads(output.with_suffix('.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['frames'], 2)
            self.assertEqual(summary['detection']['profile'], 'final')
            self.assertEqual(summary['input'], str(source.resolve()))
            self.assertEqual(summary['team'], {
                'configuration': {
                    'method': 'siglip_umap_kmeans',
                    'siglip_snapshot': str((root / 'missing-siglip').resolve()),
                },
                'outcome': {
                    'status': 'setup_failed',
                    'sample_count': 0,
                    'cluster_sizes': [],
                    'warning': summary['team_warning'],
                },
            })
            self.assertEqual(summary['people_tracker'], {
                'backend': 'BOTSORT', 'gmc_method': 'sparseOptFlow', 'with_reid': False,
            })
            self.assertEqual(summary['tracking_config']['people_tracker'], 'botsort')
            self.assertTrue(output.with_suffix('.csv').is_file())
            self.assertTrue(output.with_suffix('.jsonl').is_file())

    def test_shared_cli_rejects_bad_input_and_frame_limit_before_output_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            valid_source = root / 'input.mp4'
            with opencv_mp4_writer(valid_source, VideoInfo(10., 96, 64, 2)) as writer:
                for intensity in (20, 40):
                    writer.write(np.full((64, 96, 3), intensity, dtype=np.uint8))

            cases = (
                (root / 'missing.mp4', None, 'missing-input.mp4'),
                (valid_source, '0', 'zero-frames.mp4'),
            )
            for input_path, max_frames, output_name in cases:
                with self.subTest(input=input_path.name, max_frames=max_frames):
                    output = root / output_name
                    args = ['track_video.py', '--input', str(input_path), '--output', str(output)]
                    if max_frames is not None:
                        args.extend(('--max-frames', max_frames))
                    with (patch('sys.argv', args),
                          patch.object(track_video, 'load_video_detectors') as load,
                          redirect_stderr(StringIO()), self.assertRaises(SystemExit) as raised):
                        track_video.main()
                    self.assertEqual(raised.exception.code, 2)
                    self.assertFalse(output.exists())
                    load.assert_not_called()

    def test_cli_rejects_removed_options_before_loading_detectors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'result.mp4'
            base_args = ['track_video.py', '--input', str(root / 'input.mp4'), '--output', str(output)]
            for options in (('--legacy-analytics',), ('--people-tracker', 'bytetrack'), ('--team-mode', 'color'),
                            ('--detector-profile', 'gsr')):
                with (self.subTest(option=options[0]), patch('sys.argv', [*base_args, *options]),
                      patch.object(track_video, 'load_video_detectors') as load,
                      redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as raised):
                    track_video.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(f'unrecognized arguments: {options[0]}', error.getvalue())
                load.assert_not_called()
                self.assertFalse(output.exists())
