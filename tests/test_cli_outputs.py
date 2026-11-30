"""Exercise the tracking CLI's staging, validation and recovery without weights."""

from contextlib import nullcontext, redirect_stdout
import csv
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pitchlens.cli_outputs import OutputTransaction, RecoveryError, validate_outputs
from pitchlens.video_annotation import VideoInfo, opencv_mp4_writer, probe_video
from pitchlens.video_processing import CSV_FIELDS, IncompleteVideoError, process_video
from scripts import track_video


class InterruptedProcess(BaseException):
    """Stop test publication at a crash boundary without invoking rollback."""


class CliOutputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / 'input.mp4'
        self.video = self.root / 'output.mp4'
        self.outputs = tuple(self.video.with_suffix(suffix) for suffix in ('.mp4', '.csv', '.jsonl', '.json'))
        self.transaction = OutputTransaction(self.outputs)
        self.unrelated = self.root / 'keep.txt'
        self.unrelated.write_bytes(b'user file')
        self.args = ['track_video.py', '--input', str(self.source), '--output', str(self.video),
                     '--device', 'cpu', '--siglip-snapshot', str(self.root / 'missing-siglip')]
        self.write_video(self.source, 3)

    @staticmethod
    def write_video(path, frames):
        with opencv_mp4_writer(path, VideoInfo(10., 96, 64, frames)) as writer:
            for frame in range(frames):
                writer.write(np.full((64, 96, 3), frame * 10, dtype=np.uint8))

    def run_cli(self, *, load_error=None, no_analysis=False):
        detector = Mock(device='cpu')
        detector.detect.return_value = []
        with (patch.object(sys, 'argv', self.args),
              patch.object(track_video, 'load_video_detectors', return_value=(detector, detector),
                           side_effect=load_error) as load,
              patch('pitchlens.video_processing.logging.warning'),
              redirect_stdout(StringIO()) as stdout):
            try:
                track_video.main()
            finally:
                if no_analysis:
                    load.assert_not_called()
        return stdout.getvalue()

    def assert_clean(self, *, published=()):
        self.assertEqual(set(self.root.iterdir()), {self.source, self.unrelated, *published})
        self.assertEqual(self.unrelated.read_bytes(), b'user file')

    def test_success_stages_validates_and_publishes_with_final_summary_paths(self):
        def check_stage(staged, summary, final_outputs):
            self.assertTrue(all(path.is_file() for path in staged))
            self.assertEqual({path.parent for path in staged}, {staged[0].parent})
            self.assertEqual(staged[0].parent.parent, self.root)
            self.assertEqual(staged[0].stat().st_dev, self.root.stat().st_dev)
            self.assertFalse(any(path.exists() for path in self.outputs))
            validate_outputs(staged, summary, final_outputs)

        with (patch.object(track_video, 'validate_outputs', side_effect=check_stage) as validate,
              patch.object(track_video, 'process_video', wraps=process_video) as process):
            stdout = self.run_cli()
        validate.assert_called_once()
        process.assert_called_once()
        self.assert_clean(published=self.outputs)
        self.assertEqual(probe_video(self.video).frame_count, 3)
        with self.outputs[1].open(newline='', encoding='utf-8') as stream:
            self.assertEqual(list(csv.reader(stream)), [list(CSV_FIELDS)])
        rows = [json.loads(line) for line in self.outputs[2].read_text().splitlines()]
        self.assertEqual([row['frame_index'] for row in rows], [0, 1, 2])
        self.assertTrue(all(row['tracks'] == [] for row in rows))
        summary = json.loads(self.outputs[3].read_text())
        self.assertEqual(summary['outputs'], dict(zip(('video', 'csv', 'jsonl'), map(str, self.outputs[:3]))))
        self.assertEqual(summary['frames'], 3)
        self.assertEqual(json.loads(stdout[stdout.index('{'):]), summary)

    def test_existing_artifacts_prevent_processing_without_modification(self):
        for path in self.outputs:
            with self.subTest(artifact=path.suffix):
                path.write_bytes(b'pre-existing content')
                with self.assertRaisesRegex(FileExistsError, 'already exists'):
                    self.run_cli(no_analysis=True)
                self.assertEqual(path.read_bytes(), b'pre-existing content')
                self.assert_clean(published=(path,))
                path.unlink()

    def test_input_path_collision_is_rejected(self):
        before = self.source.read_bytes()
        self.args[4] = str(self.source)
        with self.assertRaisesRegex(ValueError, 'must not overwrite the input'):
            self.run_cli(no_analysis=True)
        self.assertEqual(self.source.read_bytes(), before)
        self.assert_clean()

    def test_model_load_failure_leaves_no_outputs(self):
        with self.assertRaisesRegex(RuntimeError, 'detector load failed'):
            self.run_cli(load_error=RuntimeError('detector load failed'))
        self.assert_clean()

    def test_processing_failure_and_keyboard_interrupt_clean_staged_artifacts(self):
        for error in (RuntimeError('processing failed'), KeyboardInterrupt()):
            with self.subTest(error=type(error)):
                def fail(_source, _people, _ball, writer, *, csv_path, jsonl_path, **_kwargs):
                    with writer(VideoInfo(10., 96, 64, 1)) as write:
                        write.write(np.zeros((64, 96, 3), np.uint8))
                    csv_path.write_text('partial CSV')
                    jsonl_path.write_text('partial JSONL')
                    raise error

                with (patch.object(track_video, 'process_video', side_effect=fail),
                      self.assertRaises(type(error)) as raised):
                    self.run_cli()
                self.assertIs(raised.exception, error)
                self.assert_clean()

    def test_summary_preparation_and_serialization_failures_clean_outputs(self):
        def fail_dump(_report, stream, **_kwargs):
            stream.write('{')
            raise TypeError('summary serialization failed')

        cases = (
            patch.object(track_video, 'asdict', side_effect=TypeError('summary preparation failed')),
            patch.object(track_video.json, 'dump', side_effect=fail_dump),
        )
        for failure in cases:
            with (self.subTest(failure=failure.attribute), failure,
                  patch.object(track_video, 'process_video', wraps=process_video) as process,
                  self.assertRaisesRegex(TypeError, 'summary .* failed')):
                self.run_cli()
            process.assert_called_once()
            self.assert_clean()

    def test_rejects_a_video_that_stops_decoding_despite_correct_metadata(self):
        frame = np.zeros((64, 96, 3), np.uint8)
        capture = Mock()
        capture.read.side_effect = [(True, frame), (True, frame), (False, None)]
        with (patch('pitchlens.cli_outputs.open_video',
                    return_value=nullcontext((capture, VideoInfo(10., 96, 64, 3)))),
              self.assertRaisesRegex(ValueError, 'decoded 2 frames, expected 3')):
            self.run_cli()
        self.assertEqual(capture.read.call_count, 3)
        self.assert_clean()

    def test_incomplete_source_leaves_no_published_or_staged_artifacts(self):
        capture = Mock()
        frame = np.zeros((64, 96, 3), np.uint8)
        capture.get.side_effect = [0., 100.]
        capture.set.return_value = True
        capture.read.side_effect = [(True, frame), (False, None), (True, frame.copy())]
        with (patch('pitchlens.video_processing.open_video',
                    return_value=nullcontext((capture, VideoInfo(10., 96, 64, 3)))),
              patch('pitchlens.video_processing._declared_frame_count', return_value=(None, False)),
              self.assertRaisesRegex(IncompleteVideoError, 'a later source frame could still be decoded')):
            self.run_cli()
        self.assert_clean()

    def test_intentional_cli_limit_is_in_published_summary(self):
        self.args.extend(('--max-frames', '1'))
        self.run_cli()
        report = json.loads(self.outputs[3].read_text(encoding='utf-8'))
        self.assertEqual((report['frames'], report['completion_status']), (1, 'frame_limited'))
        self.assert_clean(published=self.outputs)

    def test_rejects_invalid_artifacts_before_publication(self):
        csv_header = ','.join(CSV_FIELDS) + '\n'
        csv_row = ','.join(['3'] + [''] * (len(CSV_FIELDS) - 1)) + '\n'
        cases = (
            ('empty MP4', 0, b'', 'Missing or empty staged artifact'),
            ('invalid MP4', 0, b'invalid video', 'Cannot open video'),
            ('CSV header', 1, b'wrong,header\n', 'CSV header'),
            ('CSV width', 1, (csv_header + '0,extra\n').encode(), 'CSV row'),
            ('CSV quotes', 1, (csv_header + '"unfinished').encode(), 'unexpected end'),
            ('CSV index', 1, (csv_header + csv_row).encode(), 'CSV frame index out of range'),
            ('JSONL syntax', 2, b'{broken', 'Expecting property name'),
            ('JSONL structure', 2, b'{"frame_index": 0}\n', 'Invalid staged JSONL record'),
            ('JSON summary', 3, b'{broken', 'Expecting property name'),
            ('summary count', 3, b'{"frames": 4}', 'summary frame count'),
            ('summary paths', 3, b'{"frames": 3, "outputs": {}}', 'final output paths'),
        )
        for label, index, content, message in cases:
            with self.subTest(case=label):
                def corrupt(staged, summary, final_outputs):
                    staged[index].write_bytes(content)
                    validate_outputs(staged, summary, final_outputs)

                with (patch.object(track_video, 'validate_outputs', side_effect=corrupt),
                      patch.object(OutputTransaction, 'publish') as publish,
                      self.assertRaisesRegex((ValueError, csv.Error), message)):
                    self.run_cli()
                publish.assert_not_called()
                self.assert_clean()

    def test_checks_decoded_frame_count_and_sequential_jsonl(self):
        def wrong_frame_count(staged, summary, final_outputs):
            validate_outputs(staged, replace(summary, frames=4), final_outputs)

        def wrong_jsonl_index(staged, summary, final_outputs):
            path = staged[2]
            lines = path.read_text().splitlines()
            path.write_text('\n'.join((lines[0], lines[2], lines[1])) + '\n')
            validate_outputs(staged, summary, final_outputs)

        def missing_jsonl_record(staged, summary, final_outputs):
            path = staged[2]
            path.write_text('\n'.join(path.read_text().splitlines()[:-1]) + '\n')
            validate_outputs(staged, summary, final_outputs)

        for corrupt, message in ((wrong_frame_count, 'decoded 3 frames, expected 4'),
                                 (wrong_jsonl_index, 'JSONL record for frame 1'),
                                 (missing_jsonl_record, 'JSONL has 2 records')):
            with (self.subTest(validation=corrupt.__name__),
                  patch.object(track_video, 'validate_outputs', side_effect=corrupt),
                  self.assertRaisesRegex(ValueError, message)):
                self.run_cli()
            self.assert_clean()

    def test_publication_failures_roll_back_owned_outputs(self):
        original = OutputTransaction._link
        for count, error in ((0, OSError('link failed')), (1, OSError('link failed')),
                             (3, OSError('link failed')), (2, KeyboardInterrupt())):
            with self.subTest(published=count, error=type(error)):
                fail_at = self.outputs[count]

                def fail(transaction, source, destination):
                    if destination == fail_at:
                        self.assertTrue(all(path.is_file() for path in self.outputs[:count]))
                        raise error
                    return original(transaction, source, destination)

                with (patch.object(OutputTransaction, '_link', fail),
                      self.assertRaises(type(error)) as raised):
                    self.run_cli()
                self.assertIs(raised.exception, error)
                self.assert_clean()

    def test_unsupported_hard_links_leave_no_outputs(self):
        with (patch('pitchlens.cli_outputs.os.link', side_effect=OSError('hard links unsupported')),
              self.assertRaisesRegex(OSError, 'hard links unsupported')):
            self.run_cli()
        self.assert_clean()

    def test_late_collision_preserves_unrelated_file_and_rolls_back(self):
        original = OutputTransaction._link
        occupied = self.outputs[2]

        def collide(transaction, source, destination):
            if destination == occupied:
                destination.write_bytes(source.read_bytes())  # Same checksum, different file.
            return original(transaction, source, destination)

        with (patch.object(OutputTransaction, '_link', collide),
              self.assertRaises(FileExistsError)):
            self.run_cli()
        self.assertEqual(len(occupied.read_text().splitlines()), 3)
        self.assert_clean(published=(occupied,))

    def crash_after_link(self, destination):
        original = OutputTransaction._link

        def crash(transaction, source, target):
            original(transaction, source, target)
            if target == destination:
                raise InterruptedProcess()

        with patch.object(OutputTransaction, '_link', crash), self.assertRaises(InterruptedProcess):
            self.run_cli()
        return json.loads(self.transaction.manifest.read_text())

    def test_subprocess_exit_after_first_artifact_recovers_on_next_cli_invocation(self):
        child = """
import os
import sys
from unittest.mock import Mock, patch
from pitchlens.cli_outputs import OutputTransaction
from scripts import track_video

target = sys.argv[1]
sys.argv = sys.argv[2:]
original = OutputTransaction._link

def stop_after_video(transaction, source, destination):
    original(transaction, source, destination)
    if str(destination) == target:
        os._exit(86)

detector = Mock(device='cpu')
detector.detect.return_value = []
with (patch.object(track_video, 'load_video_detectors', return_value=(detector, detector)),
      patch.object(OutputTransaction, '_link', stop_after_video)):
    track_video.main()
"""
        result = subprocess.run(
            [sys.executable, '-B', '-c', child, str(self.video), *self.args],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 86, result.stderr)
        self.assertTrue(self.video.is_file())
        self.assertFalse(any(path.exists() for path in self.outputs[1:]))
        manifest = json.loads(self.transaction.manifest.read_text())
        self.assertEqual(len(manifest['artifacts']), 4)
        for artifact, final in zip(manifest['artifacts'], self.outputs, strict=True):
            staged = Path(artifact['staged'])
            self.assertEqual(Path(artifact['final']), final)
            self.assertEqual(staged.parent.name, manifest['transaction'])
            self.assertEqual(artifact['size'], staged.stat().st_size)
            self.assertEqual(artifact['sha256'], hashlib.sha256(staged.read_bytes()).hexdigest())
        video_identity = self.video.stat().st_ino
        self.assertTrue(self.video.samefile(manifest['artifacts'][0]['staged']))

        stdout = self.run_cli(no_analysis=True)
        self.assertEqual(json.loads(stdout)['frames'], 3)
        self.assertEqual(self.video.stat().st_ino, video_identity)
        self.assert_clean(published=self.outputs)

    def test_ready_manifest_with_no_published_artifacts_can_resume(self):
        self.crash_after_link(self.transaction.manifest)
        self.assertFalse(any(path.exists() for path in self.outputs))
        self.assertEqual(json.loads(self.run_cli(no_analysis=True))['frames'], 3)
        self.assert_clean(published=self.outputs)

    def test_cleanup_failure_recovers_after_stage_has_been_removed(self):
        original = OutputTransaction._remove_stage

        def stop_cleanup(transaction, stage, identity):
            original(transaction, stage, identity)
            raise OSError('cleanup interrupted')

        with (patch.object(OutputTransaction, '_remove_stage', autospec=True, side_effect=stop_cleanup),
              self.assertRaisesRegex(OSError, 'cleanup interrupted')):
            self.run_cli()
        self.assertTrue(self.transaction.manifest.is_file())
        self.assertFalse(list(self.root.glob('.pitchlens-stage-*')))
        contents = [path.read_bytes() for path in self.outputs]
        self.assertEqual(json.loads(self.run_cli(no_analysis=True))['frames'], 3)
        self.assertEqual([path.read_bytes() for path in self.outputs], contents)
        self.assert_clean(published=self.outputs)

    def test_recovery_preserves_conflicting_destination_even_with_same_bytes(self):
        manifest = self.crash_after_link(self.video)
        occupied = self.outputs[2]
        content = Path(manifest['artifacts'][2]['staged']).read_bytes()
        occupied.write_bytes(content)
        with self.assertRaisesRegex(RecoveryError, 'Cannot recover .*occupied'):
            self.run_cli(no_analysis=True)
        self.assertEqual(occupied.read_bytes(), content)
        self.assertTrue(self.video.is_file())
        self.assertTrue(self.transaction.manifest.is_file())
        self.assertFalse(self.outputs[1].exists())
        self.assertFalse(self.outputs[3].exists())

    def test_recovery_rejects_a_modified_published_artifact_and_keeps_state(self):
        self.crash_after_link(self.video)
        with self.video.open('ab') as stream:
            stream.write(b'changed')
        before = {path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        with self.assertRaisesRegex(RecoveryError, 'Cannot recover .*changed'):
            self.run_cli(no_analysis=True)
        self.assertEqual({path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}, before)

    def test_recovery_rejects_a_manifest_pointing_outside_its_staging_set(self):
        manifest = self.crash_after_link(self.transaction.manifest)
        manifest['artifacts'][0]['staged'] = str(self.unrelated)
        self.transaction.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(RecoveryError, 'Transaction paths do not match'):
            self.run_cli(no_analysis=True)
        self.assertTrue(self.transaction.manifest.is_file())
        self.assertEqual(self.unrelated.read_bytes(), b'user file')
        self.assertFalse(any(path.exists() for path in self.outputs))

    def test_stale_prepublication_directory_is_ignored(self):
        with self.assertRaises(InterruptedProcess), self.transaction.staging() as staged:
            staged[0].write_bytes(b'incomplete')
            raise InterruptedProcess()
        stdout = self.run_cli()
        self.assertEqual(json.loads(stdout[stdout.index('{'):])['frames'], 3)
        self.assertEqual(staged[0].read_bytes(), b'incomplete')
        self.assertEqual(list(self.root.glob('.pitchlens-stage-*')), [staged[0].parent])
        self.assertFalse(self.transaction.manifest.exists())

    def test_cleanup_leaves_a_replaced_staging_directory_alone(self):
        def replace_stage(_source, _people, _ball, _writer, *, csv_path, **_kwargs):
            stage = csv_path.parent
            stage.rename(self.root / 'moved-stage')
            stage.mkdir()
            csv_path.write_bytes(b'user file using a staging name')
            raise RuntimeError('processing failed')

        with (patch.object(track_video, 'process_video', side_effect=replace_stage),
              self.assertRaisesRegex(RuntimeError, 'processing failed') as raised):
            self.run_cli()
        self.assertIn('Staging directory was replaced', '\n'.join(raised.exception.__notes__))
        stage, = self.root.glob('.pitchlens-stage-*')
        self.assertEqual((stage / 'detections.csv').read_bytes(), b'user file using a staging name')
        self.assertFalse(any(path.exists() for path in self.outputs))
