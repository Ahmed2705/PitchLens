"""Validate and recover the four artifacts published by the tracking CLI."""

from contextlib import contextmanager
import csv
from dataclasses import dataclass, asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

from pitchlens.detector import CLASS_NAMES
from pitchlens.tracking import FrameTracks, Track
from pitchlens.video_annotation import open_video
from pitchlens.video_processing import CSV_FIELDS, ProcessingSummary


ARTIFACT_NAMES = ('video.mp4', 'detections.csv', 'tracks.jsonl', 'summary.json')
FRAME_FIELDS = frozenset(FrameTracks.__dataclass_fields__)
TRACK_FIELDS = frozenset(Track.__dataclass_fields__) | {'team', 'tracking_provenance'}


class RecoveryError(RuntimeError):
    """Publication state cannot safely be completed or cleaned up."""


def _entry(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _is_regular(entry: os.stat_result | None) -> bool:
    return (entry is not None and stat.S_ISREG(entry.st_mode)
            and not getattr(entry, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _identity(entry: os.stat_result) -> tuple[int, int]:
    if not entry.st_ino:
        raise OSError('The output filesystem does not provide stable file identities')
    return entry.st_dev, entry.st_ino


def _stage_exists(stage: Path, identity: tuple[int, int]) -> bool:
    entry = _entry(stage)
    if entry is None:
        return False
    if (not stat.S_ISDIR(entry.st_mode)
            or getattr(entry, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or _identity(entry) != identity):
        raise RecoveryError(f'Staging directory was replaced: {stage}')
    return True


def _read_json(path: Path) -> dict:
    with path.open(encoding='utf-8') as stream:
        value = json.load(stream, parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object in {path.name}')
    return value


def _invalid_constant(value: str):
    raise ValueError(f'Invalid JSON constant {value}')


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _valid_track(track) -> bool:
    if not isinstance(track, dict) or track.keys() != TRACK_FIELDS:
        return False
    return (
        isinstance(track['xyxy'], list) and len(track['xyxy']) == 4 and all(map(_number, track['xyxy']))
        and type(track['class_id']) is int and track['class_id'] in range(len(CLASS_NAMES))
        and (track['track_id'] is None or type(track['track_id']) is int)
        and (track['confidence'] is None or (_number(track['confidence']) and 0 <= track['confidence'] <= 1))
        and type(track['observed']) is bool
        and (track['team'] is None or (type(track['team']) is int and track['team'] in (1, 2)))
        and isinstance(track['tracking_provenance'], str)
    )


def validate_outputs(paths: tuple[Path, ...], summary: ProcessingSummary, final_outputs: dict[str, str]) -> None:
    """Read the complete output set before any artifact becomes visible."""
    video, detections, tracks, report = paths
    for path in paths:
        entry = _entry(path)
        if not _is_regular(entry) or not entry.st_size:
            raise ValueError(f'Missing or empty staged artifact: {path.name}')

    with open_video(video) as (capture, info):
        dimensions = (summary.source.height, summary.source.width)
        if (info.height, info.width) != dimensions:
            raise ValueError('Staged MP4 dimensions do not match the source')
        frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.shape[:2] != dimensions:
                raise ValueError('Staged MP4 contains an invalid video frame')
            frames += 1
        if frames < 1 or frames != summary.frames:
            raise ValueError(f'Staged MP4 decoded {frames} frames, expected {summary.frames}')

    with detections.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != CSV_FIELDS:
            raise ValueError('Invalid staged CSV header')
        for row in reader:
            if len(row) != len(CSV_FIELDS) or not row[0].isascii() or not row[0].isdigit():
                raise ValueError(f'Invalid staged CSV row ending at line {reader.line_num}')
            if int(row[0]) >= summary.frames:
                raise ValueError(f'Staged CSV frame index out of range at line {reader.line_num}')

    with tracks.open(encoding='utf-8') as stream:
        count = 0
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line, parse_constant=_invalid_constant)
            if (not isinstance(record, dict) or record.keys() != FRAME_FIELDS
                    or type(record['frame_index']) is not int or record['frame_index'] != count
                    or type(record['segment']) is not int or record['segment'] < 0
                    or type(record['camera_cut']) is not bool
                    or type(record['ball_observation_ambiguous']) is not bool
                    or not isinstance(record['tracks'], list)
                    or not all(map(_valid_track, record['tracks']))
                    or not isinstance(record['ball_trajectory'], list)
                    or not all(isinstance(point, list) and len(point) == 3
                               and _number(point[0]) and _number(point[1]) and type(point[2]) is bool
                               for point in record['ball_trajectory'])):
                raise ValueError(f'Invalid staged JSONL record for frame {count}')
            count += 1
        if count != summary.frames:
            raise ValueError(f'Staged JSONL has {count} records, expected {summary.frames}')

    payload = _read_json(report)
    if type(payload.get('frames')) is not int or payload['frames'] != summary.frames:
        raise ValueError('Staged summary frame count does not match processing')
    if payload.get('outputs') != final_outputs:
        raise ValueError('Staged summary does not record the final output paths')


def _path_key(path: Path) -> str:
    return os.path.normcase(str(path))


@contextmanager
def _publication_lock(directory: Path):
    """Serialize short publication and recovery steps across CLI processes."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.ReleaseMutex.argtypes = kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        name = 'Global\\PitchLens-' + hashlib.sha256(_path_key(directory).encode()).hexdigest()
        handle = kernel.CreateMutexW(None, False, name)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            result = kernel.WaitForSingleObject(handle, 0)
            if result == 0x102:  # WAIT_TIMEOUT
                raise RecoveryError(f'Another PitchLens process is publishing in {directory}')
            if result not in (0, 0x80):  # WAIT_OBJECT_0 or WAIT_ABANDONED
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                yield
            finally:
                kernel.ReleaseMutex(handle)
        finally:
            kernel.CloseHandle(handle)
    else:
        import fcntl

        fd = os.open(directory, os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RecoveryError(f'Another PitchLens process is publishing in {directory}') from exc
            yield
        finally:
            os.close(fd)


def _sync_directory(path: Path) -> None:
    if os.name == 'posix':
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@dataclass(frozen=True)
class _Fingerprint:
    device: int
    inode: int
    size: int
    sha256: str

    @classmethod
    def read(cls, path: Path, *, flush: bool = False):
        entry = _entry(path)
        if not _is_regular(entry):
            raise RecoveryError(f'Expected a regular file: {path}')
        with path.open('r+b' if flush else 'rb') as stream:
            identity = _identity(os.fstat(stream.fileno()))
            if identity != _identity(entry):
                raise RecoveryError(f'File changed while opening: {path}')
            if flush:
                os.fsync(stream.fileno())
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            end = os.fstat(stream.fileno())
        current = _entry(path)
        if (not _is_regular(current) or _identity(current) != identity
                or current.st_size != entry.st_size or current.st_mtime_ns != entry.st_mtime_ns
                or end.st_mtime_ns != entry.st_mtime_ns or end.st_size != entry.st_size):
            raise RecoveryError(f'File changed while checking: {path}')
        return cls(*identity, entry.st_size, digest)

    def owns(self, entry: os.stat_result | None) -> bool:
        return _is_regular(entry) and _identity(entry) == (self.device, self.inode)

    def verify(self, path: Path) -> None:
        if not self.owns(_entry(path)) or self.read(path) != self:
            raise RecoveryError(f'Artifact is occupied, replaced or changed: {path}')

    def unlink(self, path: Path) -> None:
        if os.name != 'nt':
            self.verify(path)
            path.unlink()
            return

        # Verify and remove the same open directory entry on Windows. Deny
        # sharing while removing it so another process cannot replace the path.
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateFileW.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        )
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.SetFileInformationByHandle.argtypes = (
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
        )
        handle = kernel.CreateFileW(str(path), 0x80010000, 0, None, 3, 0x00200000, None)
        # GENERIC_READ | DELETE, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            kernel.CloseHandle(handle)
            raise
        with os.fdopen(fd, 'rb') as stream:
            entry = os.fstat(stream.fileno())
            if (not self.owns(entry) or entry.st_size != self.size
                    or hashlib.file_digest(stream, 'sha256').hexdigest() != self.sha256):
                raise RecoveryError(f'Artifact was replaced or changed before cleanup: {path}')
            delete = ctypes.c_ubyte(1)  # FILE_DISPOSITION_INFO.DeleteFile
            if not kernel.SetFileInformationByHandle(handle, 4, ctypes.byref(delete), ctypes.sizeof(delete)):
                raise ctypes.WinError(ctypes.get_last_error())


class OutputTransaction:
    """Stage by unique ID and publish with an exclusive, recoverable manifest."""

    def __init__(self, outputs: tuple[Path, ...], *, artifact_names: tuple[str, ...] = ARTIFACT_NAMES):
        self.parent = outputs[0].parent.resolve()
        self.outputs = tuple(self.parent / path.name for path in outputs)
        self.artifact_names = artifact_names
        key = hashlib.sha256(_path_key(self.outputs[-1]).casefold().encode()).hexdigest()
        self.manifest = self.parent / f'.pitchlens-{key}.transaction.json'
        self._keep_stage = False
        self._stage_identity = None

    def _assert_available(self) -> None:
        for path in self.outputs:
            if _entry(path) is not None:
                raise FileExistsError(f'Output video or sidecar already exists: {path}')

    @contextmanager
    def staging(self):
        stage = self.parent / f'.pitchlens-stage-{uuid4().hex}'
        stage.mkdir(mode=0o700)
        try:
            self._stage_identity = _identity(stage.lstat())
        except OSError:
            stage.rmdir()
            raise
        paths = tuple(stage / name for name in self.artifact_names)
        try:
            yield paths
        except (Exception, KeyboardInterrupt) as exc:
            if not self._keep_stage:
                try:
                    self._remove_stage(stage, self._stage_identity)
                except (OSError, RecoveryError) as cleanup:
                    exc.add_note(f'Could not clean staging directory {stage}: {cleanup}')
            raise

    def _remove_stage(self, stage: Path, identity: tuple[int, int]) -> None:
        if _stage_exists(stage, identity):
            for name in (*self.artifact_names, 'manifest.json'):
                (stage / name).unlink(missing_ok=True)
            stage.rmdir()

    def _link(self, source: Path, destination: Path) -> None:
        try:
            os.link(source, destination)
        except OSError as exc:
            exc.add_note('PitchLens publication requires same-filesystem hard links; existing files are preserved.')
            raise

    def _rollback(self, paths: tuple[Path, ...], fingerprints: tuple[_Fingerprint, ...]) -> None:
        for path, fingerprint in reversed(tuple(zip(paths, fingerprints, strict=True))):
            if fingerprint.owns(_entry(path)):
                fingerprint.unlink(path)
        _sync_directory(self.parent)

    def _cleanup(self, stage: Path, identity: tuple[int, int], marker: _Fingerprint) -> None:
        self._remove_stage(stage, identity)
        marker.unlink(self.manifest)
        _sync_directory(self.parent)

    def publish(self, paths: tuple[Path, ...]) -> None:
        stage = paths[0].parent
        stage_identity = self._stage_identity
        if stage_identity is None or not _stage_exists(stage, stage_identity):
            raise RecoveryError(f'Staging directory is unavailable: {stage}')
        fingerprints = tuple(_Fingerprint.read(path, flush=True) for path in paths)
        staged_manifest = stage / 'manifest.json'
        with staged_manifest.open('x', encoding='utf-8') as stream:
            json.dump({
                'version': 1,
                'transaction': stage.name,
                'stage_identity': stage_identity,
                'artifacts': [
                    {'final': str(final), 'staged': str(path), **asdict(fingerprint)}
                    for final, path, fingerprint in zip(self.outputs, paths, fingerprints, strict=True)
                ],
            }, stream)
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(stage)
        marker = _Fingerprint.read(staged_manifest)
        with _publication_lock(self.parent):
            if _entry(self.manifest) is not None:
                raise RecoveryError(f'Pending output transaction at {self.manifest}. Rerun the same output command.')
            self._assert_available()
            self._keep_stage = True
            try:
                self._link(staged_manifest, self.manifest)
                _sync_directory(self.parent)
                for path, final in zip(paths, self.outputs, strict=True):
                    self._link(path, final)
                _sync_directory(self.parent)
            except (Exception, KeyboardInterrupt) as exc:
                try:
                    if marker.owns(_entry(self.manifest)):
                        self._rollback(self.outputs, fingerprints)
                        marker.unlink(self.manifest)
                        _sync_directory(self.parent)
                    self._keep_stage = False
                except (Exception, KeyboardInterrupt) as cleanup:
                    exc.add_note(f'Rollback incomplete. Keep {self.manifest} for recovery: {cleanup}')
                raise
            try:
                self._cleanup(stage, stage_identity, marker)
            except (OSError, RecoveryError, KeyboardInterrupt) as exc:
                exc.add_note(f'All {len(self.outputs)} outputs were published. '
                             'If transaction metadata remains, rerun the same output command.')
                raise

    def _recovery_state(self):
        marker = _Fingerprint.read(self.manifest)
        manifest = _read_json(self.manifest)
        transaction = manifest.get('transaction')
        if manifest.get('version') != 1 or not isinstance(transaction, str) or not re.fullmatch(
                r'\.pitchlens-stage-[0-9a-f]{32}', transaction):
            raise RecoveryError('Invalid transaction manifest')
        stage = self.parent / transaction
        stage_identity = tuple(manifest['stage_identity'])
        if _stage_exists(stage, stage_identity):
            if {path.name for path in stage.iterdir()} - {*self.artifact_names, 'manifest.json'}:
                raise RecoveryError(f'Staging directory contains unrelated files: {stage}')
            if _entry(stage / 'manifest.json') is not None:
                marker.verify(stage / 'manifest.json')
        pending = []
        report = None
        for final, name, artifact in zip(self.outputs, self.artifact_names, manifest['artifacts'], strict=True):
            path = stage / name
            if (_path_key(Path(artifact['final'])) != _path_key(final)
                    or _path_key(Path(artifact['staged'])) != _path_key(path)):
                raise RecoveryError('Transaction paths do not match this output set')
            fingerprint = _Fingerprint(*(artifact[key] for key in ('device', 'inode', 'size', 'sha256')))
            staged_entry = _entry(path)
            if staged_entry is not None and not fingerprint.owns(staged_entry):
                raise RecoveryError(f'Staged artifact was replaced: {path}')
            existing = _entry(final) is not None
            available = final if existing else path
            fingerprint.verify(available)
            if not existing:
                pending.append((path, final, fingerprint))
            if name == 'summary.json':
                report = _read_json(available)
        return stage, stage_identity, marker, pending, report

    def recover(self) -> dict | None:
        """Resume an interrupted publication before a new analysis can run."""
        with _publication_lock(self.parent):
            if _entry(self.manifest) is None:
                self._assert_available()
                return None
            try:
                stage, stage_identity, marker, pending, report = self._recovery_state()
                try:
                    for path, final, _ in pending:
                        self._link(path, final)
                    _sync_directory(self.parent)
                except (Exception, KeyboardInterrupt) as exc:
                    try:
                        self._rollback(tuple(final for _, final, _ in pending),
                                       tuple(fingerprint for _, _, fingerprint in pending))
                    except (Exception, KeyboardInterrupt) as cleanup:
                        exc.add_note(f'Recovery rollback incomplete: {cleanup}')
                    raise
                self._cleanup(stage, stage_identity, marker)
            except (OSError, ValueError, TypeError, KeyError, RecoveryError) as exc:
                raise RecoveryError(f'Cannot recover output transaction {self.manifest}: {exc}') from exc
            return report
