"""Read individual files from the public SoccerNet ZIP64 archives."""

import io
import hashlib
import json
import os
import threading
import uuid
import zipfile
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from urllib.parse import urlsplit

import requests
from urllib3.exceptions import HTTPError as TransportError

REVISION = "ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9"
BASE_URL = f"https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/{REVISION}"
ARCHIVE_SIZES = {
    "train": 9755097159,
    "valid": 11169497921,
    "test": 8845186210,
    "challenge": 5310696725,
}
MAX_DOWNLOAD = 4_500_000_000
HISTORICAL_USAGE = {
    "foundation_archives": 926_862_224,
    "gsr_v1_ledger": 1_521_239_318,
    "gsr_expansion_audit_zip_metadata": 4_328_134,
}
V1_LEDGER_SHA256 = "c7cb128e48bba5593edee36abf0edcbb1a6bfbb503924d1ca2c43b49a2371d5b"
_sessions = threading.local()


class RangeError(RuntimeError):
    """The server did not honor the requested bounded read."""


class BudgetExhausted(RangeError):
    """A range would exceed the project's available download allowance."""


@contextmanager
def project_budget(storage: Path, *, margin: int = 0, scope: str = ""):
    """Use one append-only project ledger across dataset versions."""
    datasets = storage / "datasets"
    history = datasets / "soccernet-gsr-2025-v1" / "download-ledger.jsonl"
    original = history.read_bytes()
    if (hashlib.sha256(original).hexdigest() != V1_LEDGER_SHA256
            or sum(json.loads(row)["bytes"] for row in original.splitlines()) != HISTORICAL_USAGE["gsr_v1_ledger"]):
        raise ValueError("Historical GSR ledger differs from the audited baseline")
    ledger = datasets / "pitchlens-download-ledger.jsonl"
    lock = ledger.with_suffix(".lock")
    try:
        handle = lock.open("x", encoding="ascii")
    except FileExistsError as exc:
        raise RangeError("A project acquisition is active or needs interrupted-run reconciliation") from exc
    try:
        with handle:
            handle.write(f"{os.getpid()}\n")
        yield DownloadBudget(ledger, opening=sum(HISTORICAL_USAGE.values()), margin=margin, scope=scope)
    finally:
        lock.unlink()


class DownloadBudget:
    """Record payload bytes for every attempt and reserve in-flight reads."""

    def __init__(self, ledger: Path, limit: int = MAX_DOWNLOAD, *, opening: int = 0, margin: int = 0,
                 scope: str = ""):
        self.ledger = ledger
        self.limit = min(limit, MAX_DOWNLOAD)
        self.opening = opening
        self.margin = margin
        self.scope = scope
        self.total = opening
        self.in_flight = 0
        self.lock = threading.Lock()
        unsettled = {}
        if ledger.exists():
            with ledger.open(encoding="utf-8") as stream:
                for line in stream:
                    entry = json.loads(line)
                    if "reserved_bytes" in entry:
                        unsettled[entry["request"]] = entry["reserved_bytes"]
                    else:
                        self.total += entry["bytes"]
                        if "request" in entry:
                            unsettled.pop(entry["request"])
        self.unsettled = sum(unsettled.values())

    def append(self, entry: dict):
        with self.ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def read(self, url: str, start: int, stop: int, size: int, *, purpose="metadata") -> tuple[bytes, str]:
        if not 0 <= start < stop <= size:
            raise ValueError("Range is outside the archive")
        length = stop - start
        request = uuid.uuid4().hex
        details = {"request": request, "start": start, "stop": stop, "archive_size": size, "purpose": purpose,
                   "scope": self.scope}
        with self.lock:
            if self.total + self.unsettled + self.in_flight + length > self.limit - self.margin:
                raise BudgetExhausted("Dataset download budget exhausted")
            self.append({**details, "reserved_bytes": length})
            self.in_flight += length
        payload = bytearray()
        status = None
        try:
            if not hasattr(_sessions, "http"):
                _sessions.http = requests.Session()
            headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
            # Resolve once without consuming the redirect body. A signed CDN URL
            # can be reused for other ranges until it expires.
            for _ in range(2):
                with _sessions.http.get(url, headers=headers, stream=True, timeout=(10, 30),
                                        allow_redirects=False) as response:
                    status = response.status_code
                    if status in (302, 307) and url.startswith(BASE_URL + "/"):
                        url = response.headers["Location"]
                        redirect = urlsplit(url)
                        if redirect.scheme != "https" or not (redirect.hostname or "").endswith(".aws.cdn.hf.co"):
                            raise RangeError("Unexpected archive CDN")
                        continue
                    expected = f"bytes {start}-{stop - 1}/{size}"
                    if (status != 206 or response.headers.get("Content-Range") != expected
                            or response.headers.get("Content-Length") != str(length)
                            or response.headers.get("Content-Encoding", "identity") != "identity"):
                        raise RangeError(f"Expected 206 and {expected}, got HTTP {status}")
                    while len(payload) < length and (chunk := response.raw.read1(
                            min(65536, length - len(payload)), decode_content=False)):
                        payload.extend(chunk)
                    if len(payload) != length:
                        raise RangeError(f"Received {len(payload)} of {length} range bytes")
                    return bytes(payload), url
            raise RangeError("Unexpected redirect chain")
        finally:
            with self.lock:
                self.append({**details, "status": status, "bytes": len(payload)})
                self.in_flight -= length
                self.total += len(payload)


class RemoteZip(io.RawIOBase):
    """Expose ZIP metadata via seek/read and fetch selected members in one range."""

    def __init__(self, partition: str, budget: DownloadBudget):
        self.source = f"{BASE_URL}/{partition}.zip"
        self.size = ARCHIVE_SIZES[partition]
        self.budget = budget
        self.position = 0
        self.cdn_url = self.source
        self.zip = zipfile.ZipFile(self)
        ordered = sorted(self.zip.infolist(), key=lambda item: item.header_offset)
        self.ends = {
            item.filename: next_item.header_offset
            for item, next_item in zip(ordered, ordered[1:])
        }
        self.ends[ordered[-1].filename] = self.zip.start_dir

    def fetch(self, start: int, stop: int, *, purpose="metadata") -> bytes:
        try:
            payload, self.cdn_url = self.budget.read(self.cdn_url, start, stop, self.size, purpose=purpose)
        except (requests.exceptions.RequestException, TransportError, OSError, RangeError) as error:
            if self.cdn_url == self.source or isinstance(error, BudgetExhausted):
                raise
            payload, self.cdn_url = self.budget.read(self.source, start, stop, self.size, purpose=purpose)
        return payload

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if origin + offset < 0:
            raise OSError("Cannot seek before the archive")
        self.position = origin + offset
        return self.position

    def tell(self) -> int:
        return self.position

    def read(self, size: int = -1) -> bytes:
        stop = self.size if size < 0 else min(self.size, self.position + size)
        if stop <= self.position:
            return b""
        data = self.fetch(self.position, stop)
        self.position = stop
        return data

    def member_size(self, item: zipfile.ZipInfo) -> int:
        return self.ends[item.filename] - item.header_offset

    def read_member(self, item: zipfile.ZipInfo, *, purpose="metadata") -> bytes:
        start = item.header_offset
        count = self.member_size(item)
        if item.file_size > 64_000_000 or not item.compress_size <= count <= item.compress_size + 200_000:
            raise RangeError(f"Unexpected member size for {item.filename}")
        raw = self.fetch(start, start + count, purpose=purpose)
        # Reuse ZIP decompression, filename verification and CRC checks. The
        # fetched stream begins at this member's local header.
        empty_zip = b"PK\x05\x06" + bytes(18)
        with zipfile.ZipFile(io.BytesIO(empty_zip)) as archive:
            member = copy(item)
            member.header_offset = 0
            member._end_offset = len(raw)
            archive.fp = io.BytesIO(raw)
            return archive.read(member)
