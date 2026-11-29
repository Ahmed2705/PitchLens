import io
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from pitchlens import gsr_archive
from pitchlens.gsr_detection import convert_frame
import numpy as np
import cv2

from scripts.expand_soccernet_gsr import choose_spaced
from scripts.prepare_soccernet_gsr import acquire_frame, deduplicate, encode_labels, similarity_check, validate_label_file


def object_annotation(role="player", category_id=1, box=None, track_id=1):
    return {
        "supercategory": "object",
        "category_id": category_id,
        "attributes": {"role": role},
        "track_id": track_id,
        "bbox_image": box if box is not None else {"x": 10, "y": 5, "w": 20, "h": 30},
    }


class ConversionTests(unittest.TestCase):
    frame = {"is_labeled": True, "has_labeled_person": True, "width": 100, "height": 50}

    def test_maps_official_roles_and_excludes_ball_and_other(self):
        labels, report = convert_frame(self.frame, [
            object_annotation(), object_annotation("goalkeeper", 2, track_id=2),
            object_annotation("referee", 3, track_id=3), object_annotation("ball", 4),
            object_annotation("other", 7), {"supercategory": "pitch"},
        ])
        self.assertEqual([label[0] for label in labels], [0, 1, 2])
        self.assertEqual(labels[0], (0, .2, .4, .2, .6))
        self.assertEqual(report, {"excluded_ball": 1, "excluded_other": 1})

    def test_clips_visible_bounds_and_counts_exact_box_duplicates(self):
        annotation = object_annotation(box={"x": -5, "y": 5, "w": 20, "h": 30})
        labels, report = convert_frame(self.frame, [annotation, annotation])
        self.assertEqual(labels, [(0, .075, .4, .15, .6)])
        self.assertEqual(report["duplicate_box"], 1)
        self.assertEqual(report["clipped_box"], 2)

    def test_skips_missing_labels_ignore_regions_and_inconsistent_roles(self):
        for frame, key in [
            ({**self.frame, "has_labeled_person": False}, "unlabeled_frame"),
            ({**self.frame, "ignore_regions_x": [[1, 2, 3]]}, "ignore_region_frame"),
        ]:
            self.assertEqual(convert_frame(frame, [object_annotation()]), ([], {key: 1}))
        self.assertEqual(convert_frame(self.frame, []), ([], {"missing_target_boxes": 1}))
        labels, report = convert_frame(self.frame, [object_annotation(), object_annotation("ball", 2)])
        self.assertEqual(labels, [])
        self.assertEqual(report["unknown_or_inconsistent_role"], 1)

    def test_invalid_box_or_conflicting_track_excludes_frame(self):
        for box, key in [
            ({"x": 12, "y": 5, "w": 20, "h": 30}, "conflicting_track"),
            ({"x": 12, "y": 5, "w": 0, "h": 30}, "invalid_box"),
            ({"x": 12, "y": 5, "w": float("nan"), "h": 30}, "invalid_box"),
            ({"x": 120, "y": 5, "w": 20, "h": 30}, "invalid_box"),
        ]:
            labels, report = convert_frame(self.frame, [object_annotation(), object_annotation(box=box)])
            self.assertEqual(labels, [])
            self.assertEqual(report[key], 1)


class ArchiveTests(unittest.TestCase):
    def test_only_selected_member_data_is_fetched(self):
        target = io.BytesIO()
        payload = b"metadata"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("ignore", b"x" * 300_000)
            archive.writestr("take", payload)
        data = target.getvalue()
        reads = []

        class MemoryBudget:
            def read(self, url, start, stop, size, *, purpose="metadata"):
                reads.append((start, stop))
                return data[start:stop], url

        with patch.dict(gsr_archive.ARCHIVE_SIZES, {"train": len(data)}):
            archive = gsr_archive.RemoteZip("train", MemoryBudget())
        item = archive.zip.getinfo("take")
        self.assertGreater(item.header_offset, 0)
        self.assertTrue(all(start > 0 for start, _ in reads))
        self.assertEqual(archive.read_member(item), payload)
        self.assertEqual(reads[-1], (item.header_offset, archive.zip.start_dir))

    def test_budget_blocks_before_network_and_restores_previous_count(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "ledger.jsonl"
            ledger.write_text(json.dumps({"bytes": 8}) + "\n")
            budget = gsr_archive.DownloadBudget(ledger, limit=10)
            with self.assertRaisesRegex(gsr_archive.RangeError, "budget exhausted"):
                budget.read("https://example.com", 0, 3, 25)
            self.assertEqual(budget.total, 8)

    def test_server_ignoring_range_is_rejected_before_body_read(self):
        response = MagicMock(status_code=200, headers={"Content-Length": "9999"})
        response.__enter__.return_value = response
        client = MagicMock()
        client.get.return_value = response
        with tempfile.TemporaryDirectory() as directory, patch.object(
            gsr_archive, "_sessions", MagicMock(http=client)
        ):
            ledger = Path(directory) / "ledger.jsonl"
            budget = gsr_archive.DownloadBudget(ledger)
            with self.assertRaisesRegex(gsr_archive.RangeError, "Expected 206"):
                budget.read("https://example.com", 0, 10, 9999)
            response.raw.read1.assert_not_called()
            reservation, settlement = map(json.loads, ledger.read_text().splitlines())
            self.assertEqual(reservation["reserved_bytes"], 10)
            self.assertEqual(settlement["bytes"], 0)
            self.assertEqual(reservation["request"], settlement["request"])

    def test_project_budget_counts_historical_usage_once_and_uncertain_reservations(self):
        self.assertEqual(gsr_archive.MAX_DOWNLOAD, 4_500_000_000)
        opening = sum(gsr_archive.HISTORICAL_USAGE.values())
        self.assertEqual(opening, 2_452_429_676)
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "ledger.jsonl"
            entries = [{"request": "a", "reserved_bytes": 10}, {"request": "a", "bytes": 7},
                       {"request": "b", "reserved_bytes": 9}]
            ledger.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
            budget = gsr_archive.DownloadBudget(ledger, limit=opening + 20, opening=opening, margin=1)
            self.assertEqual(budget.total, opening + 7)
            self.assertEqual(budget.unsettled, 9)
            with self.assertRaises(gsr_archive.BudgetExhausted):
                budget.read("https://example.com", 0, 4, 25)
            self.assertEqual(len(ledger.read_text().splitlines()), 3)

    def test_short_response_counts_actual_received_payload(self):
        response = MagicMock(status_code=206, headers={"Content-Length": "8", "Content-Range": "bytes 0-7/100"})
        response.__enter__.return_value = response
        response.raw.read1.side_effect = [b"abc", b""]
        client = MagicMock()
        client.get.return_value = response
        with tempfile.TemporaryDirectory() as directory, patch.object(
            gsr_archive, "_sessions", MagicMock(http=client)
        ):
            ledger = Path(directory) / "ledger.jsonl"
            budget = gsr_archive.DownloadBudget(ledger)
            with self.assertRaisesRegex(gsr_archive.RangeError, "Received 3 of 8"):
                budget.read("https://example.com", 0, 8, 100, purpose="image")
            self.assertEqual(budget.total, 3)
            self.assertEqual(gsr_archive.DownloadBudget(ledger).total, 3)

    def test_project_download_history_is_shared_and_locked_across_exports(self):
        historical = {"foundation_archives": 11, "gsr_v1_ledger": 17, "gsr_expansion_audit_zip_metadata": 19}
        v1 = b'{"bytes": 17}\n'
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(gsr_archive, "HISTORICAL_USAGE", historical),
              patch.object(gsr_archive, "V1_LEDGER_SHA256", hashlib.sha256(v1).hexdigest())):
            storage = Path(directory)
            old_ledger = storage / "datasets/soccernet-gsr-2025-v1/download-ledger.jsonl"
            old_ledger.parent.mkdir(parents=True)
            old_ledger.write_bytes(v1)
            with gsr_archive.project_budget(storage, scope="first") as first:
                self.assertEqual(first.total, 47)
                first.append({"bytes": 5})
                with self.assertRaisesRegex(gsr_archive.RangeError, "acquisition is active"):
                    with gsr_archive.project_budget(storage, scope="second"):
                        self.fail("The shared ledger was opened concurrently")
            with gsr_archive.project_budget(storage, scope="second") as second:
                self.assertEqual(second.ledger, first.ledger)
                self.assertEqual(second.total, 52)
            self.assertEqual(old_ledger.read_bytes(), v1)


class DatasetVerificationTests(unittest.TestCase):
    def test_cached_acquisition_checks_decoding_and_original_label_without_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "yolo/images/train/S1_000001.jpg"
            label_path = root / "yolo/labels/train/S1_000001.txt"
            for folder in (image_path.parent, label_path.parent):
                folder.mkdir(parents=True)
            ok, data = cv2.imencode(".jpg", np.zeros((20, 30, 3), dtype=np.uint8))
            self.assertTrue(ok)
            image_path.write_bytes(data.tobytes())
            labels = [(0, .5, .5, .5, .5)]
            label_path.write_bytes(encode_labels(labels))
            candidate = ({"partition": "train", "sequence": "S1", "frame": 1, "width": 30, "height": 20}, labels)
            row = acquire_frame(root, {"train": None}, candidate)
            self.assertEqual(row["image_sha256"], hashlib.sha256(data.tobytes()).hexdigest())
            label_path.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Cached label"):
                acquire_frame(root, {"train": None}, candidate)

    def test_spacing_selects_the_requested_per_sequence_count(self):
        rows = [({"frame": f}, [], priority) for f, priority in ((1, 4), (3, 9), (4, 4), (7, 5))]
        self.assertEqual([r["frame"] for r, _ in choose_spaced(rows, 3)], [1, 4, 7])
        self.assertEqual([r["frame"] for r, _ in choose_spaced(rows, 2)], [3, 7])

    def test_expansion_never_displaces_retained_base_images(self):
        original = {"image": "old", "image_sha256": "a", "pixel_sha256": "pa", "audit_phash": 0,
                    "frame": 1, "sequence": "S1", "split": "train"}
        new = {**original, "image": "new", "frame": 4}
        kept, excluded, _, _ = deduplicate([new, original], {}, lambda *_: False, protected={"old"})
        self.assertEqual(kept, [original])
        self.assertEqual(excluded, {"new": "internal_exact"})
    def test_duplicate_keeps_held_out_frame_and_excludes_external_match(self):
        test = {"image": "test", "image_sha256": "a", "pixel_sha256": "p-a", "audit_phash": 0,
                "frame": 1, "sequence": "S1", "split": "test"}
        train = {**test, "image": "train", "sequence": "S2", "split": "train"}
        external = {**train, "image": "external", "image_sha256": "b",
                    "pixel_sha256": "p-b", "audit_phash": 255}
        references = {"audit_phash": [(255, {"source": "old", "sha256": "b", "pixel_sha256": "p-b"})]}
        kept, removed, candidates, _ = deduplicate([train, external, test], references, lambda *_: True)
        self.assertEqual(kept, [test])
        self.assertEqual(removed, {"external": "external_exact", "train": "internal_exact"})
        self.assertEqual(len(candidates), 1)

    def test_same_camera_hash_alone_does_not_remove_distinct_training_frames(self):
        left = {"image": "a", "image_sha256": "a", "pixel_sha256": "p-a", "audit_phash": 0,
                "frame": 1, "sequence": "S1", "split": "train"}
        right = {**left, "image": "b", "image_sha256": "b", "pixel_sha256": "p-b", "frame": 15}
        kept, removed, _, candidates = deduplicate([left, right], {}, lambda *_: False)
        self.assertEqual(kept, [left, right])
        self.assertEqual(removed, {})
        self.assertFalse(candidates[0]["excluded"])

    def test_pixel_confirmation_is_json_serializable_and_rejects_large_changes(self):
        black = np.zeros((180, 320, 3), dtype=np.uint8)
        with patch("scripts.prepare_soccernet_gsr.cv2.imread",
                   side_effect=[black, black.copy(), np.full_like(black, 30)]):
            similar = similarity_check(Path("."))
            self.assertIs(similar("left.jpg", "right.jpg"), True)
            self.assertIs(similar("left.jpg", "changed.jpg"), False)

    def test_validate_encoded_labels_rejects_duplicates_and_bad_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.txt"
            valid = "0 0.5 0.5 0.1 0.2\n"
            path.write_text(valid)
            validate_label_file(path, {"player": 1})
            for text in (valid * 2, "0 .1 .5 .5 .2\n", "3 .5 .5 .1 .2\n", "0 nan .5 .1 .2\n"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    validate_label_file(path, {"player": 1})
