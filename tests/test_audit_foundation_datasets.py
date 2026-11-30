from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.audit_foundation_datasets import (
    ARCHIVES, NAMES, archive_members, audit_archive, foundation_inventory, pair_inventory, source_keys, yolo_annotations,
)
from pitchlens.gsr_archive import MAX_DOWNLOAD


class ArchiveTests(unittest.TestCase):
    def test_inventory_keeps_legacy_values_and_labels_their_scope(self):
        report = foundation_inventory({'sample': {'archive': {'bytes': 42}, 'rows': [1]}})
        self.assertEqual(report['total_zip_bytes'], 42)
        self.assertEqual(report['budget_bytes'], 2_500_000_000)
        self.assertEqual(report['remaining_bytes'], 2_499_999_958)
        self.assertEqual(report['budget_scope'], 'foundation_archive_subset')
        self.assertIn('cumulative GSR project ledger', report['budget_note'])
        self.assertEqual(report['datasets'], {'sample': {'archive': {'bytes': 42}}})
        self.assertEqual(MAX_DOWNLOAD, 4_500_000_000)
    def archive(self, *entries):
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            for name, data in entries:
                archive.writestr(name, data)
        return ZipFile(buffer)

    def test_normal_nested_file(self):
        with self.archive(("valid/", ""), ("valid/00000.jpg", b"image")) as archive:
            self.assertEqual(list(archive_members(archive)), ["valid/00000.jpg"])

    def test_rejects_unsafe_or_ambiguous_names(self):
        paths = ("../data", "C:/data", "aux.txt", "valid/name. ")
        for path in paths:
            with self.subTest(path=path), self.archive((path, b"data")) as archive:
                with self.assertRaises(ValueError):
                    archive_members(archive)
        with self.archive(("train/image.jpg", b"data")) as archive:
            raw = archive.fp.getvalue().replace(b"train/image.jpg", b"train\\image.jpg")
        with ZipFile(BytesIO(raw)) as archive, self.assertRaises(ValueError):
            archive_members(archive)
        for entries in ((("foo", b"one"), ("FOO", b"two")), (("foo", b"one"), ("foo/bar", b"two"))):
            with self.subTest(entries=entries), self.archive(*entries) as archive:
                with self.assertRaises(ValueError):
                    archive_members(archive)


class AnnotationTests(unittest.TestCase):
    def test_source_keys_preserve_clip_and_group(self):
        self.assertEqual(source_keys("42ba34_3_5_png_jpg.rf.123"), ("42ba34_3_5", "42ba34_3", "42ba34"))
        self.assertEqual(source_keys("Match2_720p_frame0020_png"), ("Match2_720p_frame0020", "Match2_720p", "Match"))

    def test_box_geometry_and_finite_coordinates_are_checked(self):
        stats = {"ball_sizes_at_640": []}
        objects, issues = yolo_annotations(
            "0 .5 .5 .006 .007\n0 .005 .5 .02 .02\n0 nan .5 .02 .02",
            ["soccer ball"], 640, 640, stats,
        )
        self.assertEqual([obj[:2] for obj in objects], [("ball", "box"), ("ball", "box")])
        self.assertEqual(issues, {"box_over_1px": 1, "invalid_class_or_nonfinite": 1})
        self.assertEqual(len(stats["ball_sizes_at_640"]), 2)

    def test_all_detection_archives_keep_box_and_cross_split_audits(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            archive_path = output / "detection.zip"
            ok, image = cv2.imencode(".png", np.zeros((24, 32, 3), np.uint8))
            self.assertTrue(ok)
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("data.yaml", "names: [player]\n")
                for split in ("train", "valid"):
                    archive.writestr(f"{split}/images/Match_720p_frame0001.png", image.tobytes())
                    archive.writestr(f"{split}/labels/Match_720p_frame0001.txt", "0 .5 .5 .25 .25\n")
            records = {name: audit_archive(archive_path, name, output) for name in ARCHIVES}
            self.assertEqual(tuple(records), (
                "football-players-detection-v10", "football-object-detection-v1",
                "wrkplace-football-detection", "ifap-football-objects",
                "football-player-referee-goalkeeper",
            ))
            self.assertEqual(NAMES, list(records))
            for record in records.values():
                self.assertEqual(record["archive"]["crc"], "passed")
                self.assertEqual(record["counts"]["valid"], {"player (box)": 1})
                self.assertTrue(all(row["sha256"] and row["pixel_sha256"] for row in record["rows"]))
            pair_inventory(records, output)
            pairs = json.loads((output / "overlap.json").read_text(encoding="utf-8"))["pairs"]
            for name in records:
                self.assertEqual(pairs[f"{name} | {name}"]["same_frame_key_cross_split"], 1)


if __name__ == "__main__":
    unittest.main()
