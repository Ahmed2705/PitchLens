"""Verify three-class staging and launcher arguments without training."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from ultralytics.cfg import DEFAULT_CFG, get_cfg

from pitchlens.detection_manifest import gsr_manifest_frames, sha256
from pitchlens.gsr_archive import REVISION
from scripts import train_detection as training

CONFIG = Path(__file__).resolve().parents[1] / "configs/detection_train_gsr_v2.json"


def dataset(root):
    rows = []
    for index, (split, partition, game, category) in enumerate(
        (("train", "train", "4", 2), ("val", "valid", "2", 1), ("test", "test", "7", 0))
    ):
        sequence = f"SNGS-{index + 1:03d}"
        stem = f"{sequence}_000010"
        image, label = f"yolo/images/{split}/{stem}.jpg", f"yolo/labels/{split}/{stem}.txt"
        image_data, label_data = f"image-{index}".encode(), f"{category} 0.5 0.5 0.2 0.2\n".encode()
        for relative, content in ((image, image_data), (label, label_data)):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        rows.append({"split": split, "partition": partition, "game_id": game, "sequence": sequence,
                     "frame": 10, "image_member": f"{sequence}/img1/000010.jpg", "image": image, "label": label,
                     "image_sha256": sha256(image_data), "label_sha256": sha256(label_data)})
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"source_revision": REVISION, "images": rows}), encoding="utf-8")
    config = root / "yolo/data.yaml"
    config.write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "test": "images/test",
                                      "names": {0: "player", 1: "goalkeeper", 2: "referee"}}), encoding="utf-8")
    return config, manifest, rows


class GSRTrainingTests(unittest.TestCase):
    def test_snapshot_preserves_names_manifest_and_labels_and_keeps_test_out(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config, manifest, rows = dataset(root / "original")
            original = manifest.read_bytes()
            snapshot = root / "isolated"
            local = training.stage_training_data(config, sha256(original), snapshot)
            self.assertEqual(yaml.safe_load(local.read_bytes()), {
                "train": "images/train", "val": "images/val",
                "names": {0: "player", 1: "goalkeeper", 2: "referee"},
            })
            self.assertEqual((snapshot / "manifest.json").read_bytes(), original)
            for row in rows[:2]:
                for field in ("image", "label"):
                    self.assertEqual((snapshot / row[field]).read_bytes(), (manifest.parent / row[field]).read_bytes())
            self.assertFalse((snapshot / "yolo/images/test").exists())
            self.assertFalse((snapshot / "yolo/labels/test").exists())

            def loader(index):
                image = str(snapshot / rows[index]["image"])
                label = {"im_file": image, "cls": np.array([[2 - index]], np.float32),
                         "bboxes": np.array([[.5, .5, .2, .2]], np.float32)}
                return SimpleNamespace(dataset=SimpleNamespace(fraction=1.0, im_files=[image], labels=[label]))

            checker = SimpleNamespace(manifest_sha256=sha256(original))
            state = SimpleNamespace(args=SimpleNamespace(data=local), data={"names": yaml.safe_load(local.read_bytes())["names"]},
                                    train_loader=loader(0), test_loader=loader(1))
            training.PitchLensTrainer.verify_training_snapshot(checker, state)
            state.data["names"][2] = "ball"
            with self.assertRaisesRegex(ValueError, "class IDs"):
                training.PitchLensTrainer.verify_training_snapshot(checker, state)

    def test_rejects_changed_manifest_image_label_and_invalid_layout(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config, manifest, rows = dataset(root / "original")
            expected = training.digest(manifest)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                training.stage_training_data(config, "0" * 64, root / "bad-manifest")
            for field in ("image", "label"):
                with self.subTest(field=field):
                    path = manifest.parent / rows[0][field]
                    original = path.read_bytes()
                    path.write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        training.stage_training_data(config, expected, root / f"bad-{field}")
                    path.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "manifest paths"):
                gsr_manifest_frames(manifest.parent, [{**rows[0], "label": "../other.txt"}], "train")
            with self.assertRaisesRegex(ValueError, "official GSR"):
                gsr_manifest_frames(manifest.parent, [{**rows[0], "game_id": "7"}], "train")
            config.write_bytes(config.read_bytes().replace(b"referee", b"ball"))
            with self.assertRaisesRegex(ValueError, "GSR data.yaml"):
                training.stage_training_data(config, expected, root / "bad-yaml")

    def test_gsr_config_and_dry_launcher_arguments(self):
        settings = json.loads(CONFIG.read_bytes())
        get_cfg(DEFAULT_CFG, settings)
        self.assertEqual((settings["imgsz"], settings["batch"], settings["epochs"], settings["patience"]),
                         (640, 8, 50, 15))
        self.assertEqual((settings["optimizer"], settings["lr0"], settings["lrf"], settings["workers"]),
                         ("AdamW", .001, .05, 2))
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            config, manifest, _ = dataset(root / "original")
            weights = root / "yolo26s.pt"
            weights.write_bytes(b"verified official weights fixture")
            run = root / "fresh-smoke"
            args = ["train_detection.py", "--data", str(config), "--weights", str(weights), "--run", str(run),
                    "--config", str(CONFIG), "--manifest-sha256", training.digest(manifest), "--smoke",
                    "--save-resumable"]
            with (patch.object(sys, "argv", args), patch.object(training, "YOLO") as yolo,
                  patch.object(training.torch.cuda, "is_available", return_value=True),
                  patch.object(training.torch.cuda, "get_device_name", return_value="test"),
                  patch.object(training, "GSR_INITIAL_WEIGHTS_SHA256", training.digest(weights))):
                training.main()
                yolo.assert_called_once_with(str(weights))
                yolo.return_value.train.assert_called_once()
                params = yolo.return_value.train.call_args.kwargs
                self.assertEqual((params["epochs"], params["batch"], params["device"], params["workers"]),
                                 (1, 8, 0, 2))
                self.assertTrue(params["val"] and params["save"] and params["amp"])
                self.assertEqual((params["split"], params["fraction"], Path(params["save_dir"])), ("val", 1.0, run))
                self.assertEqual(params["trainer"].keywords["manifest_sha256"], training.digest(manifest))
                self.assertEqual(Path(params["data"]).relative_to(run).parts[-2:], ("yolo", "data.yaml"))
                fallback = root / "fallback"
                args[args.index("--run") + 1] = str(fallback)
                args.extend(("--batch", "6", "--workers", "0"))
                training.main()
                params = yolo.return_value.train.call_args.kwargs
                self.assertEqual((params["batch"], params["workers"], Path(params["save_dir"])), (6, 0, fallback))
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            config, manifest, _ = dataset(root / "original")
            weights = root / "wrong.pt"
            weights.write_bytes(b"wrong checkpoint")
            run = root / "fresh-smoke"
            args = ["train_detection.py", "--data", str(config), "--weights", str(weights), "--run", str(run),
                    "--config", str(CONFIG), "--manifest-sha256", training.digest(manifest), "--smoke"]
            with (patch.object(sys, "argv", args), patch.object(training, "YOLO") as yolo,
                  patch.object(training.torch.cuda, "is_available", return_value=True),
                  patch("sys.stderr"), self.assertRaises(SystemExit)):
                training.main()
            yolo.assert_not_called()
            self.assertFalse(run.exists())
