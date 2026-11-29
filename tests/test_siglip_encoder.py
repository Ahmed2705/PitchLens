"""Offline encoder contracts with a local processor and mocked vision weights."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from pitchlens.siglip_encoder import SiglipEncoder, normalized

try:
    from transformers import AutoImageProcessor, SiglipImageProcessor, SiglipVisionModel
except ImportError:
    AutoImageProcessor = None


class NormalizationTests(unittest.TestCase):
    def test_normalizes_each_row_as_float32(self):
        embeddings = normalized([[3, 4], [0, -2]])
        self.assertEqual(embeddings.dtype, np.float32)
        np.testing.assert_allclose(embeddings, [[.6, .8], [0., -1.]])

    def test_rejects_invalid_embeddings(self):
        for features in ([], [1, 2], [[np.nan, 1]], [[np.inf, 1]], [[1, 0], [0, 0]], [[1e-9, 0]]):
            with self.subTest(features=features), self.assertRaises(ValueError):
                normalized(features)


@unittest.skipIf(AutoImageProcessor is None, 'optional team dependencies are not installed')
class SiglipEncoderTests(unittest.TestCase):
    def test_preprocesses_bgr_crops_and_normalizes_batched_embeddings(self):
        model = Mock()
        model.to.return_value = model
        model.eval.return_value = model
        tokens = torch.zeros((1, 2, 768))
        tokens[0, 0, 0], tokens[0, 1, 1] = 6., 8.
        pooled = torch.zeros((1, 768))
        pooled[0, 2] = 2.

        def infer(pixel_values):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(pixel_values.device.type, 'cpu')
            self.assertEqual(pixel_values.dtype, torch.float32)
            self.assertEqual(tuple(pixel_values.shape), (1, 3, 224, 224))
            return SimpleNamespace(last_hidden_state=tokens, pooler_output=pooled)

        model.side_effect = infer
        crops = [np.full((31, 17, 3), bgr, np.uint8) for bgr in ((0, 128, 255), (255, 0, 0))]
        with tempfile.TemporaryDirectory() as root:
            snapshot = Path(root)
            SiglipImageProcessor(size={'height': 224, 'width': 224},
                                 image_mean=[.5] * 3, image_std=[.5] * 3).save_pretrained(snapshot)
            with patch.object(SiglipVisionModel, 'from_pretrained', return_value=(model, {})) as load:
                encoder = SiglipEncoder(snapshot, 'cpu', batch_size=1, mean_pool=True)
                load.assert_called_once_with(snapshot, local_files_only=True, output_loading_info=True)
            embeddings = encoder(crops)
            model.to.assert_called_once_with('cpu')
            model.eval.assert_called_once_with()
            self.assertEqual(model.call_count, 2)
            for call, rgb in zip(model.call_args_list, ((255, 128, 0), (0, 0, 255)), strict=True):
                expected = np.broadcast_to((np.array(rgb) / 127.5 - 1.)[:, None, None], (3, 224, 224))
                np.testing.assert_allclose(call.kwargs['pixel_values'][0].numpy(), expected, atol=1e-7)
            expected = np.zeros((2, 768), np.float32)
            expected[:, :2] = [.6, .8]
            np.testing.assert_array_equal(embeddings, expected)
            self.assertEqual(embeddings.dtype, np.float32)

            encoder.mean_pool = False
            np.testing.assert_array_equal(encoder(crops[:1]), pooled.numpy() / 2.)
            with self.assertRaisesRegex(ValueError, 'finite matrix'):
                encoder([])
            with self.assertRaises(cv2.error):
                encoder([np.empty((0, 0, 3), np.uint8)])
            self.assertEqual(model.call_count, 3)

    def test_missing_processor_files_fail_offline(self):
        with tempfile.TemporaryDirectory() as root, patch.object(SiglipVisionModel, 'from_pretrained') as load:
            with self.assertRaises((OSError, ValueError)):
                SiglipEncoder(Path(root))
            load.assert_not_called()

    def test_rejects_missing_mismatched_or_invalid_vision_weights(self):
        snapshot = Path('incomplete-snapshot')
        model = Mock()
        with patch.object(AutoImageProcessor, 'from_pretrained') as processor:
            for key in ('missing_keys', 'mismatched_keys', 'error_msgs'):
                with (self.subTest(key=key),
                      patch.object(SiglipVisionModel, 'from_pretrained', return_value=(model, {key: ['weight']})),
                      self.assertRaisesRegex(ValueError, 'missing, mismatched or invalid vision weights')):
                    SiglipEncoder(snapshot)
        processor.assert_called_with(snapshot, local_files_only=True)
        model.to.assert_not_called()
