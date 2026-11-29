"""Offline SigLIP image embeddings and row-wise normalization."""

import cv2
import numpy as np


def normalized(features):
    data = np.asarray(features, dtype=np.float32)
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError('embeddings must be a finite matrix')
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError('embeddings must be nonzero')
    return data / norms


class SiglipEncoder:
    """Load the user's local pretrained vision model, never accessing the network."""
    def __init__(self, snapshot, device='cpu', batch_size=16, *, mean_pool=False):
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.mean_pool = mean_pool
        self.processor = AutoImageProcessor.from_pretrained(snapshot, local_files_only=True)
        model, loading = SiglipVisionModel.from_pretrained(snapshot, local_files_only=True, output_loading_info=True)
        if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
            raise ValueError('SigLIP snapshot has missing, mismatched or invalid vision weights')
        self.model = model.to(device).eval()

    def __call__(self, crops):
        from PIL import Image
        result = []
        for i in range(0, len(crops), self.batch_size):
            imgs = [Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)) for x in crops[i:i+self.batch_size]]
            inputs = self.processor(images=imgs, return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                output = self.model(**inputs)
                features = output.last_hidden_state.mean(dim=1) if self.mean_pool else output.pooler_output
            result.extend(features.float().cpu().numpy())
        return normalized(result)
