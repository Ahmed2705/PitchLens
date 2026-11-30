"""SoccerNet-v3D ball detection and shared video inference settings."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from pitchlens.detector import BALL_CLASS_ID, Detection, Detector, validate_inference_settings


@dataclass(frozen=True)
class BallDetectorConfig:
    image_size: int = 960
    confidence: float = 0.15

    def __post_init__(self) -> None:
        validate_inference_settings(self.confidence, self.image_size)


class BallDetector(Detector):
    """Load a local one-class Ultralytics ball detection checkpoint."""

    def __init__(self, weights: str | Path, config: BallDetectorConfig, *, device: str,
                 require_safe_loading: bool = False) -> None:
        path = Path(weights).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Dedicated ball checkpoint not found: {path}. "
                                    "Use --storage-root or --ball-weights to locate the local checkpoint.")
        try:
            super().__init__(path, confidence=config.confidence, image_size=config.image_size, device=device,
                             require_safe_loading=require_safe_loading)
        except Exception as exc:
            raise RuntimeError(f"Cannot load dedicated ball checkpoint {path}: {type(exc).__name__}: {exc}") from exc

    def _class_mapping(self) -> dict[int, int]:
        names = self._model.names
        if isinstance(names, (tuple, list)):
            names = dict(enumerate(names))
        if self._model.task != "detect" or names != {0: "ball"}:
            raise ValueError(f"Expected a one-class detection model with class 0 named 'ball', "
                             f"got task {self._model.task!r} and classes {names!r}")
        return {0: BALL_CLASS_ID}


def combine_detections(general: list[Detection], ball: list[Detection]) -> list[Detection]:
    """Keep general non-ball detections, then append dedicated ball detections."""
    return [detection for detection in general if detection.class_id != BALL_CLASS_ID] + ball


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DETECTION_CONFIG = PROJECT_ROOT / "configs" / "detection.json"


@dataclass(frozen=True)
class VideoDetectionSettings:
    storage_root: Path
    people_weights: Path
    people_image_size: int
    people_confidence: float
    ball_weights: Path
    ball_config: BallDetectorConfig


def add_detection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--weights', type=Path, help='Override the local people checkpoint')
    parser.add_argument('--storage-root', type=Path, help='Override the configured external checkpoint directory')
    parser.add_argument('--people-image-size', type=int, help='Override the people inference resolution')
    parser.add_argument('--people-confidence', type=float, help='Override the people detection output threshold')
    parser.add_argument('--ball-weights', type=Path, help='Override the dedicated local ball checkpoint')
    parser.add_argument('--ball-config', type=Path, help='JSON overrides for dedicated ball inference')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')


def video_detection_settings(
    *,
    weights: Path | None = None,
    storage_root: Path | None = None,
    people_image_size: int | None = None,
    people_confidence: float | None = None,
    ball_weights: Path | None = None,
    ball_config: Path | None = None,
) -> VideoDetectionSettings:
    """Resolve production defaults with independent checkpoint and inference overrides."""
    try:
        defaults = json.loads(DETECTION_CONFIG.read_text(encoding='utf-8-sig'))
        storage = (storage_root or Path(defaults['storage_root'])).expanduser().resolve()
        people_weights = (weights or PROJECT_ROOT / defaults['people_weights']).expanduser().resolve()
        size = defaults['people_image_size'] if people_image_size is None else people_image_size
        confidence = defaults['people_confidence'] if people_confidence is None else people_confidence
        validate_inference_settings(confidence, size)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Invalid people detector settings ({DETECTION_CONFIG}): {exc}') from exc
    try:
        dedicated_weights = (ball_weights or storage / defaults['ball_weights']).expanduser().resolve()
        overrides = json.loads(ball_config.read_text(encoding='utf-8-sig')) if ball_config else {}
        if not isinstance(defaults['ball_config'], dict) or not isinstance(overrides, dict):
            raise ValueError('expected a JSON object')
        dedicated_config = BallDetectorConfig(**(defaults['ball_config'] | overrides))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Invalid dedicated ball configuration ({ball_config or DETECTION_CONFIG}): {exc}') from exc
    return VideoDetectionSettings(storage, people_weights, size, confidence, dedicated_weights, dedicated_config)
