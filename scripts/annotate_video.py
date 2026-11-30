"""Annotate one video with the trained frame detector."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from pitchlens.ball_detector import add_detection_arguments, video_detection_settings
from pitchlens.video_annotation import annotate_video, load_video_detectors, opencv_mp4_writer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    add_detection_arguments(p)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    try:
        settings = video_detection_settings(
            weights=args.weights, storage_root=args.storage_root, people_image_size=args.people_image_size,
            people_confidence=args.people_confidence, ball_weights=args.ball_weights, ball_config=args.ball_config,
        )
    except ValueError as exc:
        p.error(str(exc))
    detector, ball_detector = load_video_detectors(settings, args.device)
    samples = []

    def collect_sample(index, _timestamp, _detections, frame, info):
        expected = info.frame_count
        if expected and index in {0, expected // 4, expected // 2, 3 * expected // 4, expected - 1}:
            samples.append(cv2.resize(frame, (640, 360)))

    annotation = annotate_video(args.input, detector.detect, ball_detector.detect,
                                lambda info: opencv_mp4_writer(args.output, info), on_frame=collect_sample)
    source = annotation.source
    if samples:
        cv2.imwrite(str(args.output.with_suffix('.jpg')), np.vstack(samples))
    result = {'frames': annotation.frames, 'reported_input_frames': source.frame_count, 'source_fps': source.fps,
              'width': source.width, 'height': source.height, 'elapsed_seconds': annotation.elapsed_seconds,
              'processing_fps': annotation.processing_fps, 'detections': annotation.detections,
              'frames_with_ball_detection': annotation.ball_frames,
              'device': detector.device, 'image_size': detector.image_size, 'confidence': detector.confidence,
              # Keep the original report field for existing consumers.
              'detector_profile': 'final', 'weights': str(settings.people_weights),
              'dedicated_ball': {'weights': str(settings.ball_weights), 'image_size': settings.ball_config.image_size,
                                 'confidence': settings.ball_config.confidence}}
    args.output.with_suffix('.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
