"""Annotate one video with the trained frame detector."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ['ULTRALYTICS_SAFE_LOAD'] = '1'

import cv2
import numpy as np
from pitchlens.ball_detector import add_detection_arguments, video_detection_settings
from pitchlens.cli_outputs import OutputTransaction
from pitchlens.video_annotation import annotate_video, load_video_detectors, opencv_mp4_writer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    add_detection_arguments(p)
    args = p.parse_args()
    output = args.output.expanduser()
    if output.suffix.lower() in ('.jpg', '.json'):
        p.error('--output must use a video extension distinct from the sidecars')
    if not output.parent.is_dir():
        p.error('Output directory must exist')
    outputs = (output, output.with_suffix('.jpg'), output.with_suffix('.json'))
    try:
        settings = video_detection_settings(
            weights=args.weights, storage_root=args.storage_root, people_image_size=args.people_image_size,
            people_confidence=args.people_confidence, ball_weights=args.ball_weights, ball_config=args.ball_config,
        )
    except ValueError as exc:
        p.error(str(exc))
    transaction = OutputTransaction(outputs, artifact_names=(f'video{output.suffix}', 'contact.jpg', 'summary.json'))
    if (recovered := transaction.recover()) is not None:
        print(json.dumps(recovered, indent=2))
        return
    detector, ball_detector = load_video_detectors(settings, args.device)
    samples = []

    def collect_sample(index, _timestamp, _detections, frame, info):
        expected = info.frame_count
        if index == 0 or (expected and index in {expected // 4, expected // 2, 3 * expected // 4, expected - 1}):
            samples.append(cv2.resize(frame, (640, 360)))

    with transaction.staging() as staged:
        video, contact_sheet, report = staged
        annotation = annotate_video(args.input, detector.detect, ball_detector.detect,
                                    lambda info: opencv_mp4_writer(video, info), on_frame=collect_sample)
        source = annotation.source
        if not cv2.imwrite(str(contact_sheet), np.vstack(samples)):
            raise OSError(f'Cannot write contact sheet: {outputs[1]}')
        result = {'frames': annotation.frames, 'reported_input_frames': source.frame_count, 'source_fps': source.fps,
                  'width': source.width, 'height': source.height, 'elapsed_seconds': annotation.elapsed_seconds,
                  'processing_fps': annotation.processing_fps, 'detections': annotation.detections,
                  'frames_with_ball_detection': annotation.ball_frames,
                  'device': detector.device, 'image_size': detector.image_size, 'confidence': detector.confidence,
                  # Keep the original report field for existing consumers.
                  'detector_profile': 'final', 'weights': str(settings.people_weights),
                  'dedicated_ball': {'weights': str(settings.ball_weights), 'image_size': settings.ball_config.image_size,
                                     'confidence': settings.ball_config.confidence}}
        summary = json.dumps(result, indent=2, allow_nan=False)
        report.write_text(summary, encoding='utf-8')
        transaction.publish(staged)
    print(summary)


if __name__ == '__main__':
    main()
