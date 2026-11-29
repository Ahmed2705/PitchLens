"""Track a video and write annotated MP4, CSV, JSONL and summary artifacts."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from pitchlens.ball_detector import DETECTION_CONFIG, video_detection_settings
from pitchlens.cli_outputs import OutputTransaction, validate_outputs
from pitchlens.tracking import TrackingConfig
from pitchlens.video_annotation import load_video_detectors, opencv_mp4_writer, probe_video
from pitchlens.video_processing import process_video


def main():
    """Run the approved shared detection, tracking and team-classification engine."""
    parser = argparse.ArgumentParser(
        description='Run the shared PitchLens video processing engine.',
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New annotated MP4 path')
    parser.add_argument('--config', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'configs' / 'tracking.json')
    parser.add_argument('--storage-root', type=Path, help='Override the configured external model directory')
    parser.add_argument('--siglip-snapshot', type=Path, help='Local pretrained SigLIP snapshot directory')
    parser.add_argument('--people-confidence', type=float, help='Override the final people output threshold')
    parser.add_argument('--ball-confidence', type=float, help='Override the final ball detection threshold')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--max-frames', type=int, default=None, help='Optional limit for a short smoke check')
    args = parser.parse_args()
    args.input = args.input.expanduser().resolve()

    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    if args.output.suffix.lower() != '.mp4':
        parser.error('--output must be an MP4 path')
    if not args.output.parent.is_dir():
        parser.error('Output directory must exist')
    try:
        config = TrackingConfig(**json.loads(args.config.read_text(encoding='utf-8-sig')))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(f'Invalid tracking configuration ({args.config}): {exc}')

    csv_path = args.output.with_suffix('.csv')
    jsonl_path = args.output.with_suffix('.jsonl')
    summary_path = args.output.with_suffix('.json')
    output_paths = (args.output, csv_path, jsonl_path, summary_path)
    if args.input in (path.resolve() for path in output_paths):
        raise ValueError('Output paths must not overwrite the input video')
    transaction = OutputTransaction(output_paths)
    if (recovered := transaction.recover()) is not None:
        print(json.dumps(recovered, indent=2, allow_nan=False))
        return

    try:
        input_info = probe_video(args.input)
    except (OSError, ValueError) as exc:
        parser.error(f'Cannot use input video: {exc}')
    if input_info.width % 2 or input_info.height % 2:
        parser.error('Input video dimensions must be even for MP4 output')

    detection = video_detection_settings(argparse.Namespace(
        detector_profile='final', weights=None, storage_root=args.storage_root,
        people_image_size=None, people_confidence=args.people_confidence,
        ball_weights=None, ball_config=None,
    ))
    people_confidence = detection.people_confidence
    if args.ball_confidence is None:
        ball_confidence = detection.ball_config.confidence if detection.ball_config is not None else config.ball_confidence
    else:
        ball_confidence = args.ball_confidence
    candidate_confidence = min(config.person_low, people_confidence)
    people_detector, ball_detector = load_video_detectors(
        detection, args.device, candidate_confidence=candidate_confidence,
    )
    if ball_detector is None:
        parser.error('The shared engine requires the configured SoccerNet-v3D ball detector.')

    if args.siglip_snapshot is not None:
        team_snapshot = args.siglip_snapshot.expanduser().resolve()
    else:
        storage_root = args.storage_root or Path(
            json.loads(DETECTION_CONFIG.read_text(encoding='utf-8-sig'))['storage_root']
        )
        team_snapshot = (storage_root.expanduser() / 'models' / 'pretrained' / 'siglip-base-patch16-224').resolve()

    def report_progress(done: int, total: int) -> None:
        if done == 1 or done % 100 == 0 or (total and done == total):
            suffix = f' of {total:,}' if total else ''
            print(f'Processed {done:,}{suffix} frames')

    with transaction.staging() as staged_paths:
        video, csv_path, jsonl_path, summary_path = staged_paths
        summary = process_video(
            args.input, people_detector, ball_detector,
            lambda info: opencv_mp4_writer(video, info),
            csv_path=csv_path, jsonl_path=jsonl_path,
            people_confidence=people_confidence, ball_confidence=ball_confidence,
            tracking_config=config, team_snapshot=team_snapshot, max_frames=args.max_frames,
            progress=report_progress,
            team_progress=lambda message: print(message),
            require_even_dimensions=True,
        )
        report = asdict(summary)
        # Retain the exported field for consumers of the existing JSON summary.
        report['tracking_config']['people_tracker'] = 'botsort'
        final_outputs = dict(zip(('video', 'csv', 'jsonl'), map(str, output_paths[:3]), strict=True))
        report.update(
            input=str(args.input.resolve()),
            detection={
                'profile': detection.profile,
                'people_weights': str(detection.people_weights),
                'people_image_size': detection.people_image_size,
                'people_confidence': people_confidence,
                'people_candidate_confidence': candidate_confidence,
                'ball_weights': str(detection.ball_weights),
                'ball_confidence': ball_confidence,
            },
            outputs=final_outputs,
            team={
                'configuration': {
                    'method': 'siglip_umap_kmeans',
                    'siglip_snapshot': str(team_snapshot),
                },
                'outcome': {
                    'status': summary.team_status,
                    'sample_count': summary.team_sample_count,
                    'cluster_sizes': summary.team_cluster_sizes,
                    'warning': summary.team_warning,
                },
            },
        )
        with summary_path.open('x', encoding='utf-8') as file:
            json.dump(report, file, indent=2, allow_nan=False)
        validate_outputs(staged_paths, summary, final_outputs)
        transaction.publish(staged_paths)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
