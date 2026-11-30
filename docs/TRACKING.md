# Player and ball tracking

The Streamlit dashboard and default tracking CLI use the shared engine in `src/pitchlens/video_processing.py`. It uses [Candidate V2 and SoccerNet-v3D](DETECTION.md#default-video-detection): Candidate V2 runs at 640 pixels with an output threshold of 0.25 and supplies people candidates down to the configured 0.10 low threshold; SoccerNet-v3D runs at 960 pixels with an output threshold of 0.15. The custom ball tracker keeps its 0.25 admission threshold.

The shared engine uses the same effective people confidence floor for clip-wide team sampling and frame inference: the lower of the tracking low threshold and selected people output threshold.

Ultralytics BoT-SORT tracks players, goalkeepers and referees in the shared engine. Each class has its own tracker. BoT-SORT receives the original BGR frame, including on frames with no detections, for sparse optical-flow camera motion compensation (`sparseOptFlow`). ReID is disabled. Association and motion compensation run on the CPU with either detector device. `lap` supplies the assignment solver.

The low candidate floor is 0.10, the first-stage and new-track thresholds are 0.25, and the association threshold is 0.80. Lost tracks are retained for a one-second buffer converted to frames at the source FPS. Score fusion remains disabled. BoT-SORT is the sole people tracker. The run summary records the backend, motion compensation and ReID settings.

When reusing an older tracking JSON, remove its `people_tracker` entry before passing it to `--config`. The same field in the exported JSON summary remains available as fixed metadata.

```powershell
.\.venv\Scripts\python.exe scripts\track_video.py `
  --input 'E:\PitchLensStorage\footage\your-video.mp4' `
  --output 'E:\PitchLensStorage\outputs\new-tracking.mp4' `
  --config configs\tracking.json --device auto
```

The shared CLI writes same-stem `.csv`, `.jsonl` and `.json` sidecars in addition to the MP4. The output directory must exist and support hard links. MP4 output requires even frame dimensions and has no audio. `--device cpu` and `--device cuda` select the inference device. `--max-frames` supports smoke checks. Processing is sequential and exports at the reported source frame rate.

The CLI stages all four files beside the destination and validates them before publishing. It decodes the complete MP4 and checks the CSV, JSONL and summary. Files are published individually without replacing existing paths, with the JSON summary published last. The CLI prints the summary after publication.

The summary field `completion_status` is `complete`, `frame_limited`, or `unverified`. A run that reaches its requested frame limit is `frame_limited`. Completion requires the decoded count to match a declared single-video-stream frame total read by PyAV, with no conflicting OpenCV count. An MP4-family count also requires a valid, non-fragmented movie header. The frame count in a fragmented movie's initial sample table can omit later fragments. If the counts suggest more frames and a seek decodes a later frame, both interfaces report incomplete processing and discard the run. Missing or conflicting totals with inconclusive decoder evidence produce `unverified`. Those results remain available and the dashboard shows a warning. The core-only CLI can still detect an early stop by seeking. Without PyAV it reports `unverified` for an ordinary EOF because its OpenCV count may be inferred from the available data.

If a process exits during publication, rerun the CLI with the same `--output`. It checks the saved file identities and SHA-256 hashes, then finishes the interrupted publication or reports a conflict for review. Keep the `.pitchlens-*.transaction.json` manifest and its staging directory together for recovery. A forced exit before publication can leave an unreferenced `.pitchlens-stage-*` directory. Those files were never published. Recovery handles interrupted processes, and durability after power loss depends on the filesystem.

The summary JSON separates `team.configuration` (method and SigLIP snapshot) from `team.outcome`. The outcome status is `completed`, `setup_failed`, `assignment_failed` or `not_configured`; sample count, cluster sizes and any warning remain available when assignment fails after fitting.

Each JSONL line represents one zero-indexed frame, with `segment`, `camera_cut`, `tracks` and `ball_trajectory`. Tracks have `xyxy` coordinates in original-frame pixels, `class_id`, `track_id`, `confidence`, `observed`, `team` and `tracking_provenance`. Identify people by `(segment, class_id, track_id)` within a video. IDs are class-scoped and each new segment receives a numeric range above the IDs emitted in earlier segments. The new range carries no claim of player identity across shots. Person tracks are emitted when matched to a detection. A temporarily lost person may recover its ID after a gap in the same segment. Class changes can produce a new ID. The custom ball tracker has no persistent person-style ID. Predicted ball positions have `observed: false`, `confidence: null` and `custom_single_ball_tracker_predicted` provenance. Trajectory entries are `[x, y, observed]`. Green denotes observed ball positions and orange denotes extrapolation. The shared engine creates fresh tracker state for each analysis; direct API users must call `reset()` between videos and submit every frame in order at the declared FPS.

The shared CSV contains one row per detector observation plus predicted ball positions. It records `track_id`, `team`, `observed`, `tracking_provenance` and `detection_counted` alongside frame, timestamp, class, confidence and box coordinates. Unmatched detections keep a blank ID and identify why they were not associated. A ball detector observation has `observed: 1`; provenance distinguishes an observation selected by the custom tracker from an unselected candidate (`custom_ball_unselected_detection`). Predicted ball-only rows have `observed: 0` and `custom_single_ball_tracker_predicted` provenance. `detection_counted` separates the current output threshold from lower-confidence observations retained for tracking. The dashboard reports per-class detection instances separately from unique person track counts and ball tracking segments. Team-specific unique player counts use the majority non-unknown team assigned to each track, while detection counts reflect each row's current assignment.

Streamlit and CLI call the same `process_video` implementation. It initializes a new BoT-SORT `Tracker` for each run, fits or loads the per-clip team classifier, sends every decoded frame through detection and tracking, then writes the shared video and sidecar formats. The automatic team classifier assigns outfield players; goalkeeper and referee team fields remain blank. A hard camera cut resets the tracker and team-confirmation history while keeping the fitted clip-wide team prototypes.

The ball starts at the highest-confidence candidate, then uses a constant-velocity prediction and selects candidates using confidence and distance within a frame-diagonal gate. It extrapolates for a bounded time and clears the trajectory when lost.

In the prior two-clip evaluation using cached GSR player detections at 0.25, BoT-SORT produced longer observed tracks and recovered some earlier IDs after overlaps. The review also found an apparent ID swap after a crossing in FCB. False detections can acquire persistent IDs, and occlusion or class changes can fragment tracks. Identity accuracy requires independently annotated footage. The report is at `E:\PitchLensStorage\outputs\tracking-comparison-v1\tracking_evaluation_report.md`.

## Shared-engine end-to-end verification (November 2026)

Streamlit and the default CLI processed both supplied clips with identical model paths, detection thresholds and tracking configuration. For each clip, the browser-downloaded CSV was byte-for-byte identical to the CLI CSV, including boxes, IDs, team values and tracking provenance. Both dashboard videos played in the browser and decoded as H.264 at the full source frame count.

| Clip | Frames | Detection instances (player / goalkeeper / referee / ball) | Unique tracks (player / goalkeeper / referee) | Ball tracker observed / predicted / unselected detections | CLI / Streamlit FPS |
| --- | ---: | --- | --- | --- | ---: |
| `FCB.mp4` | 797 | 15,196 / 316 / 749 / 564 | 106 / 5 / 38 | 430 / 287 / 134 | 8.14 / 8.71 |
| `passes2.mp4` | 762 | 10,269 / 190 / 695 / 663 | 114 / 4 / 18 | 609 / 115 / 54 | 8.07 / 8.53 |

Both runs reported 643 MiB peak PyTorch allocation and 702 MiB reserved on the RTX 2060 SUPER. The clips contained zero detected cuts; cut resets and team reconfirmation are covered by synthetic tests. Team majority assignments left 59 FCB player tracks and 69 `passes2.mp4` player tracks unknown. No independent identity or team ground truth was available, so these runs verify interface parity and output integrity rather than tracking or classification accuracy. Throughput was below the 60 FPS source rate.

## Prior CLI-only BoT-SORT integration verification (historical)

All 203 automated tests passed with `python -B -m unittest discover -s tests`. The default CUDA run on `passes2.mp4` used Candidate V2, SoccerNet-v3D and BoT-SORT with sparse optical flow. It processed all 762 frames without errors, and the 1920 × 1080 MP4 decoded to the full frame count. The JSONL had consecutive frame indices and retained the track and downstream fields. The run emitted IDs for all three person classes, including 353 matched people track records below 0.25 confidence. The clip had no detected camera cuts. Automated tests exercised cut resets.

Processing averaged 7.28 FPS on the RTX 2060 SUPER. The ball was observed on 609 of 762 frames (79.92%), predicted on 115 and absent on 38. Dedicated ball detections, ball tracks, ambiguity flags and trajectories matched the prior detection-integration output frame by frame. The video, JSONL, summary, run log and `verification.json` are in `E:\PitchLensStorage\outputs\botsort-integration-v1`.

## Hard camera cuts

The cut detector compares consecutive 160 × 90 color thumbnails. A substantial appearance change triggers a check for shared scene structure. It compares spatial luminance and chroma and looks for a pan or zoom supported by reversible optical-flow matches across the frame. When a sparse field view has too few corners, a translation check searches the center and edges in both directions and refines the match at OpenCV's interpolation precision. The translated overlap must agree both across the image and at its visible edges. A compact overlay and small accompanying graphics can change without ending the shot when most of the frame agrees and unchanged areas contain distinct two-dimensional features across several quadrants. Multiple large changes remain candidates for a cut. Alignment serves the cut decision. Track positions remain in image coordinates.

In the tracking configuration, `cut_appearance_threshold` defaults to 0.055 and controls the minimum normalized color change examined on textured frames. `cut_threshold` defaults to 0.32 for transitions between two low-detail frames. Keeping `cut_threshold` at 1.0 disables cut detection as before. Existing configuration files can omit the new field.

The first frame of a detected shot starts a fresh tracker for each person class, including new optical-flow history in BoT-SORT, and clears the ball position, velocity, gap counter and trajectory. The cut also clears automatic per-track team evidence and keeps the fitted clip-wide prototypes. A ball track on the cut frame requires a new observation. Gradual transitions, very similar camera angles, fast motion with little common image area, and heavy occlusion can still confuse the detector.

The Foundation audit replay covered eight existing review strips with 201 distinct frame boundaries. The updated tracker found EGYPT 925, MAN 806, and LIV 209 and 358 at the exact incoming frame. The archived tracker missed all four. The updated tracker also left all 197 reviewed non-cut boundaries unflagged, including continuous motion in FCB and the fast MAN close-up after 806. LIV frames 545–726 remained sealed. The review strips are development evidence from four clips and do not establish general cut detection accuracy.

The full 928-frame EGYPT CUDA replay reproduced the archived tracking records before frame 925. The new segment emitted no ball extrapolation on frames 925–927. The verified `EGYPT-verified.mp4`, its JSONL and the artifact verification record are under `runs/camera-cut-v1`. The cut-only recheck after the final review fixes is recorded in `outputs/camera-cut-v1-reviewed-audit.log`.

All 106 project tests passed, including 11 camera-cut tests and a runner-level check of the coordinated resets. GPT-6.2 Sol reviews prompted fixes for sparse and fractional pans, cut sensitivity, broadcast graphics, and misleading overlap on repetitive pitch detail. The final read-only follow-up on `a226d34` independently passed four targeted tests and cleared the two remaining blocking findings. The model and verdict are recorded in `outputs/camera-cut-v1-sol-remediation.log` (session `01a21933-76a2-7002-aed1-d55f28a11372`).

## Automatic team classification

The shared video engine automatically fits SigLIP team prototypes for each analysis. It samples up to 16 evenly spaced source frames within the analysis range, using the configured people detector on a separate capture. Per frame it retains up to 12 high-confidence outfield jersey crops after size, shape and overlap checks. Goalkeepers and referees are excluded. It mean-pools SigLIP vision tokens in batches of eight, fits three-dimensional UMAP with a fixed seed, and fits K-means with two clusters. Cluster means in normalized SigLIP space provide cosine-similarity and margin checks for subsequent track observations. This follows the SigLIP, UMAP and K-means fitting sequence from the [Roboflow Sports reference](https://github.com/roboflow/sports/blob/main/sports/common/team.py).

The two cluster identities are fixed for the analyzed clip, including across camera cuts. Uncertain observed players can supply new crops at least 12 frames apart. Two agreeing observations must pass the confidence and margin checks before the team is cached for that track. Camera cuts clear track evidence and retain the same clip-wide identities. In JSONL, Team A is `team: 1`, Team B is `team: 2`, and unknown is `team: null`. The default video displays Team A in blue, Team B in magenta and unknown players in grey. Goalkeepers, referees and balls remain unknown. Team identities are arbitrary across clips.

The model is [`google/siglip-base-patch16-224`](https://huggingface.co/google/siglip-base-patch16-224), revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`, Apache-2.0. The verified Safetensors checkpoint is 812,672,320 bytes with SHA-256 `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`. The local copy and its two configuration files are in `E:\PitchLensStorage\models\pretrained\siglip-base-patch16-224`. [Official weight metadata](https://huggingface.co/google/siglip-base-patch16-224/blob/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed/model.safetensors)

The existing environment already had PyTorch 2.11.0, Transformers 5.24.1, UMAP 0.6.0, scikit-learn 1.9.1 and Pillow 13.0.0. The `teams` packaging extra records the added direct dependencies. The offline encoder in `src/pitchlens/siglip_encoder.py` handles preprocessing, vision inference and embedding normalization on the selected detector device. The classifier in `src/pitchlens/automatic_team.py` uses it for clip fitting and track assignment. UMAP and K-means run on the CPU. `--siglip-snapshot` overrides the local directory. `--storage-root` changes the root for the standard model location. If team setup fails, the shared engine reports the error and exports unknown teams.

Similar kits, lighting changes, partial bodies, detector class errors and ID switches can lead to wrong or unknown assignments. The clip must show both teams clearly enough for fitting. Fixed track assignments can preserve an error until a new track is created. This mode does not infer club names.

### Integration verification

All 208 automated tests passed. The `passes2.mp4` CUDA smoke test fitted 166 crops in clusters of 102 and 64. The output MP4 decoded to all 762 frames, both team colors were visible, and the JSONL preserved the existing track schema. Player and ball tracking fields matched the BoT-SORT integration run frame by frame with `team` omitted. The ball was observed on 609 frames (79.92%). A separate CPU check produced a finite 768-dimensional SigLIP embedding.

Manual review covered 18 outfield crops, six spaced across the tracked players from left to right at each of frames 45, 355 and 645. Team A corresponded to the black-and-white kit and Team B to the red kit on this clip. The review found 16 correct assignments, zero incorrect and two unknown. The sample includes repeated players and provides a limited visual check.

The frame loop averaged 8.18 FPS on the RTX 2060 SUPER. Team model loading and clip fitting took 20.98 seconds before the loop. Online team assignment took 2.13 seconds across all frames. PyTorch peaked at 643.48 MiB allocated and 704 MiB reserved. The annotated MP4, JSONL, run summary, verification JSON and manual-review crops and results are in `E:\PitchLensStorage\outputs\team-classification-integration-v1`.

### Historical LAB classification

The historical LAB classifier sampled the central torso, masked likely grass and skin, and clustered smoothed per-track LAB medians. It expired inactive tracks and tried to match new cluster centroids to the previous teams after a refit. Dark, ambiguous or distant observations could stay unknown. Camera cuts reset the classifier, and goalkeepers received no team labels. Commit `d0d3a57` retains the implementation and tests. [Historical evaluation](PROGRESS.md#assisted-siglip-implementation-and-limited-verification)

Other players, background, lighting, ID switches and similar kits could confuse the heuristic. Green or skin-colored shirts could be filtered out, and a poor early split or refit could assign the wrong team. General accuracy remained unmeasured.

### Historical assisted team classification

Commit `0c1371909400cdba9e90f428219ed705bf28476b` preserves the last implementation of the manual assisted mode and its CLI options. The reference JSON used non-empty `"1"` and `"2"` arrays of representative player crop paths relative to the JSON file. The local snapshot supplied the model and processor configuration. Team labels came from the supplied references.

The assisted mode batched embeddings every ten frames per player track, smoothed them per track, and left players unknown until at least two observations supported a sufficiently similar and separated prototype. These thresholds were starting values, not calibrated probabilities. It cleared track history on cuts and retained the supplied team prototypes. Goalkeepers and referees received no team labels. Poor references, tracking ID switches, small crops, occlusion, atypical lighting and false player detections could produce incorrect labels. Review the reference crops and exclude evaluation frames when reproducing measurements. [Historical evaluation](PROGRESS.md#assisted-siglip-implementation-and-limited-verification)
