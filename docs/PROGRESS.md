# Development progress

PitchLens detects players, goalkeepers, referees and the ball, tracks people and the ball, and classifies the two teams automatically. Streamlit and the CLI use the same engine in `src/pitchlens/video_processing.py`. Ground-truth tracking and team-classification accuracy remain unmeasured.

## Task 10 integration verification

- Task 09 was committed separately as `4f3ea2a3418f0ba0b0a2f143d92b7d5d5ef3abc4` and verified on `origin/refactor/shared-tracking-engine`. The existing virtual environment discovered and passed all 166 tests, with zero failures or skips. The CUDA resume smoke test exercised setup only. Compilation, production imports, both CLI help commands and `pip check` passed.
- The transaction suite passed all 20 tests, including recovery on the next invocation after a separate process exited following its first publication. It also verified validation, hash and ownership checks, rollback, conflicts and cleanup. A CLI rerun against the completed output set refused the collision, and all four artifact hashes stayed the same.
- The original `E:\PitchLensStorage\footage\passes2.mp4` decoded all 762 frames at 1920 × 1080 and approximately 59.99 FPS (12.70 seconds). Both interfaces used CUDA on the RTX 2060 SUPER, the local Candidate V2 people checkpoint (640 pixels, 0.25 confidence), the local SoccerNet-v3D ball checkpoint (960 pixels, 0.15 confidence), BoT-SORT with sparse optical flow and ReID disabled, the custom ball tracker, and the local SigLIP snapshot with UMAP and K-means. The CLI completed in 122.94 seconds overall, with 89.84 seconds in its frame loop. The actual Streamlit upload and analysis in Chrome showed model loading, team fitting, frame progress through 762 and completion. The browser observed 115.08 seconds from the first progress message to completion, with 91.38 seconds reported for the frame loop. Both native downloads worked, and the original and annotated videos played in Chrome with no media or uncaught page errors.
- Both CSVs were byte-for-byte identical across 13,713 data rows (2,071,932 bytes, SHA-256 `b9dfb1e2be32a47385bab73594ff9d0ec59579778fb10ba7617e788a6d69e109`). They recorded 10,269 player, 190 goalkeeper, 695 referee and 663 ball detection instances. The displayed counts matched the CLI summary and CSV, including 114 player, four goalkeeper and 18 referee tracks. Team A, Team B and Unknown accounted for 5,290, 3,634 and 1,345 player detection instances and 21, 24 and 69 player tracks by majority vote. The CLI recorded 609 observed and 115 predicted ball frames across four tracking segments.
- The CLI published its MP4, CSV, JSONL and summary JSON. The JSONL contained 762 sequential frame records, and the summary referenced the final output paths. The approved Streamlit interface provides CSV and MP4 downloads plus dashboard statistics and visualizations. JSONL and summary JSON are CLI outputs.
- Both annotated MP4s decoded all 762 frames at 1920 × 1080 and approximately 59.99 FPS. The CLI used MPEG-4 Part 2 and Streamlit used H.264. Contact sheets at frames 0, 43, 74, 96, 190, 381, 570, 753 and 761 showed matching overlays, with mean absolute pixel differences of 1.21–2.14 per channel on a 0–255 scale. Several IDs persisted across the crowded frames 40–46 and 752–761. In frames 73–76 the ball tracker bridged a short gap and reacquired the ball. Its prediction at frame 96 visibly led the ball. The sampled team colors generally followed the kits, with gray Unknown boxes. At frame 570 the visible goalkeeper and referee were both labeled as players. These observations do not measure class or tracking accuracy.
- Both interfaces reported zero camera cuts. The largest consecutive-frame changes in the source at frames 95, 251, 336, 457 and 640 showed continuous play and camera panning. Real-footage cut resets remain unverified. Synthetic cut and reset tests passed.
- The repository audit found one shared processing engine and one production team palette. It found no active legacy profile or CLI selection, ByteTrack selection, LAB classification, discontinued analytics integrations or removed annotation hooks. Evidence and generated files are outside Git under `E:\PitchLensStorage\outputs\task10-final-verification-54gphra6`. The approved product is detection, tracking and automatic teams in the CLI and dashboard. Calibration, pitch mapping, movement statistics, possession, pass and shot detection, and heatmaps remain outside that scope.

## Final engineering corrections

- The shared engine reports completion, an intentional frame limit, or unverified source completeness. Corroborated early stops fail before CLI publication or dashboard results. The standalone annotator now stages and publishes all three artifacts through the existing no-clobber transaction.
- Both approved inference checkpoints matched their recorded SHA-256 hashes and initialized under Ultralytics 8.4.218 with `weights_only=True`. All three production launchers require that loading policy. Dashboard samples follow the resolved storage root, and Foundation inventories label the existing budget fields as subset-specific.
- All 184 automated tests passed with no failures or skips. Compilation, dependency and import checks, both CLI help commands, and configuration parsing passed. Verification used synthetic clips and production checkpoint initialization. The existing full-footage evidence remains the Task 10 run.
- The PL-01 follow-up preserved the three decoded frames of an AVI with stale metadata and reported `unverified`. The shortened fragmented MP4 also reported `unverified` in the tracking CLI with and without PyAV. A seek that decodes a later frame remains grounds to reject incomplete analysis. The Windows fixtures use OpenCV's MJPEG writer and PyAV's bundled H.264 encoder. All 186 tests passed with no failures or skips.
- The fragmented MP4 regression now covers a positive initial sample-table count. Removing the later fragment from a six-frame clip left three frames and the original `mvex` declaration. Both CLI modes published `unverified`, and Streamlit retained the three-frame result with its warning. All 188 tests passed with no failures or skips.

## Dependency and tracking configuration cleanup

- Declared Pillow 13.0.0 in the `teams` extra for SigLIP preprocessing. Added `research` with PyYAML 6.0.4, Requests 2.34.2 and urllib3 2.8.0 for the dataset and research utilities. All pins match the existing environment. The six core pins remain identical in `pyproject.toml` and `requirements.txt`.
- `requirements-dev.txt` selects all three extras through `-e .[dashboard,teams,research]`. README.md documents the core, optional and development installations and retains the Windows CPU and CUDA wheel instructions.
- Added `cut_appearance_threshold: 0.055` to `configs/tracking.json`. It matches the existing `TrackingConfig` default. A direct check confirmed that the dashboard and the shared CLI load the same tracking values as before.
- All 166 tests passed, including the setup-only CUDA resume test. There were no failures or skips. `pip check` passed. Verification used the existing virtual environment without installing packages.

## Annotation and detection simplification

- Removed the standalone annotator's unused `before_draw`, `original_writer` and `colors` hooks, along with `BoxAnnotation`, `PreDrawCallback` and the custom label helper. The `on_frame` callback still supplies the contact sheet. The shared engine's original-video writer remains in use for dashboard previews.
- The annotator and shared engine now require dedicated ball detections. Combining detections discards general-detector ball boxes, keeps the other detections in order and appends dedicated results. The tracking overlay in `video_processing.py` is the single source of team colors. The dashboard error and README refer to the production detection settings.
- Updated `app.py`, `README.md`, `src/pitchlens/{ball_detector,dashboard_analysis,video_annotation,video_processing}.py`, `tests/{test_ball_detector,test_dashboard}.py` and this progress log. CLI arguments, transactional publishing and export schemas were preserved.
- All 64 focused tests passed. Full discovery found 166 tests, with 165 passing, zero failing and one CUDA resume smoke test skipped to avoid trainer setup. On two synthetic frames, annotation pixels, callback data and counts matched the prior revision exactly. The tests also checked contact sheets, release of OpenCV resources, and Team A, Team B and Unknown colors. Compilation, imports, both CLI help commands, `pip check`, repository searches and `git diff --check` passed. Verification used synthetic footage.

## Single production detection configuration

- Removed the legacy and GSR inference profiles and `--detector-profile`. The dashboard, tracking CLI and standalone annotator share Candidate V2 at 640 pixels and 0.25 confidence and SoccerNet-v3D at 960 pixels and 0.15 confidence. The annotation utility retains independent checkpoint and inference overrides. Its `--weights` option changes only the people checkpoint. Existing JSON profile fields still report `final` for compatibility.
- Updated `configs/detection.json`, `app.py`, both video scripts, the shared detector settings and loader, detector and dashboard tests, and the detection, ball model and progress guides. No files were deleted. GSR dataset preparation, training configuration, safeguards and research records remain intact. The tracking CLI and dashboard still use the same processing engine.
- All 54 targeted tests passed. Full discovery found 164 tests, with 163 passing, zero failing and the CUDA resume smoke test skipped to avoid trainer setup. Compilation, imports, CLI help and argument rejection, GSR preparation and training entry points, `pip check` and `git diff --check` passed. A CUDA annotation smoke test used the existing checkpoints and decoded all three output frames. This smoke test verifies loading and output, with accuracy and longer footage outside its scope.

## Transactional CLI output publication

- The CLI writes the MP4, CSV, JSONL and JSON summary in a temporary directory beside the requested output. It decodes the full MP4 and validates the tabular exports and summary before publishing. Output names, schemas and the shared processing engine are unchanged.
- The CLI records staged and final paths, file identities, sizes and SHA-256 hashes before publishing with no-clobber hard links. A rerun with the same output can finish a pending publication or clean up a completed one. Conflicts stop recovery and preserve existing files. The JSON summary is published last.
- The virtual environment discovered 158 tests. Of those, 157 passed, zero failed and the CUDA resume smoke test was skipped by hiding CUDA to avoid trainer setup. The 20 transaction tests cover staging, artifact validation, collision protection, rollback and interrupted cleanup. A separate process exited after publishing the MP4, and the next CLI invocation recovered the remaining files without loading detectors. Compilation, `pip check`, CLI argument and shared entry-point checks, and `git diff --check` passed.

## Removal of discontinued research

- Removed the calibration, pitch mapping, movement, possession and pass-detection code, their exclusive helpers, evaluation scripts, tests and detailed documentation. The active detection, tracking, team classification and shared video-processing code was unchanged. BoT-SORT still uses sparse optical flow, and camera cuts still reset tracking state.
- The Foundation Reliability audit retains all five detection registrations and their integrity and leakage checks. The two calibration-only registrations were removed. The GSR safeguard still reads their archived fingerprints, and external datasets, footage and model artifacts were left in place.
- The virtual environment discovered 138 tests. Of those, 137 passed, zero failed and one CUDA resume smoke test was skipped by hiding CUDA for that run to avoid trainer setup. Compilation, all ten application imports, both detection candidate entry points, `pip check`, repository searches and `git diff --check` passed. The audit regression used a synthetic ZIP, and the existing application tests covered tracking, team assignment and shared exports.

## Single tracking CLI and BoT-SORT backend

- Removed the legacy CLI, ByteTrack selection and LAB team classification. The CLI and Streamlit both use `process_video()` with BoT-SORT, the custom ball tracker and automatic SigLIP/UMAP/K-means teams. The remaining tracking thresholds and export schemas were preserved. The JSON summary still reports the runtime backend and retains `tracking_config.people_tracker` as fixed output metadata for existing consumers.
- The full virtual-environment discovery run found 243 tests. Of those, 242 passed, zero failed and one CUDA resume smoke test was skipped by hiding CUDA for that run to avoid trainer setup. Compilation, the six module imports, CLI help and obsolete-option rejection, repository searches and `git diff --check` passed.
- CUDA inference on the same 96-frame excerpt of `passes2.mp4` through the CLI and Streamlit AppTest produced byte-for-byte identical CSVs. Both processed all 96 frames and produced readable MP4s. Team A, Team B and Unknown all appeared. The CLI also wrote 96 JSONL records and the existing JSON summary. The smoke check used the installed checkpoints and temporary outputs.

## Obsolete outfield-only tracker removal

- Removed the obsolete outfield-only player association class and its four dedicated tests. At that revision, BoT-SORT powered the shared engine and ByteTrack was still selectable in the legacy CLI. A source comparison confirmed that the class deletion was the only production change.
- Transferred the camera-pan and partial-overlap test to `Tracker` and strengthened the detection-index check for stable class-scoped IDs across reordered player, goalkeeper and referee detections. The ball prediction and camera-cut reset regressions passed.
- The virtual environment discovered 262 tests. Of those, 261 passed and the CUDA resume smoke test was skipped by hiding CUDA for the test run to avoid trainer setup. All 64 project Python files compiled. Tracking, Streamlit and CLI imports passed, both people-tracking backends instantiated, and the repository search and `git diff --check` passed.

## Shared SigLIP encoder extraction

- Moved the offline SigLIP encoder, crop preprocessing and embedding normalization into `src/pitchlens/siglip_encoder.py`. Automatic team classification imports the encoder and normalization directly. It still uses mean-pooled SigLIP embeddings, UMAP and K-means, clip-wide prototypes and BoT-SORT outfield IDs.
- Removed the manual assisted classifier, its legacy CLI options and its packaging extra. The legacy modes still available at that revision kept the existing JSON summary schema, with `team_references` set to null. [Historical assisted mode](TRACKING.md#historical-assisted-team-classification)
- The project virtual environment passed all 264 non-training tests, including encoder preprocessing and validation, automatic team assignment and shared-engine fallbacks. The CUDA resume smoke test was excluded because it runs training. All 64 project Python files compiled. Import checks, `pip check`, `git diff --check` and the repository search for obsolete imports passed.
- With the installed local snapshot and network access disabled for model loading, nine synthetic crops produced finite, unit-normalized, 768-dimensional float32 embeddings that matched the pre-refactor CPU results exactly.
- CUDA runs through the default CLI and Streamlit AppTest processed all 762 frames of `passes2.mp4`. Both fitted clusters of 102 and 64 crops and exported byte-for-byte identical CSVs. The new CLI reproduced every archived JSONL record and CSV team value. The archived CSV used tracker-refined boxes for matched observations. The reviewed integration commit `0c13719` switched those observations to detector boxes. All 11,368 differing archive CSV boxes matched the tracker boxes in the new JSONL.

## Shared Streamlit and CLI processing engine

- This integration moved the dashboard and default `scripts/track_video.py` path to the same processing engine. Each analysis creates fresh BoT-SORT and ball-tracker state, uses sparse optical-flow camera compensation with ReID disabled, and applies the clip-wide SigLIP/UMAP/K-means team prototypes. Detected cuts reset tracker and team-confirmation history while keeping the fitted prototypes. The legacy CLI path still existed at this milestone.
- Candidate V2 people detections use a 0.25 output threshold and a 0.10 tracking-candidate floor; SoccerNet-v3D uses a 0.15 output threshold. The custom ball tracker admits observations at 0.25. People IDs are emitted for players, goalkeepers and referees. Only outfield players receive team assignments; unknown assignments remain possible.
- Full CUDA runs used the same models, configuration and 0.25/0.15 UI thresholds for both interfaces. Each browser CSV was byte-for-byte identical to its CLI CSV, including per-frame boxes, IDs, team values and ball provenance. The downloaded H.264 browser videos played and decoded at the full source frame count.

| Clip | Frames | Detection instances (player / goalkeeper / referee / ball) | Unique tracks (player / goalkeeper / referee) | Ball tracker observed / predicted | CLI / Streamlit FPS |
| --- | ---: | --- | --- | --- | ---: |
| `FCB.mp4` | 797 | 15,196 / 316 / 749 / 564 | 106 / 5 / 38 | 430 / 287 | 8.14 / 8.71 |
| `passes2.mp4` | 762 | 10,269 / 190 / 695 / 663 | 114 / 4 / 18 | 609 / 115 | 8.07 / 8.53 |

- Both clips reported zero camera cuts, so the full runs did not exercise a real cut. Synthetic tests verify that a cut clears tracking and team confirmation and reconfirms the same teams from retained prototypes. The exported CSV distinguishes selected ball observations, predicted ball positions and unselected detector candidates: FCB had 430 / 287 / 134; `passes2.mp4` had 609 / 115 / 54.
- The RTX 2060 SUPER reported 643 MiB peak PyTorch allocation and 702 MiB reserved in both interfaces. These values are PyTorch allocator peaks, not total device memory. Processing averaged about 8–9 FPS, below the source rate. Automatic team assignment by majority assigned 25 Team A, 22 Team B and 59 unknown player tracks in FCB, and 21 Team A, 24 Team B and 69 unknown tracks in `passes2.mp4`. These assignments are not accuracy measurements.
- The dashboard reports detection instances separately from unique person tracks. Team-specific unique track totals use the majority non-unknown assignment across each track; detection charts use each observation's current assignment.
- Crash-recovery verification originally passed 259 tests before independent-review fixes. After all review fixes, 265 current tests passed, including shared-engine, CLI, team-sampling and Streamlit regressions. The full run excluded `test_cuda_resume_smoke_with_disposable_synthetic_checkpoint`, which performs CUDA training; this task did not run that training test. The shared engine passes the same effective people confidence floor to team sampling and frame inference. `compileall` and `git diff --check` also passed. Test fixtures use temporary files; no project checkpoint or dataset was changed.

## Historical dashboard team-classification prototype (superseded)

## Automatic SigLIP teams in the local dashboard

- The dashboard caches the offline SigLIP encoder and fits clip-wide prototypes per analysis. One outfield-only ByteTrack instance associates the original player boxes. Cut handling resets association and confirmation while retaining prototypes. The dashboard and CSV share the same team assignments, and team failures fall back to detection with unknown players.
- The full `FCB.mp4` Chrome run processed and exported all 797 frames. Both downloads worked, and all 16,825 CSV rows matched the detection-only baseline exactly in the original fields. Team counts were 7,666 A, 5,486 B and 2,044 Unknown, giving 86.55% assignment coverage. Chrome played the silent H.264 export, and all exported frames decoded. The clip triggered zero hard cuts. A three-shot synthetic dashboard test verified both reset and team reconfirmation across two cuts.
- On the RTX 2060 SUPER, cold encoder access took 6.337 seconds, team preparation took 59.70 seconds, and the frame loop took 62.43 seconds at 12.77 FPS. The browser run took 133.28 seconds overall. Device-wide GPU memory peaked at 2,694 MiB in 250 ms samples. The focused suite passed 78 tests. Coverage measures how many observations received a label. Ground-truth classification accuracy remains unmeasured.
- A separate Streamlit rerun on a 36-frame fixture retrieved the warm encoder in 0.20 ms and fitted fresh prototypes in 2.85 seconds.

## Historical local object-detection dashboard prototype (superseded)

- Implemented a local Streamlit page for video upload or configurable samples, independent people and ball thresholds, progress, side-by-side playback, four detection instance counts, three inference-driven charts, and MP4 and CSV downloads. Both the dashboard and the CLI use the shared annotation loop with the existing `final` checkpoints. The dashboard caches the models and encodes silent H.264 with PyAV. [Launch and configuration](../README.md#local-detection-dashboard)
- Chrome verified an invalid upload, the full `FCB.mp4` upload, progress, chart rendering, actual annotated video playback and both downloads. The RTX 2060 SUPER processed 797 frames at 1920 × 1080 in 63.08 seconds (12.63 processing FPS). The downloaded H.264 video decoded all 797 frames. The CSV contained 16,825 records and matched the dashboard totals of 15,196 players, 316 goalkeepers, 749 referees and 564 balls. All four classes appeared together in 139 frames.
- Selecting `FCB.mp4` from the sample menu reproduced the counts. A control rerun retained the result, and clearing the source cleaned up its outputs. The requested regression modules passed 53 tests, the dashboard passed six targeted tests, and the existing CLI wrote its video and sidecars in a CUDA smoke run.
- The app is intended for offline analysis of short clips. Codec support depends on the decoder, and export timing uses the nominal source frame rate.

## Automatic team classification upgrade

- This upgrade introduced SigLIP embeddings with UMAP and two-cluster K-means. Track assignments use fixed clip-wide Team A and Team B identities and allow unknowns. The earlier LAB classifier was still selectable at this milestone. [Model and usage](TRACKING.md#automatic-team-classification)
- All 208 tests passed. The CUDA smoke test exported all 762 `passes2.mp4` frames at 8.18 processing FPS after 20.98 seconds of team setup. Player and ball tracking fields matched the prior verified output. Manual review of 18 outfield crops found 16 correct, zero incorrect and two unknown. [Smoke-test results and limitations](TRACKING.md#integration-verification)

## BoT-SORT people tracking integration

- BoT-SORT became the default people tracker, with sparse optical-flow camera compensation and ReID disabled. ByteTrack was still selectable at this milestone. The integration preserved tracking thresholds, the ball tracker and camera-cut resets.
- All 203 automated tests passed. The default `passes2.mp4` run processed and exported all 762 frames at 7.28 processing FPS. It emitted IDs for all person classes and observed the ball on 609 frames (79.92%). Ball output matched the prior integration on every frame. The smoke test verifies pipeline behavior. Identity switches remain possible and identity accuracy is unmeasured. [Configuration and smoke-test evidence](TRACKING.md#bot-sort-integration-verification)

## Final detection pipeline integration

- Candidate V2 became the default people detector at 640 pixels and 0.25 output confidence. SoccerNet-v3D became the default ball detector at 960 pixels and 0.15 confidence. Both local checkpoint hashes matched the recorded values. ByteTrack used a 0.10 candidate floor in this integration, and ball tracker admission remained 0.25. [Configuration, paths and hashes](DETECTION.md#default-video-detection)
- All 200 automated tests passed. On `passes2.mp4`, the default run processed all 762 frames at 10.25 processing FPS with PyTorch peaks of 282.84 MiB allocated and 316 MiB reserved. The annotated MP4 decoded fully and all four class IDs appeared in tracking output. All 609 observed ball tracks matched dedicated ball detections, and 335 tracked people records used sub-0.25 detections. [Smoke-test evidence](DETECTION.md#integration-verification)
- Candidate V2 was selected for its player results on Crystal Palace–Arsenal and IFAP. Goalkeeper and referee recall on IFAP remain 18.8% and 28.8%, respectively, at confidence 0.25. The integration check verifies tracking compatibility on this clip.

## SoccerNet GSR 2025 player-detection data

- Acquired and verified a separate three-class YOLO subset using HTTP ranges. It contains 3,942 original frames across 164 sequences and nine matches. The official match-independent train, validation and test splits contain 3,107, 417 and 418 images respectively.
- Dataset requests used 1,521,239,318 payload bytes. Screening excluded 258 similar frames within their official splits and found no cross-split or archived reference image candidates. An annotated visual sample exposed an apparently unlabeled partial player, and the corpus covers three training matches from one league. All 197 automated tests passed. Retraining awaits developer approval. [Dataset preparation and verification](SOCCERNET_GSR_DATASET.md)

## Foundation Reliability dataset audit

- Audited five detection exports. Their archive CRC checks passed, and the newly extracted files were verified against their ZIP entries.
- The original audit recorded 926,862,224 bytes across seven ZIPs. That historical total remains in the cumulative download ledger, including the two archives outside the current audit.
- The published object detection splits share source groups. The Football Player Referee and Goalkeeper export also shares 261 source frame IDs with Football Players Detection v10. SoccerNet Calibration 2023 validation remains isolated from training and model selection.
- Detailed audit reports, per-image evidence and reproducible checks are in `E:\PitchLensStorage\outputs\dataset-audit-v1`. Detection Candidate v2 passed the annotation gate, trained through epoch 40 and reached 78.90% mAP50 and 50.82% mAP50–95 on corrected development validation at 960 pixels. Production and the reserved evaluations remain unchanged pending architectural review. [Candidate v1](DETECTION_CANDIDATE_V1.md) · [Candidate v2](DETECTION_CANDIDATE_V2.md)

## SoccerNet-v3D dedicated ball detector

- The original evaluation added opt-in dual-model CUDA inference using SoccerNet-v3D YOLO11l for the ball and the original PitchLens YOLO26s for people. The official checkpoint loaded using Ultralytics safe loading, and all 186 automated tests passed at that stage.
- The earlier four-clip evaluation showed mixed ball coverage. On four new paired short passing clips, SoccerNet improved observed ball coverage and continuity in every clip. Pooled coverage rose from 40.7% to 83.7%. SoccerNet reached 76.2% observed coverage on the long validation clip. The developer's video review also found better ball tracking. [Passing-clip evaluation](SOCCERNET_BALL.md#passing-clip-evaluation)

## Initial video check

- Processed the supplied Inter–Ajax U19 WebM with the existing checkpoint, CUDA, 960-pixel input and confidence 0.25. The 1280 × 720 source and generated MP4 each decoded to 390 frames at 24 FPS; source metadata reported 391 frames. Processing took 13.89 seconds (28.08 FPS including decoding, inference, drawing and encoding). The MP4 has no audio track.
- The detector produced ball detections in 91 frames. This is not ball recall: the video has no ground-truth annotations. Representative frames showed generally plausible player boxes, some overlapping or missed detections, a small ball, and substantial spectator occlusion near the end. No tracking or temporal identity checks were performed.
- The 248 images excluded from the final processed dataset comprise 244 held-out augmented images, two exact-duplicate images, and two previously inspected test frames. These categories are disjoint in the final preparation report.

## Delegated development workflow

- The project owner authorized autonomous execution of the complete detection feature, including compatible free dependencies, dataset preparation, local training, testing, documentation, and verified milestone commits and pushes.
- Work stays within the approved scope and $0 budget. The current cumulative dataset download limit is 4.5 GB excluding pretrained model weights. External data paths remain configurable. Raw datasets, model weights and generated experiments remain outside Git.
- The detection baseline is implemented and evaluated on frames, with material accuracy and dataset limitations documented below. Tracking and team classification were subsequently authorized.

## Completed setup

- VS Code workspace created.
- Codex CLI installed and configured.
- `AGENTS.md` created, reviewed, and recognized.
- Local Git repository initialized.
- `.gitignore` created, corrected, and verified.
- Initial Git commit and GitHub push completed.
- Project folder structure designed and approved.
- Initial project structure and foundational documentation created, reviewed, and verified.

- Python environment setup completed and verified.
  - The `.venv/` interpreter reported Python 3.13.7 and confirmed it was running inside the virtual environment.
  - `pip --version` reported pip 25.2 from `.venv/`.
  - `git check-ignore` matched the `.venv/` rule, and `git ls-files` found no tracked files under `.venv/`.

## Completed and verified hardware and dependency setup

- Hardware assessment completed. PyTorch recognized the NVIDIA RTX 2060 SUPER and reported CUDA availability.
- External storage preparation and installation cache and temporary storage configuration completed and verified.
- PyTorch `2.11.0+cu128` and TorchVision `0.26.0+cu128` installed and verified in `.venv/`.
- PyTorch matrix multiplication was verified on both the CPU and the NVIDIA GPU using CUDA.

## Completed and verified package setup

- Package configuration reviewed and approved.
- PitchLens `0.1.0` installed successfully in editable mode.
- Python successfully imported `pitchlens` from `src/pitchlens/`.
- `python -m pip check` reported no broken requirements in `.venv/`.

## Completed and verified YOLO26 dependency setup

- Ultralytics `8.4.218` and its required dependencies were installed in `.venv/`. The `YOLO` API imported successfully and loaded the bundled YOLO26s detection configuration from YAML.
- PitchLens `0.1.0` still imported from `src/pitchlens/`, and `python -m pip check` reported no broken requirements after installation.
- PyTorch `2.11.0+cu128` and TorchVision `0.26.0+cu128` were preserved. PyTorch detected CUDA 12.8 on the NVIDIA GeForce RTX 2060 SUPER, and matrix multiplication returned the expected result on both CPU and GPU.

## Detection dataset acquisition and inspection

The two manually downloaded YOLO26 exports in Windows Downloads total 136,835,956 bytes, below the original 1 GB limit at acquisition. Both archives passed CRC validation, every image decoded successfully, and every image had a nonempty label file. No orphaned label files were found.

| Export | ZIP bytes | Extracted bytes | Extracted files | Train / validation / test | Image resolution |
| --- | ---: | ---: | ---: | --- | --- |
| Football Players Detection v10 | 71,896,874 | 72,158,240 | 627 | 250 / 43 / 19 | 312 at 1920 × 1080 |
| Football Object Detection v1 | 64,939,082 | 65,312,489 | 2,303 | 1,000 / 100 / 50 | 1,150 at 640 × 640 |

- Football Players Detection v10 contains 7,454 bounding boxes. Source IDs and counts are `0: ball` (272), `1: goalkeeper` (235), `2: player` (6,229), and `3: referee` (718). One referee box extends less than one pixel past the image edge. The export reports no preprocessing or augmentation. [Roboflow version 10](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/10).
- Football Object Detection v1 contains 28,275 bounding boxes and 506 polygons. Source IDs and counts are `0: ball` (977 boxes), `1: corner` (961 boxes), `2: goal` (506 polygons), `3: goalkeeper` (760 boxes), `4: player` (22,964 boxes), and `5: referee` (2,613 boxes). The ZIP retains all three byte-identical `data.yaml` entries. One copy was extracted to their shared path without overwriting. Roboflow applied auto-orientation, resized to 640 × 640, and added crop augmentation. [Roboflow version 1](https://universe.roboflow.com/football-detect/football-object-detection/dataset/1).
- Image SHA-256 checks found three exact duplicate groups in v1. All were within individual splits. No exact image matches were found between splits or between exports.
- Extraction is complete in `football-players-detection-v10` and `football-object-detection-v1` under `E:\PitchLensStorage\datasets\raw`. SHA-256 comparisons matched all 2,930 extracted files to their ZIP entries and reconfirmed both original ZIPs in Downloads. Recounts matched the original split, image resolution, and annotation totals. The external folders are outside any Git worktree, and Git ignored all corresponding paths under the repository's `data/raw/`.

## Detection dataset preparation and splitting — revised and verified

- Prepared both exports without modifying raw data. The v1 export contains variants of 242 v10 frames, rather than independent frames. A closer visual review found shared stadiums across the first split. The revised grouping conservatively joins the 15 source prefixes into six visually identified stadium groups; the exact original matches are not identified in the exports.
- Audited 1,462 input images and annotations. Removed 961 corner boxes and 506 goal polygons, clipped one sub-pixel edge overflow, found three exact duplicate groups and no duplicate annotation lines. Two duplicate images were removed from training and the remaining duplicate was among excluded held-out augmentations.
- The revised split assigned 241 training, 44 validation and 27 test original frames. Two test-group frames were inadvertently used in an earlier detector smoke check and are excluded from final scoring, leaving 25 test images. Training also contains augmented copies, for 1,145 total training images; validation and test contain original images only. Excluded 244 held-out augmentations. Each split contains all four classes, and no known stadium group, frame ID or exact image hash crosses splits.
- Revised training class counts are 22,871 player, 829 goalkeeper, 2,606 referee and 965 ball boxes. Of 272 original ball boxes, 270 are under 8 pixels wide and high when scaled to a 640-pixel input. The final test set contains 25 correlated frames from one stadium, including five goalkeeper and 21 ball boxes; this sharply limits generalization claims.
- Two independent preparations of the final version produced identical manifests and reports. SHA-256 checks verified every retained source image, processed image and saved label. Earlier manifests recorded LF-normalized label hashes rather than the Windows file bytes; version 4 corrects that checksum issue. Dataset details and commands are documented in [DETECTION.md](DETECTION.md).

## Detection training and evaluation — baseline verified on frames

- Official pretrained `yolo26s.pt` downloaded locally; SHA-256 `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b`. It is excluded from Git.
- A fresh one-epoch CUDA smoke test on 57 training images and 44 validation images from the revised split completed with finite losses and metrics, AMP enabled, automatic batch size 12, and peak PyTorch allocated GPU memory of 3,520,646,656 bytes. The smoke results are not model performance claims.
- The first 640-pixel baseline was stopped after 11 epochs when the split leakage risk was discovered. Its artifacts are preserved but ineligible for final evaluation. The revised baseline started from the original pretrained weights, trained for 81 epochs and stopped with patience 20; epoch 61 was the best validation checkpoint. Auto-batch selected 12, and the auto optimizer selected AdamW. Peak PyTorch training allocation was 3,703,108,096 bytes and peak reserved memory was 4,227,858,432 bytes.
- Validation comparisons selected 960-pixel inference before the final test. On the 25-image held-out test, fixed-threshold macro precision was 83.63%, recall 69.94%, mAP50 81.24% and mAP50–95 55.61%. Per-class AP50 was player 98.64%, goalkeeper 61.36%, referee 90.11% and ball 74.87%. Ball recall was 13/21 at 0.25 confidence, with three false ball detections. Twenty-one of 54 referee boxes were classified as players.
- The 960-pixel GPU benchmark measured 54.06 FPS over 50 repetitions of a validation frame, excluding file I/O and video decoding. CPU and CUDA inference on a 1920 × 1080 validation frame both returned 26 detections with valid original-frame coordinates; empty results and invalid input handling were verified. All 16 automated tests passed. These checks do not establish video performance.
- The baseline used `detection-v2`; the final scoring dataset was `detection-v4`, which excludes only the two previously inspected test frames and corrects the label hashes. All training and validation images and labels were compared byte-for-byte across versions and matched. No final model or threshold was selected based on the two inspected predictions.
- Two repeated one-epoch smoke runs on the same earlier dataset produced identical logged metrics apart from elapsed time; this verifies the local smoke workflow, not bitwise equivalence across hardware or library versions.
- Aggregate precision, recall, mAP50 and mAP50–95 and goalkeeper AP50 did not meet their provisional targets. The final test covers one stadium and five goalkeeper boxes; underlying broadcast rights were not independently verified. No video footage was available for video-level verification.

## Remaining setup and release work

- Fresh-clone setup and dashboard-extra installation have not been verified end to end.
- Portability and reproducibility on a second machine remain unverified; local model snapshots, checkpoints, datasets, and footage stay in configurable external storage.

## Core feature status

1. **Detection:** Implemented with frame evaluation and integrated video inference. Aggregate provisional targets and video-level accuracy remain unmet or unverified; see [detection evaluation](DETECTION.md).
2. **Tracking:** Player and ball tracking, cut resets, CLI integration, and dashboard association are implemented. Identity accuracy and annotated ground-truth evaluation remain outstanding; see [tracking](TRACKING.md).
3. **Team classification:** Automatic SigLIP/UMAP/K-means uses clip-wide prototypes and BoT-SORT outfield IDs in the shared engine. The visual checks cover small samples, and general accuracy is unmeasured. Goalkeeper team assignment remains unknown.
4. **Interfaces:** The Streamlit dashboard and CLI both run the shared processing engine and export tracking results. [Launch and configuration](../README.md#local-detection-dashboard)

## Feature #02: tracking verification

- Implemented ByteTrack for person classes, a separate single-ball predictor, cut resets, structured JSONL output and annotated video generation. The tracker uses the accepted checkpoint at 960 pixels and no retraining. Details and limitations are in [TRACKING.md](TRACKING.md).
- The two supplied unlabelled videos processed on CUDA: U19, 390 frames at 27.32 processing FPS; desktop capture, 928 frames at 21.41 processing FPS. The videos and JSONL records each decoded or contained the same number of frames. A three-frame CPU smoke run completed. Timings include decoding, inference, tracking, drawing and encoding, including startup effects; they are not controlled benchmarks. The outputs contain no audio.
- Synthetic automated checks exercise ID continuity, a missing detection, lower confidence, competing ball candidates, bounded predictions, camera cuts and invalid inputs. No ground truth exists for these videos, so tracking accuracy and real-world ID switch counts are not measured. Visual and annotated evaluation across more matches remains necessary.

- The requested Codex independent review reported GPT-6.2 Sol and identified seven valid issues: output reservation, low-confidence confirmation, ball reacquisition and velocity reset, initialization order, odd-sized output and box clipping. These were addressed; the video workflow rejects odd dimensions. Spot checks of the unlabelled U19 output showed apparent ID churn in crowded play, which remains a quality limitation.

- The hard-cut reliability update uses appearance change and motion alignment to detect shot boundaries. It resets tracker state and per-track team evidence at the incoming frame, with disjoint numeric track ID ranges across shots. Foundation replay found all four reviewed cuts and flagged none of 197 reviewed non-cut boundaries. The full EGYPT replay matched the archived tracking output through frame 924 and removed three stale ball extrapolations after the cut. The reserved LIV interval remained sealed. [Method and verification](TRACKING.md#hard-camera-cuts)

## Feature #03: experimental team classification baseline (historical)

- The initial implementation used experimental LAB torso classification, configurable clustering and JSONL/video integration without training. Referees were excluded; goalkeeper affiliation was deferred. Later SigLIP and dashboard work is recorded above.
- Synthetic tests cover separation, reset, exclusions, grass, missing pixels, invalid configuration, and a correction when a second team enters after an early split. Two unlabelled videos were processed and representative frames inspected; no accuracy is measured. The focused revision passed 33 tests. U19 coverage was 0/3,362 player observations; desktop coverage was 11,986/13,175 with 2 label changes in 11,706 consecutive assigned same-ID pairs. Coverage is not accuracy. The early LAB mode did not assign U19 players; the later SigLIP upgrade is recorded above.

## Preliminary hybrid initialization exploration

A preliminary manual sample used frame 0 as initialization and frames 48 and 96 for evaluation. On selected crops from U19, SigLIP nearest prototypes correctly matched 14/14 while LAB matched 10/14; automatic LAB assigned 0/14. On desktop footage, both assisted methods matched 25/25 and automatic LAB matched 24/24 assigned (24/25 coverage). The assisted comparison forced assignments and reused track identities across frames; this tiny selected sample is not a generalization or uncertainty evaluation. Sample labels, code and crop montages are in ignored local outputs. The subsequent assisted baseline adds rejection tests; more independent examples are needed before claiming general reliability.

## Assisted SigLIP implementation and limited verification

The historical runner used selected crop references and offline SigLIP embeddings. Goalkeepers remained unknown. The final assisted runs processed 390 U19 and 928 desktop frames. U19 assigned 1,193 of 3,362 player observations; desktop assigned 8,244 of 13,175. There were zero label changes across 1,000 and 8,097 consecutive same-ID pairs respectively where both labels were non-null. These counts are not accuracy or identity-switch measurements. On a small manually reviewed selection from frames 48 and 96, U19 assigned 8 of 14 and classified 7 assigned crops correctly; desktop assigned and correctly classified 22 of 25. Initialization crops were from frame 0, but many evaluation crops show the same tracked players, so independence and generalization are limited. Reference crops, outputs and model weights are excluded from Git. No model was trained.

Automatic LAB reruns processed both complete videos after review fixes. U19 assigned 0/3,362 player observations, with no assigned pairs to assess. Desktop assigned 12,200/13,175; 2 of 11,914 consecutive assigned same-ID pairs changed labels. On the small selected evaluation, the U19 automatic mode assigned 0/14, and desktop assigned and correctly classified 24/25 after mapping cluster numbers to team labels from frame 0. Coverage and label changes are not accuracy; a stable wrong label or tracker ID switch is not captured. The U19 result requires assisted mode rather than implying automatic reliability.

## SoccerNet GSR 2025 v2 expansion

- Raised the cumulative dataset allowance to 4,500,000,000 bytes and verified the 2,452,429,676-byte historical opening balance, including the prior metadata transfer. The new shared ledger records actual received bytes and charges unresolved reservations against available headroom.
- Published a verified partial v2 export of 9,106 images, with 8,271 train, 417 validation and 418 test images. The selective train acquisition screened 8,587 candidates, rejected 3,423 near-duplicates and added 5,164 original frames from the existing three training matches. The project stopped at 4,469,965,647 cumulative bytes, leaving 30,034,353 bytes. The 11,000-image target remains unmet.
- Verified every exported image and label, retained v1 manifest entries, official split and match assignments, checksums, frame spacing, and the 2,028,120,171-byte export size. All 234 automated tests passed. Model training awaits approval. [Acquisition and verification details](SOCCERNET_GSR_DATASET.md#verified-v2-result)

## GSR v2 training preparation

- Added support for the pinned three-class GSR manifest and temporary train/validation staging, plus a separate 640-pixel, batch-8 AdamW recipe. The launcher verifies the official initialization and leaves the test split out of the training snapshot. The Candidate V2 checkpoint and its existing configuration were preserved.
- Verified all 9,106 source image and label pairs and the official split counts of 8,271 train, 417 validation and 418 test. All 237 automated tests passed. The manual one-epoch command was syntax-checked without execution. Batch 8 remains unverified on the full GSR v2 population. [Recipe and manual smoke command](SOCCERNET_GSR_DATASET.md#prepared-gsr-v2-training)
