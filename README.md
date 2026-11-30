# PitchLens

PitchLens is a solo university project for an AI-powered football detection and tracking system.

## Project objectives

- Detect players, goalkeepers, referees and the ball in football footage.
- Track people and the ball, and classify teams automatically.
- Provide a Streamlit interface and a command-line interface (CLI) over one shared video processing engine.
- Keep experiments and evaluations reproducible within the scope of a solo university project.

## Approved core features

1. Player, goalkeeper, referee and ball detection
2. People and ball tracking
3. Automatic team classification
4. Streamlit interface and CLI

## Development status

The project uses YOLO26s Candidate V2 for people and SoccerNet-v3D YOLO11l for ball detection, with BoT-SORT, the existing custom single-ball tracker, and automatic SigLIP/UMAP/K-means team classification. See the [progress tracker](docs/PROGRESS.md), [tracking guide](docs/TRACKING.md) and [detection results](docs/DETECTION.md) for verification and limitations.

## Preliminary technology stack

The approved technology is YOLO26s Candidate V2 and SoccerNet-v3D YOLO11l, BoT-SORT for people tracking, the existing custom ball tracker, SigLIP with UMAP and K-means for team classification, Streamlit, Python, PyTorch, Ultralytics, NumPy and OpenCV. Streamlit and CLI processing is shared through `src/pitchlens/video_processing.py`.

## Preliminary environment setup

These instructions are preliminary until independently tested. PitchLens requires Python `>=3.13,<3.14`, and the development version is 3.13.7. From the repository root in Windows PowerShell, check that `python` points to a supported interpreter, then create and activate the environment.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Select exactly one PyTorch installation option for your hardware.

**NVIDIA GPU with CUDA 12.8.** This option requires compatible NVIDIA hardware and drivers. The PyTorch wheels provide the CUDA runtime dependencies, so a standalone CUDA Toolkit is currently unnecessary.

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

**CPU-only.** Use this option for a CPU installation. The frame detector automatically falls back to CPU when CUDA is unavailable.

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
```

After installing the CPU or CUDA wheels, install the core requirements and PitchLens in editable mode. `requirements.txt` contains the same six core dependency pins as `pyproject.toml`.

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Verify that Python can locate the package and that the environment's dependencies are consistent.

```powershell
python -c "import pitchlens; print(pitchlens.__file__)"
python -m pip check
```

### Optional components and development setup

- The `teams` extra supplies Transformers, UMAP, scikit-learn and Pillow for automatic team classification. For a tracking CLI installation with team classification, run `python -m pip install -e ".[teams]"`.
- The `dashboard` extra supplies Streamlit and PyAV. Install it with `teams` to run the dashboard with automatic team classification.
- The `research` extra supplies PyYAML, Requests and urllib3 for dataset auditing, preparation and research scripts. Install it with `python -m pip install -e ".[research]"`.

For the complete development environment, install the selected PyTorch wheels above, then run the following from the repository root. This installs PitchLens in editable mode with all three extras. The test suite uses Python's built-in `unittest`.

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

## Local detection dashboard

From the repository root, install the dashboard and team-classification extras into the PitchLens environment and start the app:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dashboard,teams]"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://127.0.0.1:8501`, upload an MP4, AVI or MOV, or choose a sample, then click **Run Analysis**. The app uses the production detection settings and automatically falls back to CPU when CUDA is unavailable. The default output thresholds are 0.25 for people and 0.15 for the ball; the people tracker also receives candidates down to the configured 0.10 low threshold. BoT-SORT uses sparse optical-flow camera motion compensation, with ReID disabled. Downloads include a silent H.264 MP4 and a CSV with zero-based frame indices, timestamps, frame-space boxes, IDs, team labels and tracking provenance.

The dashboard and CLI use the same full tracking engine for players, goalkeepers, referees and the ball. It fits two clip-wide team prototypes using the existing offline SigLIP snapshot, UMAP and K-means. A camera cut resets tracking and team confirmation while preserving those clip-wide prototypes. Blue represents Team A, magenta represents Team B, and gray represents unknown people. Only players receive an automatic team label; goalkeepers and referees remain unassigned. Observed balls are green and predicted ball positions are orange.

The CSV distinguishes detector instance counts from unique track counts in the interface. Team-specific unique player counts use the majority non-unknown team assigned to each track; detection charts count each observation's current team. Each observation row includes the frame index and timestamp, class, confidence, bounding box, `track_id` (blank when no people ID applies), `team` (`1` for A, `2` for B, blank for unknown), `observed` (`1` for detector observations, `0` for predicted ball positions), `tracking_provenance`, and `detection_counted` (whether the row contributes to the selected detection threshold). Ball provenance distinguishes selected tracker observations, unselected detector candidates and predicted positions. The ball tracker remains a single-ball predictor and does not claim a persistent person-style ID.

The sample directory defaults to `E:\PitchLensStorage\footage` when available. To use different locations, set either variable before starting the app:

```powershell
$env:PITCHLENS_SAMPLE_DIR = 'C:\path\to\samples'
$env:PITCHLENS_STORAGE_ROOT = 'C:\path\to\PitchLensStorage'
```

`PITCHLENS_STORAGE_ROOT` overrides external checkpoint storage and the default sample directory. The team snapshot is loaded from `models/pretrained/siglip-base-patch16-224` under that root. If team setup or inference fails, the dashboard reports the error and continues detection and export with unknown teams. `PITCHLENS_SAMPLE_DIR` overrides only the sample directory. Uploads work without a sample directory. Input support depends on the installed decoder. The app exports at the source's reported frame rate; the browser preview may use a silent re-encode for incompatible input formats. The original detection-only annotator remains available.

## Shared tracking CLI

The tracking CLI runs the same processing engine as Streamlit. It uses the final people and ball checkpoints, the tracking configuration and automatic team classification. It writes an annotated MP4 and same-stem CSV, JSONL and summary JSON files without overwriting existing outputs.

```powershell
.\.venv\Scripts\python.exe scripts\track_video.py `
  --input 'E:\PitchLensStorage\footage\passes2.mp4' `
  --output 'E:\PitchLensStorage\outputs\passes2-shared.mp4' `
  --device auto
```

Use `--config`, `--storage-root`, `--siglip-snapshot`, `--people-confidence`, `--ball-confidence` or `--max-frames` to configure a run. `--device auto` uses CUDA when available and otherwise uses CPU.

The dashboard, tracking CLI, and standalone annotator use restricted loading for local inference checkpoints. Use the approved checkpoints with the pinned environment. Training and resume checkpoints must come from a trusted source. The tracking summary records whether processing completed, reached the requested frame limit, or ended with source completeness unverified. A credible early decoding stop fails analysis before outputs are published.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/pitchlens/` | Main Python application package |
| `data/` | Datasets and input match footage |
| `models/` | Model weights and associated documentation |
| `configs/` | Application, model, and experiment configuration |
| `notebooks/` | Exploratory analysis and research experiments |
| `scripts/` | Standalone training, evaluation, and data preparation utilities |
| `tests/` | Automated tests and test fixtures |
| `outputs/` | Generated videos, predictions, statistics, and visualizations |
| `docs/` | Technical documentation, approved decisions, and development progress |

## Development approach

Dataset splits, experiment settings and measured limitations are recorded in the [technical decision record](docs/DECISIONS.md) and [detection guide](docs/DETECTION.md).
