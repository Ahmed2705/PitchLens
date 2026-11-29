# PitchLens

PitchLens is a solo university project for AI-powered football tracking and match analysis. It aims to turn match footage into player, team, and match statistics using computer vision and machine learning.

## Project objectives

- Detect and track the people and ball in match footage.
- Map movement onto a 2D pitch to measure player activity and identify match events.
- Present the resulting statistics and visualizations in an interactive dashboard.
- Make experiments and evaluation reproducible within the scope of a solo university project.

## Approved core features

1. Player, goalkeeper, referee and ball detection
2. Player and ball tracking
3. Automatic team classification
4. Camera calibration and 2D pitch mapping
5. Player speed and distance covered
6. Ball possession analysis
7. Automatic pass detection
8. Automatic shot detection
9. Player and team heatmaps
10. Interactive analytics dashboard

## Development status

The object detection baseline has been trained and evaluated on held-out broadcast frames, tested on CPU and CUDA, and checked on one unlabelled video. Several provisional accuracy targets remain unmet; broader video verification remains outstanding. See the [progress tracker](docs/PROGRESS.md) and [detection results](docs/DETECTION.md) before using the model.

## Preliminary technology stack

Python 3.13, PyTorch 2.11.0, TorchVision 0.26.0, Ultralytics YOLO26s, NumPy and OpenCV are used for the authorized detection work. Tracking uses ByteTrack and the LAP assignment solver. Feature #04 camera calibration and 2D pitch mapping is authorized; later features require authorization.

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

After installing the CPU or CUDA builds, install the project requirements and install PitchLens in editable mode.

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Verify that Python can locate the package and that the environment's dependencies are consistent.

```powershell
python -c "import pitchlens; print(pitchlens.__file__)"
python -m pip check
```

## Local detection dashboard

From the repository root, install the dashboard and team-classification extras into the PitchLens environment and start the app:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dashboard,teams]"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://127.0.0.1:8501`, upload a short MP4, AVI or MOV, or choose a sample, then click **Run Analysis**. The app uses the `final` profile and automatically selects CUDA when available. Its default confidences are 0.25 for people and 0.15 for the ball. Downloads include a silent H.264 MP4 and a CSV with one row per detection, zero-based frame indices, timestamps in seconds, and original-frame pixel coordinates.

The dashboard fits two clip-wide team prototypes using the existing offline SigLIP snapshot, UMAP and K-means. Player-only BoT-SORT association uses sparse optical-flow camera compensation to supply the temporary IDs needed for confirmation. Blue represents Team A, magenta represents Team B, and gray represents Unknown. The CSV's `team` column uses `1` for A, `2` for B, and an empty value for unknown players and other detection classes. Team totals count player detection instances across frames. A camera cut clears player associations and team confirmation while keeping the clip's team prototypes.

The sample directory defaults to `E:\PitchLensStorage\footage` when available. To use different locations, set either variable before starting the app:

```powershell
$env:PITCHLENS_SAMPLE_DIR = 'C:\path\to\samples'
$env:PITCHLENS_STORAGE_ROOT = 'C:\path\to\PitchLensStorage'
```

`PITCHLENS_STORAGE_ROOT` overrides external checkpoint storage and the default sample directory. The team snapshot is loaded from `models/pretrained/siglip-base-patch16-224` under that root. If team setup or inference fails, the dashboard reports the error and continues detection and export with unknown teams for affected players. `PITCHLENS_SAMPLE_DIR` overrides only the sample directory. Uploads work without a sample directory. Input support depends on the installed decoder. The app exports at a constant frame rate using the source's reported FPS. The browser preview may use a silent re-encode for input formats that cannot play directly. Statistics count detection instances across frames. The original command-line annotator remains available.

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

Experimental team classification is implemented. Feature #04 adds opt-in camera calibration and 2D pitch mapping for local evaluation. See the [calibration guide](docs/CALIBRATION.md) and [tracking usage and limitations](docs/TRACKING.md). The project prioritizes accuracy, reliability, and reproducibility, including documented dataset splits and experiment settings. Decisions are recorded in the [technical decision record](docs/DECISIONS.md), and the detection data workflow is in [DETECTION.md](docs/DETECTION.md).
