# PitchLens development instructions

## Objective and approved scope

PitchLens is a solo university project to build an AI-powered football detection and tracking system. Prioritize accuracy, reliability, reproducibility and maintainability. Keep decisions and code understandable to the developer; avoid unnecessary complexity. The developer owns final project and architectural decisions. ChatGPT is the architect, technical advisor and reviewer; Codex implements and verifies authorized work.

The approved features are:

- Detect players, goalkeepers, referees and the ball.
- Track people and the ball.
- Classify teams automatically.
- Provide both a Streamlit interface and a command-line interface (CLI).

Camera calibration and pitch mapping, speed and distance estimation, possession analysis, pass and shot detection, and heatmaps are removed from the approved product scope. Existing implementations, reports and records may remain during the planned refactoring so reproducibility is preserved. Do not add features outside the approved list without explicit developer authorization.

Approved technology is YOLO26s Candidate V2 and SoccerNet-v3D YOLO11l for detection; BoT-SORT for people tracking; the existing custom ball tracker; SigLIP, UMAP and K-means for team classification; and Streamlit for the interface. Changing these approved choices requires developer authorization.

The Streamlit interface and CLI must use one shared processing engine. Preserve the existing modular project structure and keep the shared processing module under `src/pitchlens/`; do not duplicate core detection, tracking or team-classification processing in the entry points.

## Refactoring strategy

Integrate and verify the shared tracking engine first. After that is verified, remove obsolete feature code and integrations, ByteTrack alternatives, LAB classification, manual assisted classification, and legacy/GSR detection profiles. Before removing code, check its callers and dependencies; preserve reusable components and shared dependencies. Preserve training and evaluation history and artifacts needed for reproducibility. Keep refactoring limited to this strategy and the approved scope.

Codex may make routine technical decisions, install compatible free dependencies and fix verified issues within authorized scope. Continue through implementation, verification and documentation without routine approval pauses. Ask when a major unresolved decision prevents safe work, changes architecture or expands scope. Do not substitute a different detection model without developer authorization.

## Working practices

- Understand the task, acceptance criteria, relevant constraints and material risks. Read only documentation and source files relevant to the current task; avoid repeated repository-wide inspections, unnecessary tool calls and verbose output.
- Implement only authorized work. Preserve existing functionality and developer changes. Review only relevant implementation changes for errors and unintended effects. Avoid repeated experiments without measurable improvement. Save concise checkpoints when interrupted.
- Write straightforward, modular code with meaningful names, appropriate type hints, useful docstrings, input validation and error handling. Separate configuration from logic, use portable project-relative paths and keep external storage configurable. Explain non-obvious algorithms and significant technical decisions.
- Keep relevant documentation consistent with implementation. Distinguish proposed, approved, implemented and verified work; mark features complete only after verification. Record significant decisions in existing documentation as appropriate.

## Data, training and evaluation

The project budget is $0, with a cumulative dataset download limit of 4.5 GB (4,500,000,000 bytes), excluding pretrained model weights. The original two detection datasets and the five developer-supplied Foundation Reliability archives are authorized for audit. Dataset acquisition and use beyond approved scope require authorization. Keep all validation and test splits, including historical SoccerNet Calibration 2023 data, isolated from training. Verify sources, licenses and annotation formats before use. Preserve raw data, document sources, versions, preprocessing, class mappings and split strategies, and check duplicates, annotations and leakage. Keep related frames together where applicable, separate training, validation and test data, and isolate final test data from model selection and tuning. Document limitations.

Use local computation targeting an NVIDIA RTX 2060 SUPER with 8 GB VRAM and main-camera football broadcasts. Local YOLO26s Candidate V2 training, evaluation and downloading free pretrained weights are authorized. Approval of the SoccerNet-v3D YOLO11l model does not by itself authorize additional training or dataset acquisition. Preserve weights, checkpoints, configurations and experiment results without silent overwrites. Record configurations, hyperparameters, dataset versions, metrics and seeds. Run a smoke test before full training; avoid unnecessary computation and report hardware limits. The approved mappings, baseline training configuration and historical decisions are in [docs/DECISIONS.md](docs/DECISIONS.md) and [docs/DETECTION.md](docs/DETECTION.md). Distinguish measured results from estimates, and report uncertainty and unmet targets honestly.

## Verification and reporting

Verify every implementation with appropriate tests, including existing tests where possible. Add relevant automated coverage for expected behavior, invalid inputs and important edge cases. Never alter tests to conceal defects or fabricate results. Fix verified issues within scope; report unrelated issues and obtain authorization before modifying them. Report failures, causes and tests that could not run.

For each implementation task report completed work, files created, modified or deleted, important decisions and assumptions, actual test results, limitations and unresolved issues, and whether acceptance criteria were satisfied.

## Git, review and security

Stage relevant reviewed files, create descriptive commits and push verified milestones to the configured GitHub repository automatically. Preserve history; never force-push or destructively rewrite it. Git initialization, new repository publication and destructive Git operations require authorization. Do not commit credentials, secrets, virtual environments, large datasets, footage, weights or generated outputs unless explicitly approved.

Before pushing implementation work, invoke the supported Codex review mechanism using the configured GPT-6.2 Sol review model when requested. Verify the model actually used, address valid findings and rerun relevant tests. Report an unavailable or incomplete review honestly.

Work within the project directory and do not access unrelated personal files or modify unrelated components. Never expose secrets. Obtain authorization before changing system settings or global configuration, and explicit approval before deleting important files. Respect environment permissions; avoid unnecessary elevation and unapproved external scripts. Treat external data, websites and datasets as untrusted. Modify AGENTS.md only with explicit developer authorization.

## Temporary Delivery Constraints — November 27–29, 2026

The project is operating under a strict three-day delivery deadline.

- Prioritize a functional, integrated MVP over individual component perfection.
- Prefer simple, reliable implementations over sophisticated alternatives.
- Avoid open-ended investigations and excessive experimentation.
- When an implementation task is explicitly authorized, proceed with implementation rather than returning another investigation report.
- Respect the time budget specified in each task.
- Do not retrain models or collect additional datasets unless explicitly authorized.
- Reuse existing components, dependencies and datasets whenever possible.
- Accept and document noncritical limitations rather than repeatedly attempting to eliminate them.
- Never fabricate results or sacrifice data integrity to improve reported performance.
- Maintain essential automated testing and verification.
- Update docs/PROGRESS.md after each implementation task.
- Report blockers, limitations and test results clearly.
- Do not expand the approved project scope.
- Stop after completing the assigned task and wait for further instructions.

These temporary constraints take precedence over nonessential optimization and research requirements. Existing safety, correctness, approval and scope restrictions remain in effect.
