# SoccerNet GSR 2025 player-detection subset

## Source and use

The [pinned SoccerNet GSR 2025 release](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/tree/ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9) is public and its dataset card declares GPL-3.0. SoccerNet lists GSR 2025 as public and gates access to its separate raw broadcasts. This subset is for local university research. Rights in the underlying footage have not been independently established. [Dataset access guidance](https://github.com/SoccerNet/SoccerNet#dataset-access-and-nda) · [GSR task and roles](https://www.soccer-net.org/tasks/game-state-reconstruction)

The archives are ZIP64. PitchLens reads the archive directory with verified HTTP 206 ranges and fetches individual member ranges with ZIP decompression and CRC verification. It preserves the source JPEG bytes and original JSON, including track IDs, teams, jersey information and pitch geometry. The ledger measures dataset response body bytes, including repeated reads. HTTP headers and redirect responses are protocol overhead outside the dataset payload count.

The source footage comes from the 2019 Swiss Super League. Some venues and clubs recur across different games. The split verifies match independence within this release, and training covers three matches. The sample represents a narrow professional main-camera domain. [SoccerNet-GSR paper](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Somers_SoccerNet_Game_State_Reconstruction_End-to-End_Athlete_Tracking_and_Identification_on_CVPRW_2024_paper.html) · [SoccerNet-Tracking source footage](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Cioppa_SoccerNet-Tracking_Multiple_Object_Tracking_Dataset_and_Benchmark_in_Soccer_Videos_CVPRW_2022_paper.pdf)

## Partition and conversion

- Train contains 57 official sequences from match IDs 4, 6 and 9. Validation contains 58 official sequences from 2, 3 and 5. Test contains 49 official sequences from 7, 8 and 11. All three archives provide person labels. The 36 challenge sequences have no per-sequence ground truth in the archive and are excluded.
- Sample approximately 80/10/10 without moving frames between official partitions. Round-robin selection across matches and sequences and spacing within clips reduce dependence on consecutive frames. Match IDs are release-local. Different footage from the same external match may escape fingerprint screening if no crosswalk exists.
- Map official object category IDs 1, 2 and 3 to YOLO classes 0 (player), 1 (goalkeeper) and 2 (referee). Verify that each object record's role matches its category. Use `bbox_image` and clip partially visible boxes to the image. Report boundary boxes and suspicious sizes or proportions. Exclude frames with missing person supervision, ignore regions, invalid target rectangles, conflicting tracks or unknown object roles. Deduplicate identical same-class rectangles. Keep the original ball, other-person, pitch and camera annotations in the JSON archive copies.
- Check JPEG and decoded-pixel SHA-256 and 64-bit perceptual hashes. The internal screen uses Hamming distance up to 6 within 100 frames of the same clip and up to 4 elsewhere. Within a split, confirm each candidate on 320 × 180 color images. Exclude it when the mean maximum-channel difference is at most 8 intensity levels and at most 8% of pixels differ by 20 levels or more. Direct pixel comparison reduces false matches between different player positions against a similar pitch background. Cross-split and external candidates are excluded conservatively at Hamming distance up to 4. The quality report records reference coverage and candidate outcomes. Protected SoccerNet Calibration 2023 validation images and the reserved LIV interval stay sealed. Use the GSR test split only for final model assessment.

## Reproduce and verify

The export is stored under `E:\PitchLensStorage\datasets\soccernet-gsr-2025-v1`. The acquisition command documents reproduction against the pinned source and assumes a fresh allocation of project download budget. Use the same local reference manifests for identical overlap screening. The program uses the existing PitchLens environment and its HTTP dependency.

```powershell
.\.venv\Scripts\python.exe scripts\prepare_soccernet_gsr.py E:/PitchLensStorage/datasets/soccernet-gsr-2025-repro --count 4200 --storage E:/PitchLensStorage
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_gsr_dataset.py -v
```

The output includes `yolo/data.yaml`, image and label folders, `original_annotations/`, `source_inventory.json`, `selection_plan.json`, `manifest.json`, `checksums.sha256`, `quality-report.json`, `download-report.json`, `download-ledger.jsonl` and annotated development previews. The manifest records archive revision, partition, match, sequence, frame, original annotation location and hashes for every retained image and label. An existing output with `downloaded_images.json` can be verified offline by repeating the command with that output path.

## Verified export

| Official split | Images | Matches | Sequences | Player | Goalkeeper | Referee |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 3,107 | 3 | 57 | 43,851 | 1,717 | 4,449 |
| Validation | 417 | 3 | 58 | 5,818 | 255 | 575 |
| Test | 418 | 3 | 49 | 5,341 | 224 | 512 |
| Total | 3,942 | 9 | 164 | 55,010 | 2,196 | 5,536 |

The selected range size was 950,667,406 bytes. All v1 acquisition, inventory, and repeated metadata reads used 1,521,239,318 bytes of dataset payload. Under the original project cap this left 51,898,458 bytes before the later metadata audit. The retained YOLO export is 888,641,479 bytes. Preserved original annotation JSON totals 3,819,470,091 bytes.

The verification decoded all 4,200 fetched JPEGs at their annotated dimensions, validated every retained label and checked both file checksums per image. It excluded 258 near-duplicate frames within their original split. It found no exact duplicate images and no cross-split or external image-hash candidates within the declared thresholds. The external screen covered 10,376 archived reference rows and development samples, including repeated references to the same image. No numeric GSR match ID crosses a split. Named external matches can only be compared where source provenance is known. The 2019 Swiss source domain is distinct from the earlier SoccerNet Calibration 2023 matches documented in the local audit.

Geometry checks flagged 740 boundary boxes and 264 unusual sizes or proportions in the retained set. The source scan found one duplicate rectangle outside the retained sample. A visual check of 16 training and validation images from 16 sequences found generally plausible visible-body boxes across all three classes, including crowded set pieces, distant athletes and touchline officials. One partly visible player at the left edge of validation sequence SNGS-023, frame 750, appeared unboxed. Partial visibility and tight overlaps remain sources of label uncertainty. The source-only similarity audit included unlabeled comparisons from all official labeled partitions before the dataset was finalized. No detector outputs or training metrics were used during preparation.

The original baseline used 241 original training frames and 1,145 training images including variants. Candidate v2 used 371 training images. GSR provides more original annotated frames and covers three training matches, with a narrower league and camera domain than a multi-league corpus. The prepared dataset is suitable for a controlled three-class retraining experiment after approval. Performance outside this domain and effects on PitchLens tracking remain unmeasured.

## Future training

After approval, run a one-epoch CUDA smoke test on a training subset with development validation. Start a fresh YOLO26s run from the official pretrained weights at 640 pixels with AMP, automatic batch and optimizer, seed 42 and patience 20. The RTX 2060 SUPER previously selected batch 12 at 640. Use the smoke run to confirm memory for this dataset and use a fresh run directory. Compare 960-pixel inference on validation if distant-player recall warrants it. Keep the final test out of checkpoint, resolution and threshold selection.

## Expansion and project budget

The approved cumulative limit is 4,500,000,000 bytes. The opening balance records 926,862,224 bytes for the Foundation archives, 1,521,239,318 bytes from the unchanged v1 ledger, and 4,328,134 bytes for the previous read-only ZIP metadata audit. The shared append-only `datasets/pitchlens-download-ledger.jsonl` records transfers after that opening balance. The downloader verifies the original v1 ledger hash and reserves each requested range before contacting the server. Completed requests record actual received payload. An unsettled reservation remains unavailable for further requests until reconciled. Acquisition uses a 30,000,000-byte margin under the cap.

Run the train-only expansion with the existing environment:

```powershell
.\.venv\Scripts\python.exe -B -m scripts.expand_soccernet_gsr --storage E:/PitchLensStorage --output E:/PitchLensStorage/datasets/soccernet-gsr-2025-v2
```

The expansion preserves the v1 image and label bytes and selects only previously unfetched official training frames. Sequence quotas favor clips with fewer retained examples. Priority uses small players, box overlaps, goalkeeper and referee presence, and distance from retained frames. Additions use a minimum spacing of three frames from retained frames and each other within a sequence. The program screens candidate JPEG and decoded-pixel hashes, perceptual hashes, and within-split pixel similarity. It refills from legal remaining frames after rejections. All additions come from the three existing training matches.

The final export keeps its source annotation paths and hashes in the manifest and references the preserved annotations in sibling v1. The budget ledger and the acquisition work directory are outside the final export. These files support accounting and resuming an interrupted acquisition.

### Verified v2 result

The range guard stopped the acquisition before the 30 MB margin would be spent. The 11,000-image target was not reached. The separate v2 export was published from the verified acquisition cache using `--verify-cached`, which made no further network requests.

| Split | Images | Matches | Sequences | Player | Goalkeeper | Referee |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 8,271 | 3 | 57 | 117,136 | 4,951 | 11,933 |
| Validation | 417 | 3 | 58 | 5,818 | 255 | 575 |
| Test | 418 | 3 | 49 | 5,341 | 224 | 512 |
| Total | 9,106 | 9 | 164 | 128,295 | 5,430 | 13,020 |

The 8,587 train JPEG ranges used 2,013,207,837 bytes. Four train ZIP directory and footer ranges used a further 4,328,134 bytes. This was a separate transfer from the historical audit metadata read. Cumulative usage was 4,469,965,647 bytes, leaving 30,034,353 bytes including the reserved margin. All requests settled, and all archive responses were HTTP 206. The v1 ledger hash was unchanged.

The screen excluded 3,423 near-duplicate candidates and retained 5,164 additions. It found zero cross-split or external candidates at the applied thresholds. All 9,106 exported JPEGs decoded to their expected dimensions and had verified image and label hashes, valid boxes and official split assignments. A separate audit verified the retained v1 manifest rows, exact duplicate absence, the three-frame spacing rule, transfer accounting, and exact image and label inventory. The new train match totals are 2,622 from match 4, 2,708 from match 6, and 2,941 from match 9. Full per-sequence counts are in `quality-report.json`.

The export uses 2,028,120,171 bytes at `E:\PitchLensStorage\datasets\soccernet-gsr-2025-v2`. All 234 automated tests passed. Model training awaits separate approval.

## Prepared GSR v2 training

The launcher recognizes the pinned GSR export at `yolo/data.yaml` and verifies the manifest in its parent directory. It copies verified training and validation pairs into a temporary run-local snapshot in the same GSR layout. The snapshot uses class IDs 0 for player, 1 for goalkeeper, and 2 for referee. It omits the test split from both the staged files and the YAML. Fresh GSR runs require the recorded official `models/yolo26s.pt` SHA-256. The Candidate V2 profile continues to use its existing four-class layout and configuration.

The [GSR v2 recipe](../configs/detection_train_gsr_v2.json) uses 640-pixel inputs, batch 8, CUDA FP16 AMP, AdamW and at most 50 epochs. Patience is 15 and the seed is 42. After approval, run the following from the repository root to check one complete training epoch and validation on the existing hardware. The smoke uses 8,271 training images and 417 validation images. The one-epoch run has no effective LR warmup under the installed trainer's warmup limit. Use a fresh run directory for every invocation.

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = 'E:\PitchLensStorage\datasets\soccernet-gsr-2025-v2\yolo\data.yaml'
$manifest = '0e61054d176b8f96f3531ad4c710e0cd4f65479045d690de03f3bde2bb98a43e'
$run = "runs/detection-gsr-v2-640-smoke-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
$log = "$run.log"
if ((Test-Path -LiteralPath $run) -or (Test-Path -LiteralPath $log)) { throw 'Choose a fresh run path.' }
& $python -B -u scripts/train_detection.py --data $data --manifest-sha256 $manifest `
  --weights models/yolo26s.pt --config configs/detection_train_gsr_v2.json `
  --run $run --batch 8 --workers 2 --smoke --save-resumable 2>&1 |
  Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "Smoke run failed. See $log" }
foreach ($file in @('weights/best.pt','weights/last-resumable.pt','results.csv','gpu_memory.csv')) {
    if ((Get-Item -LiteralPath (Join-Path $run $file) -ErrorAction Stop).Length -eq 0) {
        throw "Empty smoke output: $file"
    }
}
$epochs = @(Import-Csv -LiteralPath (Join-Path $run 'results.csv'))
if ($epochs.Count -ne 1 -or $epochs[0].epoch -ne '1' -or -not $epochs[0].'metrics/mAP50-95(B)') {
    throw 'Expected one completed epoch with validation metrics.'
}
```

The installed detection trainer uses validation batch 16 for training batch 8. Batch 8 is unverified for this dataset. If CUDA runs out of memory or the GPU memory log shows inadequate headroom, retry with a new run directory and `--batch 6`, which uses validation batch 12. Retry with `--workers 0` if Windows dataloader workers fail. Allow about 2 GB for the temporary dataset copy plus room for checkpoints. For the full experiment, omit `--smoke` and use a fresh run path such as `runs/detection-gsr-v2-640`.
