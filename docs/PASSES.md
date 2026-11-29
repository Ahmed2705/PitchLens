# Automatic pass detection

The tracking-runner options and outputs below describe the historical CLI preserved at commit `1368674`.

The tracking runner uses contact-based pass detection by default. It consumes observed ball and player tracks, team assignments, optional pitch calibration and existing possession estimates. Possession can corroborate contact. A pass can also be emitted when both endpoint contacts have independent temporal evidence.

## Contact and transfer evidence

**Stage one identifies a contact.** The ball centre must be near the foot of an observed player or goalkeeper, with enough distance to the next candidate. Contact support comes from low relative drift over consecutive observations or matching confirmed possession. Relative drift discounts shared image motion. Valid in-support pitch projections are preferred when both positions are mapped. The image fallback measures relative position in player box heights. A change in coordinate space restarts independent temporal evidence. Referees, predicted ball positions and ambiguous observations supply no contact evidence.

**Stage two connects contacts.** A supported source must release the ball beyond its larger separation radius. The flight needs observed displacement, motion across consecutive samples, at least one sample clear of all players, and enough net travel relative to the observed path. Continuous valid pitch locations supply flight motion when available. The fallback tests both image displacement and motion relative to the passer. The final reception requires a different observed ID and temporally supported contact. A brief, tight observation can qualify as a teammate one-touch reception if directly observed approach and departure make a substantial turn at the same player. Opponent redirects and near reversals with this evidence cancel the flight as possible deflections. A separately observed controlled opponent reception can count as an interception.

A short internal ball gap can be interpolated between plausible observed travel endpoints. Estimates carry provenance, bracket duration and the fraction of the gap limit used as a reliability indicator. They earn no motion or contact credit. A gap ending directly at reception is rejected. A short passer-track interruption can be crossed if the same ID returns before reception, and a distinct observed receiver can finish confirmation after the source track disappears. Cuts, timing breaks, ambiguous in-flight observations and excessive gaps clear the state. The detector also cancels when a provisional receiver changes ID or the original passer regains contact.

## Configuration

Use `--pass-config PATH` with a JSON object to override these provisional engineering defaults.

| Field | Default | Unit |
| --- | ---: | --- |
| `max_normalized_contact_distance` | 0.5 | Player box heights |
| `min_contact_margin` | 0.1 | Normalized distance |
| `min_contact_seconds` | 0.05 | Seconds of consistent observed contact for the independent path and of ordinary receiver contact |
| `min_normalized_travel` | 0.75 | Source box heights |
| `min_transfer_seconds` | 0.08 | Seconds |
| `max_transfer_seconds` | 3.0 | Seconds |
| `max_observation_gap_seconds` | 0.2 | Seconds between observed samples |
| `min_travel_samples` | 2 | Observed separated samples, including release |
| `contact_based` | true | Set false to replay the possession-backed baseline |
| `acquisition_distance` | 0.38 | Tight contact radius relative to the wider release boundary |
| `max_relative_contact_speed` | 2.4 | Player heights per second, or the equivalent scaled pitch motion |
| `contact_jitter` | 0.07 | Slack for box and ball-centre noise |
| `source_recent_contact_seconds` | 0.10 | Release window for brief motion near the outer separation boundary |
| `max_pitch_contact_distance_m` | 0.9 | Pitch distance corresponding to the outer contact boundary |
| `min_flight_directness` | 0.50 | Minimum ratio of net displacement to accumulated observed flight motion |
| `max_gap_speed` | 35 | Maximum bracket speed in player heights per second, or its scaled pitch equivalent |
| `one_touch_distance` | 0.22 | Tight distance required at the observed turn |
| `one_touch_min_speed` | 3.0 | Minimum relative approach and departure speed in normalized units per second |
| `one_touch_min_turn_degrees` / `one_touch_max_turn_degrees` | 55 / 135 | Turn window for supported teammate redirections |

Increasing video timestamps supply elapsed time. The shared video clock falls back to validated FPS when the source clock is unavailable. The first frame and invalid or nonconsecutive intervals contribute no elapsed time. Event duration is reception timestamp minus release timestamp. The confirmation frame can follow the first reception frame.

The acquisition radius sits inside the existing separation boundary to give moving balls time to leave contact. Drift and gap limits use elapsed seconds and player scale so they apply across frame rates and zoom levels. Directness and minimum independent observed motion guard against endpoint jumps and zigzags. The stricter one-touch radius and bounded angle favor clear redirections over proximity and rebounds. These are provisional engineering defaults. The two archived replays used image coordinates. The calibrated branch and one-touch rules were exercised with synthetic cases.

## Classification and outputs

- `completed_pass` means two supported endpoint contacts share the same known team label.
- `interception` means a supported controlled receiver belongs to the opposing team. The event captures a change of control after observed travel. It cannot establish the passer's intent.
- `unclassified_transfer` means a team is unknown or inconsistent, or qualified, still-observed travel reaches the time limit without reliable reception. In the latter case the receiver, reception time and duration are null. Flights interrupted by cuts or insufficient observations may be rejected without an event.

Each JSONL frame adds `passes.events`, `passes.rejection_reason` and `passes.running`. Event records retain run-local IDs, shot and endpoint identities, release, reception and confirmation frames and timestamps, classifications and counters. New evidence fields describe contact signals, coordinate spaces, any observed reception turn and the separate `estimated_trajectory`. In calibrated runs the runner also exports the mapped observed ball centre as `pitch_ball`. Track totals are scoped by shot, class and ID. Completed passes credit the passer and their team. Interceptions credit the receiver and their team. Unclassified transfers enter neither count.

The overlay shows the outcome, passer and receiver IDs, release timestamp, and team completed-pass counts for up to 1.25 seconds. It marks the observed endpoints and draws the event trajectory in image coordinates, with breaks where consecutive observed evidence is unavailable. It clears on cuts or missing interval timing.

## Contact-based verification

All 228 automated tests passed. Both modes replayed the same 7,806 long-clip frames and 762 `passes2.mp4` frames using archived track, team, timing and possession records. The original implementation reproduced both archived summaries. Compatibility mode reproduced the original events and counters. The contact-based pass stage ran on CPU. The production detector and tracker were reused through the saved inputs.

| Clip | Correct detections, before → after | False detections, before → after | Missed visible passes in reviewed sample, before → after |
| --- | ---: | ---: | ---: |
| `Passes long.mp4` | 1 → 2 | 0 → 0 | 8 → 7 |
| `passes2.mp4` | 1 → 1 | 0 → 0 | 2 → 2 |

All emitted events were checked against source footage. The new event was a light-blue pass from track 836 to track 970. Release was estimated at 69.700 s and reception at 70.984 s. It used independent contact evidence at both endpoints and recovered three internal ball samples without crediting them to either contact. The two previously correct events remained correctly attributed. Neither mode emitted a real-footage interception or unclassified transfer on these clips. All 2 baseline and 3 contact-based detections were visually correct. The reviewed pass windows do not exhaust the footage, so clip-level recall and F1 are unavailable.

BoT-SORT's sparse optical-flow compensation remains internal to tracking. The short-clip passer track 87 was absent on frames 628–637 while the player was still visible, then returned. Five long-clip candidates were rejected for missing source tracks. These rejections do not establish ID-switch counts or explain every missed pass. Several reviewed misses had visible endpoint tracks but insufficient or ambiguous contact evidence. The two replays do not establish general accuracy, especially for one-touch contacts or deflections.

Replay summaries, manual review images and results are in `E:\PitchLensStorage\outputs\pass-contact-integration-v1`.

## Possession-backed production integration verification

All 219 automated tests passed. Focused cases covered completed passes, interceptions, dribbling, missing possession and team data, unconfirmed reception, ball and source-track gaps, track ID changes, cut resets and duplicate prevention. The runner fixture exercises possession confirmation, exported event records and overlay lifetime.

One CUDA run processed all 762 frames of `passes2.mp4` at 7.32 processing FPS with Candidate V2 at 640, SoccerNet-v3D at 960, BoT-SORT, automatic SigLIP/UMAP/K-means and the existing possession algorithm. The MP4 decoded fully, frame events matched the summary, and all other per-frame fields matched the archived production run. Known-team possession coverage was 20.64% in both runs.

The prior production run emitted zero events. This run emitted one completed pass, zero interceptions and zero unclassified transfers. All emitted events and the three previously verified passes were reviewed. Red shirt 10 (track 87) passed to red shirt 18 (track 69). Release at 10.016 s was three frames after the visual release window. Estimated reception at 10.350 s was one frame before the visual window, and possession confirmed at 10.534 s. The other two visible passes were missed. No emitted event was incorrectly attributed in the sample. This clip cannot establish general accuracy or real-footage interception performance.

The annotated MP4, event JSON, JSONL, evaluation summary, manual review strips, and verification report are under `E:\PitchLensStorage\outputs\pass-detection-integration-v1`.

## Initial implementation verification

All 181 automated tests passed, including 18 pass tests. Synthetic cases verified same-team, opponent and unknown-team transfers, stable dribbling, camera pans, timestamp and frame-rate differences, short and long observation gaps, and cuts. A runner fixture verified that event records appear in JSONL and the final summary, an event overlay clears on a cut, and the next overlay expires after 1.25 seconds. A separately rendered synthetic same-team transfer from track 1 to track 2 released at frame 2 (0.10 s), reached frame 5 (0.25 s) and confirmed at frame 6. It had three observed travel samples and lasted 0.15 s.

Both existing clips ran on CUDA without pitch calibration. Each output MP4 decoded to the same number of frames as its JSONL. All existing per-frame tracker, team and possession fields matched the Feature #06 runs exactly.

| Clip | Frames | Analyzed time | Observed ball frames | Usable ball frames | Likely passes / turnovers / unclassified | Rejected flights | Mean pass update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Desktop | 928 | 15.450 s | 569 (61.3%) | 528 | 0 / 0 / 0 | 4 | 0.063 ms/frame |
| Inter–Ajax U19 | 390 | 16.208 s | 91 (23.3%) | 90 | 0 / 0 / 0 | 0 | 0.041 ms/frame |

Team 1 and Team 2 each had zero detected passes in both runs. Update timings exclude inference, overlays, encoding and JSON writes. The four desktop flights ended as source recontact at zero-based frames 216, 535, 547 and 554. Overlay spot checks around 534–535 and 547 showed the ball close to the same group of players, with no distinct supported reception. U19 frames 122–125 showed apparent free-kick travel, with no supported source-to-receiver sequence. U19 opened no flight candidates. No real event was available for source and receiver verification. The synthetic overlay verified display of a completed event. No third suitable raw development clip was identified in the project footage location.

The footage artifacts are `outputs/feature07-desktop.{mp4,jsonl,json}` and `outputs/feature07-u19.{mp4,jsonl,json}`. The controlled overlay is in `outputs/feature07-synthetic.mp4`, with samples in `outputs/feature07-overlay-review.jpg`. Feature #07 is ready for human review as an implementation. Practical pass-detection usefulness on the supplied clips remains unverified.

## Limitations

Camera motion, perspective, ball occlusion, false detections, low possession coverage and tracking ID changes can obscure or mimic contact or travel. The detector can miss one-touch passes, passes when the camera follows the ball, or passes where the source track disappears before a distinct receiver is observed. Stable but incorrect identities or team labels can still cause incorrect outcomes. Release and receipt timestamps estimate observed separation and contact. The output omits pass completion rates.

## Passing-clip review

Across four short clips, source-footage review verified 12 completed passes. YOLO26s alone emitted none. The SoccerNet run emitted one likely pass but credited a striped defender as the passer on a red-team pass and assigned him the receiver's team. Neither configuration correctly attributed a short-clip pass.

On the long SoccerNet clip, the manual sample verified six completed passes. The event confirmed at frame 5656 credited the correct player pair, with release recorded seven frames after the end of the manual release window. The possible turnover at frame 4555 credited a red presser as the receiver of a ball that rolled past him untouched. The manual review was a sample, so full-clip pass totals and recall remain unknown.

Missing ball observations around release or reception, fragmented person tracks, and incorrect contact and team attribution explain the observed baseline failures. In one short-clip pass, a two-frame source-track dropout canceled the flight despite observed ball positions on every travel and reception frame. [Detector comparison and evidence location](SOCCERNET_BALL.md#passing-clip-evaluation)
