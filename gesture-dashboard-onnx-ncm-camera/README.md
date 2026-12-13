# Gesture Dashboard: ONNX + USB-NCM Camera

**Current Flutter/Boss static handover (11 November, Right stability):** [integration guide](handover_static/final_docs/START_HERE.md) · [complete ZIP](handover_static/Boss_Static_Gesture_Handover_20261111_right_stability.zip). Includes Right-only feedback retraining, the Right side-view correction, FP32 LiteRT and GestureLab 2.0.10, retaining the previous scheduling and other gesture rules. [Qualification and limits](static_gesture_runtime/VALIDATION.md) include existing backend failures and pending device/iOS acceptance.

**Current iOS app-team handover:** [README and integration instructions](handover_final/v2026.10.27_ios_ncm_final_01/README.md) · [complete ZIP](handover_final/gesture-final-handover-v2026.10.27_ios_ncm_final_01.zip).

**Current Android app-team handover:** [README and integration instructions](handover_android/v2026.10.27_android_ncm_01/README.md) · [complete ZIP](handover_android/gesture-android-handover-v2026.10.27_android_ncm_01.zip).

Both October 27 bundles include the current 13-output model, 12 enabled commands, Open Palm −160°…−20°, Stop inverted −145°…−35°, and the same verified desktop snapshot. Native diagnostics and porting references are supplied; full native decision parity, native builds and physical-device acceptance remain app-team work. See [the handover build guide](handover_docs/mobile/BUILD.md) to create a new immutable pair. Previous deliveries remain available in their dated folders.

This repository contains the browser dashboard, Python/FastAPI inference backend, USB-NCM camera receiver, and Flutter runtime. The active recognition paths support 18 static hand commands using the original classifier and a HaGRID pose extension.

Current runtime model: **StopInvertedDirectionalFeedbackMLP**. It passed offline
holdout/ONNX checks, but low-resolution live-camera validation is still pending.
The ten-command and `v18_20` materials are historical research evidence, not
the active classifier. Peace maps to Turn 90 Degrees, Rock to Backup, and
HaGRID `stop_inverted` to **Return to main position**. Stop inverted requires
four extended fingers and the back of either hand, with fingers together or
spread. Stop inverted accepts source-image XY angles from −145° to −35°,
inclusive: upright at −90° with up to 55° tilt toward either side. Beyond those
limits it is no_gesture. Open Palm accepts a wider −160° to −20° range,
including endpoints. Confidence and temporal holds still apply. The retrain
includes all 103 saved feedback corrections in training only, including 30 Left
and 48 Right examples. Direction angles use source-image pixels so wide camera
frames preserve the intended Left/Right sector. The directional release record
is [the October 27 evaluation](artifacts/directional_feedback_20261027/evaluation.json).
The browser demo represents Backup
as a smaller media target; it does not control physical hardware.

> Important: the Windows application is runnable as delivered. The iOS material is an **NCM-only integration package**, not a finished Xcode project. It supplies a Swift TCP/JLIP receiver, native ONNX/MediaPipe adapters, and updated decision sources. The app team must integrate decoded NCM JPEG preprocessing, the complete frame pipeline and UI, then validate on Apple hardware. The built-in iOS camera is not used. See [Implementing the pipeline on iOS](#implementing-the-pipeline-on-ios).

## Contents

- [Quick start for the person receiving this folder](#quick-start-for-the-person-receiving-this-folder)
- [What the system does](#what-the-system-does)
- [How the implementation works](#how-the-implementation-works)
- [Gesture and model contract](#gesture-and-model-contract)
- [How the 10-FPS application works](#how-the-10-fps-application-works)
- [Repository map](#repository-map)
- [Windows setup](#windows-setup)
- [Running the applications](#running-the-applications)
- [Using the dashboard](#using-the-dashboard)
- [Collecting and retraining data](#collecting-and-retraining-data)
- [Implementing the pipeline on iOS](#implementing-the-pipeline-on-ios)
- [Verification and troubleshooting](#verification-and-troubleshooting)
- [Creating a clean handover package](#creating-a-clean-handover-package)

## Quick start for the person receiving this folder

These are the shortest steps for running the full, strict 10-FPS Windows dashboard.

1. Copy or extract the folder to a writable local directory. Do not run it from inside a ZIP file, a read-only share, or a cloud placeholder.
2. Install the prerequisites listed in [Windows setup](#windows-setup).
3. Open PowerShell in the project root and run:

   ```powershell
   .\setup_ncm_onnx_dashboard.bat
   ```

4. Connect the development-board camera by USB and configure its Windows USB-NCM adapter as `192.168.50.1/30`. The board is expected at `192.168.50.2`.
5. Check the link:

   ```powershell
   .\check_ncm_link.bat
   ```

6. Start both the backend and frontend:

   ```powershell
   .\start_ncm_onnx_dashboard.bat
   ```

7. Open <http://127.0.0.1:3200>, select **Run UDP discovery**, and then select **Connect board camera**.
8. Stop the two managed servers when finished:

   ```powershell
   .\stop_ncm_onnx_dashboard.bat
   ```

Useful local URLs:

| Service | URL |
|---|---|
| Dashboard | <http://127.0.0.1:3200> |
| Interactive API documentation | <http://127.0.0.1:8200/docs> |
| Readiness | <http://127.0.0.1:8200/readyz> |
| Full health and NCM state | <http://127.0.0.1:8200/api/health> |
| Prometheus-format metrics | <http://127.0.0.1:8200/metrics> |
| NCM prediction WebSocket | `ws://127.0.0.1:8200/ws/ncm-live` |

The start script rebuilds the frontend on every launch, starts both processes in the background, opens the browser, and writes PIDs and logs under `.runtime/`.

## What the system does

The dashboard recognizes 18 hand commands and can apply them to uploaded demo media. The runtime emits `no_gesture` when the image does not contain a usable known command.

```text
Development-board camera
        |
        | JPEG images inside JLIP v1 packets
        v
USB-NCM network: Windows 192.168.50.1/30 -> board 192.168.50.2
        |
        | TCP 5000; optional UDP discovery on 5001
        v
JLIP stream parser and validated latest-JPEG buffer
        |
        v
low-light checks -> MediaPipe 21-point hand landmarks -> landmark stabilization
        |
        v
76-D feature extraction -> thirteen-output ONNX MLP + known-gesture-mass score
        |
        v
pose geometry + open-set rejection + probability EMA + hold/release/cooldown
        |
        v
prediction/action JSON -> FastAPI WebSocket -> React dashboard
```

The Python backend owns the NCM board connection and sends predictions to the
browser. Selecting Webcam for browser-based collection asks for camera
permission; selecting NCM does not. The separate OpenCV viewer can also use
either a PC webcam or the NCM camera.

The application is intentionally local-only by default:

- frontend: `127.0.0.1:3200`;
- backend: `127.0.0.1:8200`;
- board link: `192.168.50.1` to `192.168.50.2`;
- no cloud upload is performed by the runtime or collection UI.

The frontend is React/TypeScript (Next-style `app/` source built by Vinext on Vite). The backend is FastAPI/Uvicorn with NumPy, OpenCV, MediaPipe, Pillow, and ONNX Runtime CPU. Exact JavaScript versions are pinned in `package.json`/`pnpm-lock.yaml`; exact Windows runtime Python versions are pinned in `requirements.lock.txt`.

## How the implementation works

### 1. Camera transport

`backend/ncm_camera.py` implements a reconnecting TCP client and an incremental JLIP parser. It binds the client to the configured NCM host address, connects to the board, handles fragmented or coalesced TCP reads, validates packet headers and CRC32, tracks sequence gaps, replies to heartbeats, validates JPEG markers, and retains the newest valid frame.

The protocol is based on `reference/NcmCameraTester.cpp`:

| Setting | Value |
|---|---|
| Windows/iOS host address | `192.168.50.1` |
| Board address | `192.168.50.2` |
| JPEG TCP service | `5000` |
| UDP discovery service | `5001` |
| Discovery payload | ASCII `JL-CAMERA-DISCOVER` |
| JLIP magic/version | `JLIP`, version `1` |
| Header size/order | 24 bytes, big-endian/network byte order |
| Maximum payload | 200 KiB by default |
| Hello ACK | `0x02` |
| Heartbeat | `0x03` |
| Heartbeat ACK constant | `0x04` |
| JPEG | `0x10` |

The supplied reference receiver replies to a heartbeat with packet type `0x03`. A TCP callback is not guaranteed to contain exactly one JLIP packet or one JPEG; every implementation, including iOS, must keep a persistent byte buffer and parse complete packets from it.

### 2. Image preparation and hand detection

`backend/model_runtime.py` decodes the JPEG, analyses the full camera frame in the live BAT viewer and dashboard, preserves native detail up to a maximum analysis dimension of 960 pixels, and runs adaptive low-light analysis. Very dark/blank frames are rejected before hand detection. Underexposed usable frames receive bounded CLAHE/gamma enhancement without horizontal mirroring.

`backend/hand_detection.py` runs MediaPipe Hand Landmarker in VIDEO mode with monotonic timestamps and bounded IMAGE-mode recovery. Live inference observes up to two hands. If a recently tracked hand is missing from a frame, the bounded recovery pass runs immediately when time permits. `backend/hand_selection.py` qualifies both hands before distance arbitration. If exactly one hand has a valid gesture among the 11 active classes, that hand takes priority over an idle `no_gesture` / Hand observation regardless of apparent distance, palm size, or an uncertain distance comparison. A selected hand that becomes invalid automatically yields to the other hand's valid gesture after the normal gesture and selection holds. A valid owner stays selected when the other hand is idle. If both hands have valid gestures, the existing distance and ownership rules apply: a sustained foreground lead switches ownership after raw and filtered distance evidence agree, a clearly tracked owner stays selected at similar distance, and uncertain comparisons can pause actions. With neither gesture valid, no action is produced. Every change of owner clears landmark smoothing and gesture history, and uncertain track identity still pauses actions. Inactive previews remain `no_gesture`. Distance uses projected image/world landmark scale when coherent and apparent palm segments otherwise; neither measures camera depth. Hand positions continue updating during context rejections. A unique confident returning hand can reacquire its track after large movement, with a fresh gesture hold.

Gesture classification uses hand landmarks. A small BlazeFace detector now rejects compact candidates mostly inside the face/ear region before classification and hand tracking. Face boxes refresh at most every 200 ms on a 320-pixel view and expire after 500 ms, with separate caches for each stream and recorded timestamps during video replay. Large foreground hands and isolated fingertips crossing a face are allowed; small real hands directly over the face can be rejected and should be moved away from it. A missing face model prevents startup; a face-inference error pauses candidates and appears in detector diagnostics. No body model runs. Clothing and arm/waist position do not determine gesture intent. The old Dorsal output remains retired. The separately trained Stop inverted command returns to the main position only within source-image XY −145° to −35°, inclusive. Open Palm uses −160° to −20°, inclusive. Open hands outside their respective bands remain `no_gesture`; crossing either limit immediately clears the hold. A resting hand with the same shape as a command can also qualify.

Background false detections are reduced by using 0.55 detection/presence thresholds for both acquisition and recovery, requiring at least 18-pixel palm scale, 40-pixel span and 12-pixel short side in the source image, and rejecting collapsed finger chains. Valid world joints can rescue a narrow edge-on projection. Rejected observations remain under `quality.detector.rejected_candidates` for review, but receive no hand identity, recovery history, command or hand overlay. Stricter acquisition may reduce range for dim, tiny or occluded hands; plausible background hallucinations can still occur. Replay independent no-hand clips and valid-hand clips from the deployment camera to assess the tradeoff. Live settings are reported by `mediapipe.detection_policy`; previously exported mobile bundles retain their versioned contracts.

Cold-start recovery revisits an upright central crop while also searching the sides of the image. Successful crops retain independent VIDEO tracking streams for both hands. When only one hand is found, recovery searches both sides of it with original and enhanced contrast; it does not assume the person is centred. Every frame starts with a full-frame scan, and recovery must find fresh landmarks. Recent coordinates guide searches for up to 650 ms and never count as detections. At most three passes run per frame: recovery starts within 55 ms and an additional peer pass within 85 ms. Two resident crop trackers preserve separate histories. The webcam runner requests 1280 × 720 capture, with driver fallback. These changes improve recovery opportunities; live range still depends on visible finger detail, motion and lighting. See [HAND_DISTANCE.md](HAND_DISTANCE.md) for testing and [DATA_COLLECTION.md](DATA_COLLECTION.md) for reviewed recordings.

Accepted landmarks are checked for clipping, scale, plausibility, and sudden jumps. `RuntimeSession` in `backend/model_runtime.py` keeps a velocity-adaptive EMA per client and reacquires persistent real motion instead of following a single-frame jump.

Two-hand identity follows spatial continuity and a three-observation handedness consensus. A confident per-frame label flip or duplicate left/right labels no longer discards two clearly separated, continuously matched tracks. The confirmed side is used for both candidate qualification and final geometry checks. The selected hand's direction history is not applied to the other hand. A lone opposite hand cannot inherit a missing owner's identity, and uncertain overlap still pauses actions.

Hand switches require agreement between current and filtered palm/projected-world scales throughout the confirmation hold. Both visible hand overlays use track-local smoothing while classification uses the current finger pose. Full misses do not create cached hand observations or execute commands.

### 3. Exact 76-D feature vector

`backend/geometry.py` converts 21 normalized `(x, y)` landmarks to the model input. `swift/GestureFeatureExtractor.swift` is the corresponding iOS implementation.

| Feature group | Count |
|---|---:|
| Wrist-centered, rotated, scaled landmark `(x, y)` values | 42 |
| Radius of each normalized landmark | 21 |
| Index-segment and wrist-to-index direction values | 4 |
| Thumb-to-index gap ratio | 1 |
| Thumb/finger extension and additional hand-shape values | 8 |
| **Total** | **76** |

The extractor centers the hand at the wrist, rotates it so the middle-finger axis is normalized, scales it, normalizes hand-side orientation, and preserves the original screen-direction features needed for Left/Right/Up/Down.

### 4. ONNX inference

`backend/model_runtime.py::OnnxClassifier` loads `models/gesture_mlp_production.onnx` with ONNX Runtime's CPU execution provider. It verifies the model hash, class order, feature order, tensor types/shapes, and recorded conversion parity before accepting the model. The small MLP uses sequential execution with one intra-op and one inter-op thread.

The graph contract is:

| Tensor | Type and shape | Purpose |
|---|---|---|
| Input `landmark_features` | `float32 [N, 76]` | Exact feature rows |
| Output `label` | `int64 [N]` | Internal argmax output; the runtime does not depend on it |
| Output `probabilities` | `float32 [N, 13]` | Canonical outputs, including reserved Dorsal |
| Output `known_gesture_mass` | `float32 [N, 1]` | Evidence that the input belongs to the known vocabulary |

### 5. Rejection, stabilization, and actions

`backend/geometry.py::GeometryResolver` rejects incompatible directional,
Like, OK, Fist, Thumbs Down, Open Palm and Stop inverted shapes. The retired Dorsal output is rejection evidence. Open Palm is eligible
while its wrist-to-palm axis stays within source-image XY −160° to −20°,
including endpoints; other angles are rejected. Fist accepts the upper arc from horizontal left
through up to horizontal right for both hands, including a 30-degree pitch
toward the camera. Any lower tilt returns `no_gesture`.
`backend/runtime.py::TemporalGate`
then applies known-mass, confidence, probability-margin, EMA, stable-frame, and
minimum-hold checks. `RuntimeSession` also handles release frames, action
latching, and cooldown.

This layered decision path is why the top ONNX class is not automatically an action. A hand can be detected and scored while the final result remains `no_gesture` / `Wait / No Action`.

### 6. API and dashboard

`backend/app.py` composes the services and exposes the REST and WebSocket API. `app/dashboard.tsx` connects to `/ws/ncm-live`, displays the MJPEG preview and landmarks, shows decision/timing diagnostics, and applies confirmed actions to an uploaded demo image or video. The demo affects only media inside the browser; it does not control Windows, iOS, or board firmware.

### 7. Reviewed feedback and data collection

The Feedback tab writes reviewed correction records through `backend/storage.py`. **Save only** records evidence. **Safe Learn** may update a separate, bounded NumPy residual adapter only after holdout/replay safety checks in `backend/online_learning.py`; it never rewrites the base ONNX graph.

The Data Collection tab uses `backend/data_collection.py` to freeze the exact
NCM or browser-webcam frame being reviewed, then stores the raw JPEG and an
authoritative JSON sidecar. The human prompt/confirmation is the label; the
current prediction is diagnostic only.

## Gesture and model contract

The class order is fixed and must be identical on Windows, iOS, and any replacement implementation:

| Index | Model label | Display name | Action |
|---:|---|---|---|
| 0 | `left` | Left | Move Left |
| 1 | `right` | Right | Move Right |
| 2 | `up` | Up | Move Up |
| 3 | `down` | Down | Move Down |
| 4 | `open_palm` | Open Palm | Enable / Disable Object Tracking |
| 5 | `like` | Like | Play / Pause |
| 6 | `dorsal` | Reserved legacy output | Hard negative ? `no_gesture`; no action |
| 7 | `ok` | OK | Start / Stop Recording |
| 8 | `fist` | Fist | Mute |
| 9 | `thumb_down` | Thumbs Down | Volume Down |
| 10 | `peace` | Peace | Turn 90 Degrees |
| 11 | `rock` | Rock | Backup |
| 12 | `stop_inverted` | Stop inverted | Return to main position |

`no_gesture` indicates a rejected or unqualified pose. The table above describes the original classifier tensor. The runtime also recognizes these commands using the HaGRID pose model.

| Command label | Pose in the upright camera image | Dashboard demo action |
|---|---|---|
| `progress_bar_forward` | HaGRID Gun (`three_gun`), thumb raised and two fingers pointing toward the left edge of the unmirrored preview | Seek forward 5 seconds |
| `progress_bar_backward` | HaGRID Gun with two fingers pointing toward the right edge of the unmirrored preview | Seek backward 5 seconds |
| `increase_brightness` | HaGRID `three` with index, middle and ring pointing up | Increase media brightness by 10 percentage points |
| `decrease_brightness` | `three` with those fingers pointing down, palm or back of the hand visible | Decrease media brightness by 10 percentage points |
| `mute_unmute` | HaGRID `call` with thumb and little finger extended, at any screen angle | Toggle video audio |
| `stop_holder_movement` | HaGRID `three3` with index, middle and little finger extended. Keep the palm axis within 70° of up. | Stop demo tracking at the current position |

Both hands and both visible hand surfaces are supported by the pose rules. Metric landmarks can supply finger shape when camera projection hides the joints. Brightness commands accept both close and spread fingers and still require a clear up or down direction. The extra commands use the existing hand selection and require at least 180 ms of matching pose evidence before dispatch.

Gun Right and Gun Left use the horizontal pointing band in the unmirrored camera image. A recognized Gun outside that band abstains. The original single-finger Left and Right poses still control movement. Retrain the seek and downward Three classifier with `python -m scripts.refine_extra_gestures --collect`; the training report includes the balanced mirrored Gun views.

The desktop loads `models/gesture_extra_poses.json`. The Flutter tester enables the same model from `static_gesture_runtime/flutter/assets/models/` on phone and NCM input. Train the extension from [HaGRIDv2 landmarks](https://github.com/hukenovs/hagrid/#annotations) with `python -m scripts.train_extra_gestures --collect`. The dashboard's feedback and Model Lab continue to use the original ONNX label order.

### Direction and mirroring contract

Pixels, preview frames, landmarks, and feature extraction stay **unmirrored**. The model/config contains the NCM-specific semantic calibration:

- positive index-finger screen `x` direction maps to `left`;
- negative index-finger screen `x` direction maps to `right`;
- no horizontal image flip is applied;
- `NCM_ROTATE_180=true` is available only when the sensor is physically upside down.

Do not add a second Left/Right swap in the UI or iOS code.

## How the 10-FPS application works

There is no separate executable or folder named "10-FPS application." In this repository that term means the **FastAPI-backed web dashboard**, which is the strict capped path. It does not mean the standalone OpenCV viewer.

The current production settings in `models/gesture_mobile_runtime_config.json` are:

| Setting | Current value |
|---|---:|
| Target rate | 10 FPS |
| Minimum interval between admitted inference starts | 100 ms |
| Frame processing budget | 100 ms |
| Probability EMA alpha | 0.45 |
| Confidence floor | **0.70** |
| Probability-margin floor | **0.08** |
| Known-gesture-mass floor | **0.70** |
| Geometry-recovery mass floor | 0.15 |
| Stable frames | 3 |
| Minimum stable hold | 0.18 s |
| Release frames | 3 |
| Action cooldown | 0.80 s |

`backend/runtime.py::InferenceStartLimiter` has a hard maximum of 10 admitted inference starts per second. The singleton limiter in `backend/app.py` is shared by all WebSocket and image-inference clients, so the cap is backend-wide rather than 10 FPS per browser. Failed inference attempts consume their reserved slot too.

Camera FPS and application FPS are different:

- the board may deliver more than 10 JPEGs per second;
- the backend admits inference starts at no more than 10 per second;
- the dashboard's 100 ms **capacity pass** means a measured frame finished inside the budget; it is not an accuracy result;
- sustained physical-camera validation is still required.

The three ordinary live acceptance thresholds were selected on the validation
split and are recorded in both metadata and runtime JSON as `0.70` known mass,
`0.70` confidence, and `0.08` probability margin. Geometry-supported recovery
has its own `0.15` mass floor and does not bypass the pose validators. Always
read `temporal_smoothing` from the matching runtime JSON; thresholds copied from
an older handover are not part of this release.

The standalone `scripts/run_live_camera.py` defaults to the responsive preview
profile. It drains the camera continuously, retains only the latest frame,
admits at most 10 inference starts per second, and passes webcam BGR pixels
directly without a JPEG round trip. Strong known gestures can confirm
immediately at 0.92 confidence with a 0.25 margin; the ordinary path uses two
matching votes among three. Repeated commands require confirmed `no_gesture`
to rearm, and there is no fixed 800 ms cooldown. The viewer does not attach the
Safe Learn adapter or perform the full production manifest check, so it remains
a convenient runtime preview rather than production qualification evidence.

## Repository map

### Top-level folders

| Path | What it contains |
|---|---|
| `app/` | React/TypeScript dashboard source |
| `backend/` | FastAPI API, camera transport, image/landmark/model runtime, gates, feedback, collection, tests |
| `models/` | Production ONNX, MediaPipe/BlazeFace assets, runtime JSON, metadata, integrity manifest, evaluation caches/CSVs |
| `scripts/` | Setup/start/stop/verify utilities, standalone viewer, collection, training, qualification, packaging |
| `research/` | Reusable ten-command, historical v18_20, and multiview training/evaluation code |
| `data/ten_gesture/` | Current source-derived ten-command dataset artifacts and provenance |
| `artifacts/ten_gesture/` | Historical ten-command candidate, audit, and qualification evidence |
| `artifacts/stop_inverted/` | Current model, data audit, offline evaluation and previous bundle backups |
| `artifacts/twelve_gesture/` | Historical base model and evaluation evidence |
| `data/v18_20/`, `artifacts/v18_20/` | Preserved historical eight-command research material; not production |
| `artifacts/multiview/` | Generated multiview audit/candidate outputs; not the active production model |
| `public/gesture-guides/` | Images used by the guided collection UI |
| `reference/` | Supplied C++ NCM/JLIP receiver used as the transport contract |
| `swift/` | Swift feature extractor, geometry resolver, temporal gate, action latch, and pipeline |
| `handover_04/` | Historical twelve-command iOS snapshots |
| `handover_03/` | Historical ten-command iOS integration packages |
| `handover_02/`, `handover/` | Historical iOS handovers; do not start a new integration from them |
| `examples/` | Minimal ONNX inference example for an already prepared 76-D feature row |
| `feedback/` | Local reviewed feedback generated at runtime; normally empty in a clean handover |
| `.runtime/` | Generated PIDs, logs, local diagnostics, and temporary runtime data |
| `.venv/`, `node_modules/`, `.next/`, `dist/` | Generated dependencies/build output; recreate on the recipient's machine |

### Frontend source files

| File | Responsibility |
|---|---|
| `app/page.tsx` | Renders the dashboard route |
| `app/layout.tsx` | Page metadata and global stylesheet hookup |
| `app/dashboard.tsx` | Main five-tab UI, API/WebSocket connection, NCM controls, predictions, feedback, analytics, uploaded-media demo |
| `app/data-collection.tsx` | Guided participant/image collection UI |
| `app/range-diagnostics.tsx` | Range calibration, trials, and CSV export UI |
| `app/range-math.ts` | Range calibration/estimation math |
| `app/range-math.test.mjs` | Range-math regression tests |
| `app/globals.css` | Dashboard layout, responsive behavior, and visual styling |

### Backend source files

| File | Responsibility |
|---|---|
| `backend/app.py` | Service construction, routes/WebSockets, CORS, shared 10-FPS admission limiter |
| `backend/config.py` | Fixed classes/actions/feature names plus runtime and operational environment loading |
| `backend/ncm_camera.py` | UDP discovery, TCP/JLIP parser, heartbeat, reconnect, latest validated JPEG, transport metrics |
| `backend/model_runtime.py` | ONNX loading, image preprocessing, landmark stabilization, inference orchestration, result/timing payload |
| `backend/hand_detection.py` | Two-hand MediaPipe VIDEO tracker and bounded recovery passes |
| `backend/hand_selection.py` | Automatic qualification, hand ownership and relative-closeness selection |
| `backend/face_contact.py` | Legacy offline contact helper; not used for live detection |
| `backend/face_guard.py` | Cached face/ear candidate rejection with per-stream timing |
| `backend/hand_validation.py` | Shared non-hand rejection reasons and collapsed-joint checks |
| `backend/body_guard.py` | Historical posture helpers; unused by live recognition |
| `backend/geometry.py` | Exact 76-D feature construction and gesture pose/direction resolution |
| `backend/runtime.py` | Hard rate limiter, probability EMA, temporal decision gate |
| `backend/follow_object.py` | Open-Palm object-tracking demo state machine |
| `backend/storage.py` | Feedback records/images and metric-file loading |
| `backend/online_learning.py` | Validation-gated residual adapter, negative prototypes, backups, rollback |
| `backend/data_collection.py` | Capture plan, frozen frame, participant/sample storage and deletion |
| `backend/artifact_integrity.py` | Trusted artifact hashes and release fingerprint |
| `backend/observability.py` | JSON logging and in-memory/Prometheus runtime metrics |
| `backend/tests/` | Transport, model, geometry, timing, collection, online-learning, and regression tests |

### Important model files

| File | Responsibility |
|---|---|
| `models/gesture_mlp_production.onnx` | Active thirteen-output base classifier plus known-mass output |
| `models/gesture_mlp_onnx_metadata.json` | Exact tensor/class/feature contract, model SHA-256, parity and qualification evidence |
| `models/gesture_mobile_runtime_config.json` | Live thresholds, 10-FPS target, actions, detector/geometry/temporal settings |
| `models/gesture_artifact_manifest.json` | Trusted sizes/hashes for the complete runtime artifact set |
| `models/hand_landmarker.task` | MediaPipe 21-point hand detector/tracker model |
| `models/blaze_face_short_range.tflite` | Pinned face-guard model |
| `models/gesture_online_*_cache.npz` | Replay, validation, and untouched-test evidence for guarded updates/regression |
| `models/ten_gesture_*.csv` | Human-readable current-release metrics and confusion/hard-case reports |

### Operational and research scripts

| File | When to use it |
|---|---|
| `setup_ncm_onnx_dashboard.bat` | First-time Windows setup wrapper |
| `start_ncm_onnx_dashboard.bat` | Preflight, build, and launch the full dashboard |
| `stop_ncm_onnx_dashboard.bat` | Stop the two processes launched by the start script |
| `check_ncm_link.bat` | Read-only Windows NCM address/neighbor/TCP diagnostic |
| `verify_ncm_onnx_release.bat` | Python tests, preflight, TypeScript, ESLint, frontend build |
| `run_live_camera.bat` | Interactive launcher for the standalone OpenCV viewer |
| `scripts/run_live_camera.py` | Direct standalone webcam/NCM viewer |
| `scripts/onnx_preflight.py` | Validate the runtime/model contract and load both detector/classifier models |
| `scripts/build_artifact_manifest.py` | Re-hash reviewed deployment artifacts after an intentional release change |
| `scripts/download_hand_landmarker.py` | Install the MediaPipe task asset when absent |
| `scripts/download_face_detector.py` | Install/verify the pinned face-guard asset |
| `scripts/capture_multiview_data.py` | Technical directional capture alternative to the dashboard collector |
| `scripts/train_multiview_model.py` | Audit a collection or train/qualify a non-production multiview candidate |
| `scripts/train_ten_gesture.py` | Rebuild the balanced ten-command candidate without changing production |
| `scripts/qualify_ten_gesture.py` | Select validation thresholds, test, and only with `--deploy`, promote a qualified ten-command candidate |
| `scripts/collect_v18_20_data.py` | Re-download/rebuild public-source inputs with provenance |
| `scripts/qualify_v18_20.py` | Historical eight-command evaluator; never use it to replace current production |
| `scripts/build_eight_gesture_model.py` | Convert a legacy sibling 15-class release to the eight-output wrapper; requires external source/cache paths |
| `scripts/create_v18_20_notebook.py` | Regenerate the experiment notebook source |
| `scripts/package_v18_20.py` | Rebuild the portable notebook/model evidence ZIP |
| `scripts/create_handover_zip.ps1` | Build a clean timestamped full-project handover ZIP |
| `v18_20.ipynb` | Historical executed eight-command training/evaluation workflow |

### Root configuration files

| File | Responsibility |
|---|---|
| `package.json`, `pnpm-lock.yaml` | Frontend engines, commands, packages, and pinned dependency graph |
| `requirements.lock.txt` | Exact Python packages used by normal setup/runtime verification |
| `requirements.txt` | Supported runtime dependency ranges |
| `requirements-model-build.txt` | Additional ONNX/scikit-learn model-build dependencies |
| `requirements-notebook.txt` | Additional notebook, plotting, download, and training tools |
| `.env.example` | Environment-variable reference; not loaded automatically |
| `vite.config.ts` | Vinext/Vite production build configuration |
| `vite.local.config.ts` | Windows-local Vite development server configuration |
| `tsconfig.json`, `eslint.config.mjs` | TypeScript and lint configuration |
| `pytest.ini` | Python test discovery/configuration |

More focused documentation:

- [DATA_COLLECTION.md](DATA_COLLECTION.md)
- [MULTIVIEW_TRAINING.md](MULTIVIEW_TRAINING.md)
- [V18_20_README.md](V18_20_README.md)
- [MODEL_CARD.md](MODEL_CARD.md)
- [HAND_DISTANCE.md](HAND_DISTANCE.md)
- [HANDOVER_CHECKLIST.md](HANDOVER_CHECKLIST.md)

## Windows setup

### Requirements

- 64-bit Windows 10 or 11;
- 64-bit Python 3.11 or 3.12;
- Node.js 22.13 or newer (`node --version`);
- Corepack/pnpm (`corepack enable`, if pnpm is not already available);
- Microsoft Visual C++ 2015-2022 x64 Redistributable for ONNX Runtime;
- a working USB-NCM driver/interface for the development board;
- board firmware that exposes UDP discovery on 5001 and JLIP/TCP on 5000;
- internet access during first setup if dependencies or detector assets are absent.

Open the project itself in VS Code:

```powershell
cd "C:\path\to\gesture-dashboard-onnx-ncm-camera"
code .
```

Run setup:

```powershell
.\setup_ncm_onnx_dashboard.bat
```

The setup script:

1. finds a supported 64-bit Python;
2. creates `.venv` if needed;
3. upgrades pip and installs `requirements.lock.txt`;
4. confirms the ONNX Runtime CPU provider loads;
5. ensures the detector assets are present (the face-model download is checksum-pinned);
6. installs the pinned pnpm dependencies;
7. rebuilds the artifact integrity manifest;
8. runs the ONNX deployment preflight.

Do not reuse another person's `.venv` or `node_modules`. Native Python/Node packages are machine-specific; rerun setup after transfer.

If the received package must be authenticated, verify its provenance and original hashes **before** setup. The setup script intentionally rebuilds `models/gesture_artifact_manifest.json` from the files on disk, so the regenerated manifest describes the local post-setup bundle rather than proving who supplied it.

### Configure the USB-NCM interface

The host-side USB-NCM adapter must own `192.168.50.1` with prefix length `30` (`255.255.255.252`). The board must own `192.168.50.2`. No gateway or DNS entry is required for this point-to-point subnet.

First identify the adapter:

```powershell
Get-NetAdapter
Get-NetIPAddress -AddressFamily IPv4 |
  Where-Object IPAddress -eq "192.168.50.1"
```

Use Windows network settings to assign the address to the USB-NCM adapter, or have an administrator run the equivalent command after replacing the placeholder with the verified adapter name:

```powershell
New-NetIPAddress `
  -InterfaceAlias "<USB-NCM adapter name>" `
  -IPAddress "192.168.50.1" `
  -PrefixLength 30
```

Do not assign `192.168.50.1` to Wi-Fi or ordinary Ethernet. Then run:

```powershell
.\check_ncm_link.bat
```

This diagnostic is read-only. It reports the host address/prefix, neighbor/ARP state, route source, and whether TCP 5000 accepts a connection.

### Configuration variables

`.env.example` documents defaults, but it is **not automatically loaded**. Set overrides in the same PowerShell session before launching:

```powershell
$env:NCM_HOST_IP = "192.168.50.1"
$env:NCM_DEVICE_IP = "192.168.50.2"
$env:NCM_TCP_PORT = "5000"
$env:NCM_DISCOVERY_PORT = "5001"
$env:NCM_DISCOVERY_PAYLOAD = "JL-CAMERA-DISCOVER"
$env:NCM_ROTATE_180 = "false"
$env:NCM_NODE_HEAP_MB = "1536"
$env:GESTURE_COLLECTION_DIR = "D:\Data-Collection"
.\start_ncm_onnx_dashboard.bat
```

`NCM_NODE_HEAP_MB` controls the temporary Node/Vinext build heap and accepts
values from 768 through 8192 MB; the launcher defaults to 1536 MB. Other
supported NCM variables include connect/receive/discovery timeouts, reconnect
delay, maximum JPEG bytes, and auto-connect; see `.env.example` and
`backend/ncm_camera.py`. Useful runtime paths include `GESTURE_MODELS_DIR`,
`GESTURE_FEEDBACK_DIR`, `GESTURE_COLLECTION_DIR`, and `GESTURE_LOG_DIR`.

The standard start script deliberately forces production safeguards: the manifest is required, forced learning is disabled, and artifact reload/rollback endpoints are disabled.

## Running the applications

### A. Full dashboard: the strict 10-FPS application

```powershell
.\start_ncm_onnx_dashboard.bat
```

To launch without automatically opening a browser:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\start_ncm_onnx_local.ps1 `
  -NoBrowser
```

Stop it with:

```powershell
.\stop_ncm_onnx_dashboard.bat
```

Runtime files:

- `.runtime/backend.stdout.log`
- `.runtime/backend.stderr.log`
- `.runtime/frontend.stdout.log`
- `.runtime/frontend.stderr.log`
- `.runtime/logs/backend.jsonl`
- `.runtime/backend.pid`
- `.runtime/frontend.pid`

### B. Manual development mode

Use two PowerShell terminals from the project root.

Terminal 1 - backend:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:GESTURE_ENVIRONMENT = "development"
$env:GESTURE_REQUIRE_ARTIFACT_MANIFEST = "true"
.\.venv\Scripts\python.exe -m uvicorn backend.app:app `
  --host 127.0.0.1 `
  --port 8200
```

Terminal 2 - frontend:

```powershell
$env:NEXT_PUBLIC_GESTURE_API_URL = "http://127.0.0.1:8200"
pnpm dev
```

`pnpm dev` uses `vite.local.config.ts` and serves `127.0.0.1:3200`. Set `NEXT_PUBLIC_GESTURE_API_URL` before starting the frontend because it is compiled into the client bundle.

### C. Backend/API only

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m uvicorn backend.app:app `
  --host 127.0.0.1 `
  --port 8200
```

Then use <http://127.0.0.1:8200/docs> or the endpoints listed below.

### D. Standalone Python/OpenCV viewer

Interactive launcher:

```powershell
.\run_live_camera.bat
```

Choose `1` for a PC webcam or `2` for the USB-NCM board. The batch file enables
the `responsive` profile. The HUD reports processing time and the cumulative
number of stale source frames replaced by newer ones.
Both sources use the 18 commands above. Fist mutes, Thumbs Down reduces volume,
and Open Palm accepts image XY −160° to −20°, inclusive.

Direct PC-webcam commands:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_live_camera.py --source webcam
.\.venv\Scripts\python.exe .\scripts\run_live_camera.py --source webcam --webcam-id 1
```

Direct NCM command:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_live_camera.py --source ncm
```

For an A/B comparison with the former controller timing, add
`--runtime-profile legacy`. The responsive profile changes controller timing
while latest-frame scheduling remains enabled; the Python preview continues to
use the qualified ONNX classifier and preserves the same gestures and feature
contract.

Press `q` or `Esc` in the OpenCV window to exit. The overlay shows the skeleton, predicted gesture, confidence, action, known mass, and observed processing FPS.

The browser dashboard's Live and Feedback NCM previews show a bounding box,
21 landmark dots and a skeleton for each detected hand, including a hand whose
gesture is rejected. Every prediction carries `ncm_preview_jpeg_base64` for
the exact processed JPEG; the browser paints that JPEG and its landmarks in one
canvas update. This preview follows processing FPS rather than an independent
MJPEG stream. Its visual boxes enclose current landmarks; the detector's
internal ROI/crop and gesture acceptance rules are unchanged.

The standalone NCM path currently hard-codes `192.168.50.1 -> 192.168.50.2:5000`; its address does not come from `.env.example`. Change `scripts/run_live_camera.py` if a different board subnet is required.

### E. Raw ONNX example

`examples/onnx_inference_example.py` accepts one already prepared 76-number JSON array:

```powershell
.\.venv\Scripts\python.exe .\examples\onnx_inference_example.py `
  --features-json .\features.json
```

It demonstrates raw model probabilities only. It does not perform image decoding, MediaPipe detection, geometry checks, temporal gating, or action execution.

### F. Notebook live test

Install the notebook dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
```

Open `v18_20.ipynb` in VS Code and select the project's `.venv` kernel. The opt-in live helper in `research/live_camera.py` supports `ncm`, `webcam`, and Colab sources, consumes the latest observation at no more than 10 FPS, and returns records for inspection. NCM notebook mode expects the backend on port 8200.

## Using the dashboard

The five tabs are:

| Tab | Purpose |
|---|---|
| **01 Live** | Connect/disconnect the board, watch preview/landmarks, inspect the decision, run the uploaded-media demo |
| **02 Analytics** | Inspect decisions, processing timing, recent actions, and release metric CSVs |
| **03 Feedback** | Save a reviewed correction or attempt a validation-gated Safe Learn update |
| **04 Setup** | Inspect model/artifact readiness, runtime configuration, NCM state, and setup guidance |
| **05 Data Collection** | Collect balanced, human-reviewed JPEG/JSON training records |

Recommended live sequence:

1. Select **Run UDP discovery** and confirm a reply from `192.168.50.2:5001`.
2. Select **Connect board camera**.
3. Confirm `Connected`, increasing frame count, a moving preview, and zero CRC/header/JPEG errors.
4. Place one hand inside the frame and hold a gesture until the three-frame/hold gate confirms it.
5. Check the candidate class, final runtime result, confidence, known mass, stability, and processing time.
6. Upload an image or a video up to 60 seconds if the browser action demo is needed.
7. Use Range Diagnostics for a controlled distance test and CSV export; do not treat apparent hand size as absolute depth without user calibration.

Dashboard action history/runtime aggregates are held in backend memory and reset on restart. Range-test rows live in browser component state until export/reload. Browser recording creates a 10-FPS canvas WebM demo; it is separate from NCM capture and requires a compatible browser such as current Chrome or Edge.

### Main NCM/API endpoints

| Endpoint | Purpose |
|---|---|
| `GET /livez` | Process liveness |
| `GET /readyz` | Runtime readiness |
| `GET /api/health` | Model, MediaPipe, NCM, config, integrity, and runtime status |
| `GET /api/config` | Public live configuration |
| `GET /api/ncm/status` | NCM connection/counters/error state |
| `POST /api/ncm/discover` | Send the configured UDP discovery packet |
| `POST /api/ncm/connect` | Start the reconnecting NCM client |
| `POST /api/ncm/disconnect` | Stop the NCM client |
| `GET /api/ncm/frame.jpg` | Latest validated board JPEG |
| `GET /api/ncm/stream.mjpg` | Browser MJPEG preview |
| `WS /ws/ncm-live` | Server-pushed NCM predictions; browser sends commands, not frames |
| `WS /ws/live` | Generic byte-frame inference WebSocket for another local client |
| `POST /api/predict-image` | Run a still image through the stabilized pipeline |
| `GET /api/models` | Active/available model state |
| `GET /api/artifacts` | Artifact paths and integrity status |
| `GET /api/metrics` | Release metric CSV data |
| `GET /api/runtime-metrics` | In-memory runtime summary |
| `GET /api/actions` | Recent in-memory confirmed action history |
| `GET/POST /api/feedback` | Feedback summary/save |
| `/api/collection/*` | Participant, freeze, save, list, image, and delete operations |

OpenAPI at `/docs` is the authoritative request/response reference for REST routes.

## Collecting and retraining data

### Choose the correct workflow

| Goal | Workflow |
|---|---|
| Run the supplied release | Do not retrain; run setup/preflight and use `models/` |
| Collect normal commands and hard negatives | Dashboard **05 Data Collection** |
| Collect only technical multi-angle direction data | `scripts/capture_multiview_data.py` |
| Audit or train a participant-isolated replacement candidate | `scripts/train_multiview_model.py` |
| Reproduce/review the v18_20 experiment | `v18_20.ipynb` plus `research/v18_20.py` |
| Convert the older sibling 15-class model | `scripts/build_eight_gesture_model.py` with explicit external source/cache paths |

### Dashboard collection

Set a writable collection root before starting if `D:\Data-Collection` is not appropriate:

```powershell
$env:GESTURE_COLLECTION_DIR = "C:\GestureData"
.\start_ncm_onnx_dashboard.bat
```

In **05 Data Collection**:

Choose **Six new gestures** to capture the Progress Bar, Brightness, Call, and
Stop Holder poses. The dashboard and standalone live camera share this
collection. See [DATA_COLLECTION.md](DATA_COLLECTION.md) for the pose labels,
capture controls, and storage path.

For original commands and negatives:

1. create/reuse an anonymous participant ID;
2. follow the displayed label, view, hand, finger orientation, light, and distance prompt;
3. capture, review the frozen image, and confirm or retake;
4. collect 12 varied images per prompt (3 for each hand/orientation group on single-hand prompts);
5. use **Go to no-gesture collection** or **Jump to a section** to focus on negatives;
6. skip and revisit sections as needed;
7. delete incorrect samples using the UI so both JPEG and JSON are removed together.

The saved structure is:

```text
<collection-root>/
  dataset.json
  participants/
    person-001/
      participant.json
      <label>/<view>/<session-id>/
        <sample-id>.jpg
        <sample-id>.json
```

The JPEG is the original board frame without overlay. The JSON holds the reviewed label, provenance, hand/view/lighting/distance fields, prompt group, training use, checksum, frame ID, and any available landmarks/features/diagnostics. Saving images does not retrain the model or invoke Safe Learn. Resting Dorsal/Fist, everyday pointing, and two-hand scenes are marked `context_only`; occlusion and no-hand scenes are `detector_only`. They remain reviewed raw images and are excluded from the single-hand landmark classifier. Only distinct hand shapes with valid landmarks enter that classifier's training set.

Collect with consent and anonymous IDs. Images can contain faces. Back up the entire collection root, including every JSON sidecar.

### Audit a dashboard collection

Install training dependencies first:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
```

Run an audit without fitting a model:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_multiview_model `
  --dataset "D:\Data-Collection" `
  --audit-only
```

The reader verifies schema, labels, file paths, checksums, duplicate images, and participant-isolated train/validation/test assignment. Raw images without valid 21-point landmarks remain reported raw cases; the 76-D classifier cannot learn directly from pixels.

### Technical multiview capture

With the dashboard/backend running and NCM connected:

```powershell
.\.venv\Scripts\python.exe -m scripts.capture_multiview_data `
  --participant operator-001 `
  --source ncm
```

For a PC webcam:

```powershell
.\.venv\Scripts\python.exe -m scripts.capture_multiview_data `
  --participant operator-001 `
  --source webcam `
  --webcam-device 0
```

Controls: `Space` accepts a reviewed matching frame, `N` skips the current label/view bucket, and `Esc` exits while retaining prior saves. The default is eight samples for each of eight viewpoints across the four directional commands, or 256 images per participant. Output defaults to `data/multiview/`.

### Train and qualify a multiview candidate

Audit first:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_multiview_model --audit-only
```

Train only after coverage passes:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_multiview_model
```

The workflow validates participant isolation, balances the training set, exports `artifacts/multiview/candidate.onnx`, and compares it with production on public and captured untouched tests. It never overwrites `models/gesture_mlp_production.onnx`. `--allow-incomplete-coverage` creates an explicitly exploratory candidate that cannot qualify for release.

At least seven participants are needed by the current minimum split rules, and deterministic 70/15/15 allocation can require more. See [MULTIVIEW_TRAINING.md](MULTIVIEW_TRAINING.md) for exact per-split coverage gates.

There is no automatic production-promotion command for the multiview candidate. Copying only `candidate.onnx` will fail the metadata/manifest contract. A maintainer must create a complete versioned release after offline qualification and live NCM acceptance.

### Rebuild and verify the current model

The current balanced candidate and its participant-disjoint offline evaluation
are produced by:

```powershell
.\.venv\Scripts\python.exe -m scripts.collect_stop_inverted_data
.\.venv\Scripts\python.exe -m scripts.train_stop_inverted
.\.venv\Scripts\python.exe -m scripts.train_stop_inverted --evaluate
```

Training leaves the active model untouched. Review the data audit, offline
holdout scores, and physical-camera behavior before promoting a retrained
candidate with:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_stop_inverted --install
.\.venv\Scripts\python.exe -m scripts.onnx_preflight
```

Promotion replaces the model/config/metadata/cache unit and rebuilds the
manifest and preserves the previous bundle under `artifacts/stop_inverted/previous_release`.
The evaluation and data audit are in `artifacts/stop_inverted/`. It does not
certify live low-resolution webcam performance. The twelve-command training
script is retained as the historical base-data preparation stage.

The `reverse palm.mp4` camera correction measures Stop-inverted joint angles
and finger reaches in source-image pixels. A clearly open thumb and four long,
straight fingers on a confidently identified back of the hand can recover
`stop_inverted` when the classifier reports another label or low vocabulary
mass. Low-mass recovery requires a 0.45-second hold; available world landmarks
must also support extended fingers, and negative feedback disables recovery.
The inclusive upper XY semicircle remains the allowed rotation range.
Approximate overlay traces and their replay report are under
`artifacts/stop_inverted/reverse_palm_review/`. These screen-recording traces
do not independently verify the camera detector or depth estimates. Restart
the live-camera process or backend after updating the Python runtime.

The `left.mp4` correction adds horizontal index-pointing recovery with the
thumb tucked, bent, or extended. It checks folded fingers and two narrow
edge-on silhouettes in source-image pixels; available world landmarks must
confirm one extended index. A low vocabulary score requires a 0.50-second
hold, and reviewed negative feedback disables this recovery. The original
Left/Right calibration is retained. Screen-overlay traces and replay evidence
are under `artifacts/left_video_review/`; they do not independently verify
camera detection or depth.

### Historical v18_20 model work (do not deploy)

The executed `v18_20.ipynb` preserves the earlier eight-command narrative. It
uses `research/v18_20.py`, inputs under `data/v18_20/`, and evidence under
`artifacts/v18_20/`; none of those files describe current production.

The notebook's default switches are read-only (`INSTALL_REQUIREMENTS`, `REBUILD_DATA`, `RETRAIN`, and `RUN_LIVE_CAMERA` are false). Enable only the stages you intend to run.

If source inputs must be rebuilt, review the HaGRID, Dorsal Hands, and 11K Hands licensing/provenance in `data/v18_20/sources.json` and [V18_20_README.md](V18_20_README.md), then run:

```powershell
.\.venv\Scripts\python.exe -m scripts.collect_v18_20_data --source all
```

Network downloads are large and dataset licenses still apply. Open the notebook, keep test data out of model/threshold selection, run the training/evaluation cells, and inspect the generated candidate and audit evidence.

Historical evaluation without deployment:

```powershell
.\.venv\Scripts\python.exe -m scripts.qualify_v18_20
```

Do not run the historical evaluator with `--deploy`; that would attempt to
replace the current twelve-command release with obsolete evidence. After any
intentional current-release change, run:

```powershell
.\.venv\Scripts\python.exe .\scripts\build_artifact_manifest.py
.\.venv\Scripts\python.exe .\scripts\onnx_preflight.py
.\verify_ncm_onnx_release.bat
```

The manifest proves file integrity/consistency, not real-camera accuracy.

### Developer-only and legacy tools

- `scripts/build_eight_gesture_model.py` converts an older 15-output sibling model. Its defaults require sibling `gesture-dashboard-onnx` and `gesture-dashboard-joblib` folders and it writes into `models/`; it is not the current ten-command workflow.
- `scripts/check_collection_runtime.py` compares against Git history and retained `.runtime` camera cases. It is a developer regression tool and will not work from every clean handover.
- `scripts/create_v18_20_notebook.py` regenerates and overwrites `v18_20.ipynb`; recipients normally open the checked-in notebook instead.
- `scripts/build_artifact_manifest.py` hashes artifacts. It does not qualify a model or repair wrong metadata.

## Implementing the pipeline on iOS

The final handover is `handover_final/v2026.10.08_ios_ncm_final_03/`. Start with its README, then IOS_INTEGRATION.md and NCM_PROTOCOL.md. The maintained guide source is [handover_docs/IOS_INTEGRATION.md](handover_docs/IOS_INTEGRATION.md). It covers Xcode setup, assets, Swift NCM/JLIP transport, JPEG-to-MediaPipe/ONNX wiring, the updated Swift core, parity tests, and the remaining NCM frame-pipeline integration. The iPhone/iPad built-in camera is not part of this path.

The Windows reference is runnable. This is an iOS integration delivery, not a signed app or a completed/validated Xcode project. Apple-platform compilation and physical-device acceptance remain required. Earlier dated handovers are historical snapshots.

## Verification and troubleshooting

### Full automated verification

```powershell
.\verify_ncm_onnx_release.bat
```

This runs `pip check`, the backend pytest suite, ONNX/artifact preflight, TypeScript `--noEmit`, ESLint, and a production frontend build. It does not prove that the physical camera, USB link, lighting, gestures, or iOS port work.

### Run checks individually

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe .\scripts\onnx_preflight.py
.\node_modules\.bin\tsc.cmd --noEmit
.\node_modules\.bin\eslint.cmd . --ignore-pattern dist --ignore-pattern .next
pnpm build
```

### Common problems

| Symptom | What to check |
|---|---|
| Setup cannot create `.venv` | Install 64-bit Python 3.11/3.12 and disable the Microsoft Store alias if it masks the real interpreter |
| ONNX Runtime import/DLL error | Install the Microsoft Visual C++ 2015-2022 x64 Redistributable, reopen PowerShell, rerun setup |
| OpenBLAS allocation/thread errors | Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before Python; supplied scripts already do this |
| Frontend dependencies missing | Install Node >=22.13, enable Corepack, rerun setup |
| Port 3200 or 8200 is occupied | Stop the prior managed instance, inspect `.runtime/*.pid`, and identify the owning process before changing anything |
| `/readyz` returns 503 | Inspect `/api/health`, artifact integrity, detector readiness, and backend error log |
| UDP discovery has no reply | Confirm host `192.168.50.1/30`, board ARP, firmware UDP 5001, and firewall/local-network permission |
| TCP 5000 fails | Check ARP/neighbor state, firmware bind/listen/accept, cable/USB-NCM enumeration, and source adapter |
| Connected but no image | Check JLIP byte order/length, CRC32, JPEG markers, sequence/error counters, and firmware fragmentation |
| Preview works but no action | Inspect detection, pose veto, known mass, confidence, margin, stable frames, hold time, and rejection reason |
| Left and Right are inverted | Remove pixel/UI mirroring or an extra label swap; use the model's one semantic calibration |
| Collection root unavailable | Set `GESTURE_COLLECTION_DIR` to an existing writable folder before startup |
| iOS always rejects near zero mass | Verify orientation/mirroring, landmark order, full 76-D parity, float32 `[1,76]`, and named outputs before changing thresholds |
| iOS corrupts intermittent frames | Implement persistent JLIP reassembly; one `NWConnection.receive` callback is not one JPEG |

If ARP, discovery, and TCP all fail, instrument the firmware path in this order: USB NCM NTB parsing, ARP reply for `192.168.50.2`, UDP `recvfrom(5001)`, TCP `listen/accept(5000)`, JLIP header construction, fragmentation, CRC, and JPEG delivery. The Windows application cannot inspect firmware-internal NTB/RX counters.

## Creating a clean handover package

The safest way to transfer the project is:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\create_handover_zip.ps1
```

The script creates a timestamped ZIP in the parent directory. It excludes machine-local or sensitive/generated content such as `.venv`, `node_modules`, `.runtime`, `.next`, `dist`, caches, feedback, and TypeScript build state. The recipient extracts it, runs setup on their PC, verifies the release, and performs the physical NCM acceptance test.

Do not copy `.runtime/*.pid` files to another machine. The stop/start scripts trust those stored process IDs; a stale ID from a different computer could refer to an unrelated local process. The handover script prevents this by excluding `.runtime/`.

Before transfer:

- run `verify_ncm_onnx_release.bat`;
- review [HANDOVER_CHECKLIST.md](HANDOVER_CHECKLIST.md);
- do not include local adapter state/backups, participant data, feedback images, secrets, or credentials unless deliberately reviewed and approved;
- include the full `models/` release unit and
  `handover_final/v2026.10.07_ios_final_01/` as the current iOS package;
- record the hardware/firmware version and physical board test result separately.

The software preflight and offline metrics are necessary checks, but acceptance still requires all twelve commands and rejection cases on the actual target camera, lighting, mounting, and iOS/Windows hardware.
