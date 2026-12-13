# Collecting images for the next model

## Six new gestures

In **05 Data Collection**, choose **Six new gestures** in **Collection dataset**.
Create or select the participant, then choose the **Gesture**, **Hand surface**,
physical hand, and finger angle. Capture a frame or upload a photo. Check that the
image matches the prompt before choosing **Confirm label & save image**. The
selected label and conditions stay selected until you change them.

Choose **Burst capture (30)** or press **B** with the camera connected to save
up to 30 distinct photos in one pass. Hold the selected pose and gently vary
its position while keeping the same hand, surface, and finger angle. Burst
capture samples frames with a tracked hand for up to 15 seconds, then saves the
photos together. Review them in **Saved images for this section**. Use the
single-image workflow to keep cases where the hand detector misses.

| Live-camera key | Collection label | Pose |
|---|---|---|
| 1 | `progress_bar_forward` | HaGRID Gun, thumb raised and index/middle toward the left edge of the unmirrored preview |
| 2 | `progress_bar_backward` | HaGRID Gun, thumb raised and index/middle toward the right edge of the unmirrored preview |
| 3 | `increase_brightness` | HaGRID Three, index/middle/ring up |
| 4 | `decrease_brightness` | HaGRID Three, index/middle/ring down |
| 5 | `mute_unmute` | HaGRID Call, thumb and little finger extended |
| 6 | `stop_holder_movement` | HaGRID Three3, index/middle/little extended with the Open Palm angle range |

Use both hands separately and collect each pose with the palm and the back of
the hand visible. Vary fingertip tilt toward and away from the camera for each
surface. For Brightness, include close and spread fingers. For Call, vary the
wrist angle and direction. Use the original Left, Right, Up and Down prompts
for single-index poses.

To collect with the standalone Python live camera, run this in PowerShell from
the project folder. Use the same participant ID as in the dashboard.

```powershell
.\run_live_camera.bat --collect-extension person-001
```

Choose the webcam or NCM board camera. Use **1–6** or **Tab** to choose a
gesture, **V** for hand surface, **J** for left or right hand, and **T** for
finger tilt. Press **Space** to save the frame with the displayed label and
conditions. Press **B** for the same 30-frame burst, or press **B** again during
capture to discard that burst. The terminal prints the pose instructions when
you select a target.

Both tools save the original images and reviewed JSON labels under
`D:\Data-Collection\gesture-extension` by default. Use the same
`GESTURE_COLLECTION_DIR` for both tools if you set a custom root. The dashboard
can review and delete photos saved from either tool. These captures are for a
future extension training run. Model Training uses the original dataset.

## Original command collection

Open Palm positives must stay within source-image XY −160° to −20°, inclusive
(upright −90°, tilted at most 70° toward either side). Stop inverted keeps
XY −145° to −35°, inclusive (up ±55°). Open-hand poses beyond their respective
limits belong in `no_gesture`, including horizontal
poses. Review older Open Palm and Stop inverted captures outside the new band
before using them in another training run.

Open **05 Data Collection** at http://127.0.0.1:3200.

1. Choose **Webcam** or **NCM camera**. Authorize the browser webcam when prompted, or connect the board for NCM. Create an ID such as `person-001`; reuse that ID for the same person on later visits.
2. Follow **Collect now**, or click **Go to no-gesture collection**. Use **Jump to a section** for resting Dorsal, resting Fist, incidental pointing, near-command or unrelated hand shapes, occlusion, two hands, or no-hand scenes.
3. For single-hand prompts, choose the indicated hand and camera angle. Collect Fist across the upper arc from horizontal left through up to horizontal right, with both hands and a 30-degree pitch toward the camera. Collect lower angles as `no_gesture`. Collect the opposite-facing closed hand under the reverse-facing `no_gesture` prompt. Each hand needs six varied images for these one-orientation prompts; other single-hand prompts need three per hand and orientation. Two-hand and no-hand prompts set the hand condition automatically. Set lighting and distance. Press **Capture image** or **Space** to capture immediately, without a countdown. The live camera and detected hand landmarks are shown side by side.
4. Review the frozen photo and its matching landmark view, then select **Confirm label & save image** or press **Space** again. Choose Retake if needed. The prompt is the human label; a wrong model prediction does not prevent saving.
5. Collect three images in each hand/angle group (12 per prompt). The collector then advances to the next unfinished prompt. You can skip or jump to any prompt. Counts survive server restarts.
6. Saved images for the current prompt appear as thumbnails. Select one or more and use **Delete selected**, or use **Delete last image** in Recent saves. Both ask for confirmation and remove the matching JPEG and JSON label together.

Use **Upload photo** to import an existing frame without connecting a camera.
Choose its original camera source, participant, session, and prompt first, then
review and confirm its label exactly as for a captured image. Imported images
are converted to a JPEG without overlays before analysis; the saved JPEG and
diagnostics describe that same frame.

The original dataset has 72 command prompts and 64 `no_gesture` prompts. Skip sections you cannot complete now and revisit them later. Vary people, both hands, sessions, backgrounds and conditions. Move naturally between photos to capture useful variation. Straight touching index/middle fingers with the thumb tucked can be Peace and are retained as context review, excluded from negative hand-classifier fitting. Positive Fist images marked fingers-away are excluded pending orientation review.

Collect Fist with both hands and genuine camera/wrist-angle variation while
the closed hand stays at or above horizontal. Up-left and up-right are valid;
left-down, right-down and straight-down fists are `no_gesture`, including when
pitched 30 degrees toward the camera. Horizontal left/right are valid boundaries.
Review older downward-positive Fist captures before including them in training. Positive Open Palm examples should point up or tilt at most 70°
toward either side, with the palm surface visible. Palms outside image XY −160°
to −20° belong in reviewed `no_gesture` hard-negative coverage so they cannot
enable object tracking. Collect upright and rotated Fists with both hands.
Capture opposite-facing closed fists and the distinct partly bent hand shapes
described by the `no_gesture` prompts. Opposite-facing fist examples remain
context-only because static 2-D landmarks can be ambiguous. Older samples from
the thumb-and-little, generic three-finger, and one-finger-curled Dorsal prompts
remain on disk for review and are excluded from training.

## Video Lab

Open **06 Video Lab** to record with the selected webcam/NCM camera or upload an
MP4, WebM, MOV, or AVI. Uploads are limited to **five minutes and 256 MB**. Use the
actual deployment camera and retain the full frame with the whole hand visible.
The arm and body may be cropped for every active command. Dorsal is collected only as `no_gesture`. Give the same person the same anonymous ID
across recordings and sessions.

- Valid command clips: about 5–10 seconds, including neutral, presentation,
  hold, and release. Record all twelve commands with both hands.
- Difficult negatives: about 10–20 seconds per scenario, including relaxed
  standing, hands on thighs/desks, folded arms, opposite-facing fists, partial
  shapes, object use, and cropped body landmarks.
- Everyday activity: about 2–5 minutes of ordinary movement. Include natural
  pauses, reaching, walking/turning, typing, multiple hands, and no hands.

Review the original video, add non-overlapping start/end spans, and confirm the
labels. Each positive span represents **one intended action** for evaluation.
Choose a negative subtype for `no_gesture`. Mark ambiguous transitions
`uncertain`; unlabeled/uncertain time is replayed but excluded from scored
exposure. Label based on the recording, never the model's prediction. Record
matched valid and relaxed cases with the same person, setting, and lighting.

**Extract reviewed frames** saves portable JPEG/JSON rows into the existing
participant collection. A one-second sampling interval is a starting point;
review the resulting photos and remove near duplicates. Detection failures are
still saved as reviewed raw images. Context/detector cases remain excluded from
static fitting. Originals and annotation versions stay under `videos/clips/`.
When annotations change, old extracted frames whose labels no longer match
are excluded from fitting; extract the revised spans again.

**Evaluate clip** replays the full hand detection, geometry,
temporal hold, cooldown, release, and action pipeline at recorded timestamps.
It uses an isolated detector and does not send actions to the live dashboard.
Select production or a completed training candidate. Reports include false
actions per hour of labeled negative time, per-command event recall, missed
commands, wrong commands, duplicates, latency, coverage, and an event timeline.
Replay freezes the base ONNX classifier and disables the mutable live-feedback
adapter so a comparison cannot change while the job runs. Reports record the
model identity and adapter policy.
Short exposure is a pilot measurement, not evidence of a zero-error system.

## Model Training and results

Open **07 Model Training**:

1. Run **Audit dataset** after collecting photos or extracting reviewed video
   spans. The audit shows usable features, exclusions, per-class coverage, and
   deterministic participant-isolated training/validation/test assignment.
2. Collect usable training and validation participants before **Train candidate**.
   The worker trains all twelve commands plus internal rejection, retaining
   public data and capping captured-data repeats. Context-only examples do not
   enter the hand classifier. Epoch selection uses validation data.
3. Inspect validation metrics, ONNX parity, and job logs. Incomplete class/person
   coverage is reported as exploratory, even when training completes.
4. Run **Evaluate candidate** to score the frozen public and camera test
   snapshots. Use new independent clips in Video Lab for full-runtime evidence.
5. Download the candidate and JSON report for review. Candidate training and
   evaluation do not promote a model into the running production pipeline.

Jobs run in an isolated Python process with bounded numerical threads, support
cancellation, and retain reports under `artifacts/model_lab/<job-id>/`. Training
dependencies come from `requirements-notebook.txt`. An interrupted job is
reported as failed after restart. The older multi-view script targets a legacy
taxonomy; use Model Training for the twelve-command workflow.

## Hand-only recognition

The Dorsal hard-negative prompts use four extended fingers outside the
Stop inverted angle range. The separate Brightness Down prompt uses the index,
middle, and ring fingers with the little finger folded, including back-of-hand
views. Reviewed legacy Dorsal images retain their files and provenance. Model
Lab maps the retired Dorsal label to rejection before balancing or evaluation.

A relaxed hand that exactly matches a command may qualify because body posture no longer distinguishes intent. Review such frames carefully and keep ambiguous examples out of classifier training. For the cropped Dorsal prompt, use the same four-finger pose and angle range as the other Dorsal negatives.

The unmirrored board camera retains its calibration: image-right is **Left**, image-left is **Right**, image-up is **Up**. Follow the written instructions; do not reverse labels to match an incorrect prediction.

## Storage and privacy

The default is `D:\Data-Collection`. All gesture folders are created when you create a participant. Photos are organized like:

```text
D:\Data-Collection\
  dataset.json
  participants\
    person-001\
      participant.json
      up\casual\session-20260909...\
        <image-id>.jpg
        <image-id>.json
      open_palm\front\...
      no_gesture\face_ear\...
    person-002\...
```

JPEGs are original selected-camera frames without skeletons or overlays. Each matching JSON contains the confirmed label, source, participant/session/view, prompt group, training use, hand, finger angle, lighting, distance, timestamp, checksum and frame ID. Available landmarks/features and model output are diagnostics, never automatic labels. The frozen photo and diagnostics come from the same processed frame.

Collect with participants' permission. Use anonymous IDs; images can still contain faces. This collector does not upload images. Back up the entire folder including JSON files. To change storage, set `GESTURE_COLLECTION_DIR` before starting the backend. Missing or unwritable storage produces an error, not a silent save elsewhere.

## Future retraining

Give the matching dataset folder, including its `dataset.json` and participant
folders, for a future training run. Saving images only adds reviewed samples.

Audit without training:

```powershell
.venv\Scripts\python.exe -m scripts.run_model_lab_job --kind audit --dataset D:\Data-Collection --output artifacts/model_lab/manual-audit
```

The reader supports all twelve commands and `no_gesture`, verifies checksums, deduplicates images, and keeps every participant wholly in one train/validation/test split. Audit output separates cases needing landmark review from examples excluded by design. Resting poses that could have the same hand shape as an intentional command, two-hand relationships, occlusion and no-hand scenes remain reviewed raw images for context or detector work; they are not fitted as contradictory labels into the 76-feature single-hand classifier. Only distinct hand-shape cases with valid landmarks enter that classifier's training set.

Candidate training from Model Training writes to `artifacts/model_lab`, never production. More participants may be needed to fill independent splits; never put one person's images in multiple splits to satisfy coverage. [MULTIVIEW_TRAINING.md](MULTIVIEW_TRAINING.md) describes the legacy directional workflow.

## Recognition changes

- Live classification uses hand landmarks with a cached face detector to reject compact face/ear candidates. Body position and clothing do not define gesture intent. Large foreground hands and fingertip-only face overlap remain allowed; move small hands away from the face if the guard rejects them.
- Directions require the index itself to be extended and prominent, including a model-supported side-view path.
- Recovery uses enhanced full-frame and recent-hand crops, alternating with global search. Fresh observations must pass normal selection and gesture holds; missing landmarks cannot execute actions. Brief tracking gaps do not immediately re-arm a held command.
- Strong model-agreed index/palm geometry can handle moderate vocabulary uncertainty after a longer hold. Very low vocabulary mass and reviewed-negative vetoes remain rejected.
- Rejected candidates are not drawn as accepted skeletons; raw diagnostics remain available. Class scores are marked as candidates when no command is accepted.

The live detector uses MediaPipe Hand Landmarker plus the bundled BlazeFace asset. Face checks refresh at most every 200 ms, and recovery now uses the normal 0.55 detection/presence floors. Implausibly collapsed, incomplete or undersized candidates are excluded before tracking and overlays. Inspect `quality.detector.rejected_candidates` when reviewing a failure. These are runtime filters; collecting detector-only images still does not retrain MediaPipe. Pose is not a required runtime asset or setup download.

These are runtime improvements, not a retrained model or a promise to recognize every customer pose. Low-resolution/occluded fingers can still be ambiguous. Collect remaining failures and test on unseen participants after retraining.
