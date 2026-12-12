#!/usr/bin/env python3
"""
Standalone real-time gesture recognition with ONNX and HaGRID poses
Runs directly in an OpenCV window on your PC without starting the web server.

Usage:
  python scripts/run_live_camera.py                 # Uses default PC webcam
  python scripts/run_live_camera.py --source ncm    # Connects to USB-NCM Board Camera (192.168.50.2:5000)
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Ensure thread limit for OpenBLAS on Windows
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Auto-detect virtualenv if running outside .venv
try:
    import cv2
except ModuleNotFoundError:
    venv_py = (PROJECT_ROOT / ".venv" / "Scripts" / "python.exe") if os.name == "nt" else (PROJECT_ROOT / ".venv" / "bin" / "python")
    if venv_py.is_file() and Path(sys.executable).resolve() != venv_py.resolve():
        import subprocess
        res = subprocess.run([str(venv_py)] + sys.argv, cwd=str(PROJECT_ROOT))
        sys.exit(res.returncode)
    raise

import cv2
import numpy as np

from backend.config import EXTRA_GESTURE_ACTIONS, GESTURE_TO_ACTION, load_runtime_config
from backend.data_collection import (
    BURST_FRAME_COUNT,
    CollectionBurst,
    CollectionStore,
    EXTENSION_INSTRUCTIONS,
    EXTENSION_VIEWS,
    identifier,
)
from backend.model_runtime import InferenceEngine, RuntimeSession
from backend.ncm_camera import NcmCameraClient, NcmCameraConfig
from backend.storage import FeedbackRecord, FeedbackStore


def _apply_runtime_profile(config, profile: str) -> None:
    """Apply standalone preview timing without changing model calibration."""
    if profile == "legacy":
        return
    if profile != "responsive":
        raise ValueError(f"Unknown runtime profile: {profile}")
    config.responsive_confirmation = True
    config.stable_frames_required = 2
    config.release_frames_required = 2
    config.minimum_hold_seconds = 0.0
    config.action_cooldown_seconds = 0.0
    config.confirmation_window_frames = 3
    config.confirmation_votes_required = 2
    config.directional_fallback_hold_seconds = 0.25
    config.supported_hand_hold_seconds = 0.30
    config.stop_fallback_hold_seconds = 0.30
    config.peace_fallback_hold_seconds = 0.35


class LatestWebcamFrame:
    """Continuously drain OpenCV capture and retain only the newest frame."""

    def __init__(self, capture) -> None:
        self.capture = capture
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_id = 0
        self._frame: np.ndarray | None = None
        self._captured_at = 0.0
        self._read_failures = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="latest-webcam-frame",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.capture.read()
            if not ok or frame is None:
                with self._condition:
                    self._read_failures += 1
                    self._condition.notify_all()
                self._stop.wait(0.01)
                continue
            with self._condition:
                self._frame_id += 1
                self._frame = frame
                self._captured_at = time.monotonic()
                self._read_failures = 0
                self._condition.notify_all()

    def wait_for_frame(
        self, after_frame_id: int, timeout_seconds: float = 0.2
    ) -> tuple[int, np.ndarray | None, float]:
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        with self._condition:
            while (
                self._frame_id <= after_frame_id
                and not self._stop.is_set()
                and time.monotonic() < deadline
            ):
                self._condition.wait(max(0.0, deadline - time.monotonic()))
            return self._frame_id, self._frame, self._captured_at

    def stop(self) -> None:
        self._stop.set()
        try:
            self.capture.release()
        finally:
            with self._condition:
                self._condition.notify_all()
            thread = self._thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.0)
            self._thread = None


def _scheduler_result(
    result: dict, *, source_frame_id: int, replaced_frames: int
) -> dict:
    result["frame_scheduler"] = {
        "policy": "latest_frame_only",
        "source_frame_id": int(source_frame_id),
        "replaced_frames": int(replaced_frames),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live eighteen-command gesture recognition"
    )
    parser.add_argument(
        "--source",
        choices=["webcam", "ncm"],
        default="webcam",
        help="Video source: 'webcam' (default) or 'ncm' (development board)",
    )
    parser.add_argument(
        "--webcam-id",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--runtime-profile",
        choices=["responsive", "legacy"],
        default="responsive",
        help="Controller timing profile (default: responsive)",
    )
    parser.add_argument(
        "--collect-extension",
        metavar="PARTICIPANT_ID",
        help="Collect reviewed photos for the six new gestures under this participant ID.",
    )
    args = parser.parse_args()
    extension = None
    if args.collect_extension is not None:
        try:
            participant = identifier(args.collect_extension, "Participant ID")
            extension = ExtensionCapture(CollectionStore(extension=True), participant, args.source)
        except ValueError as error:
            parser.error(str(error))

    print("Loading models and runtime configuration...")
    config = load_runtime_config()
    _apply_runtime_profile(config, args.runtime_profile)
    profile_title = args.runtime_profile.capitalize()
    engine = InferenceEngine(config)
    session = RuntimeSession(config)

    print(f"Commands ({len(config.command_actions)}):")
    for gesture, action in config.command_actions.items():
        print(f"  {gesture:<12} -> {action}")
    print("Stop inverted: Return to main position, only within image XY -145 to -35 degrees (up +/-55 degrees).")
    print("Open Palm accepts image XY -160 to -20 degrees (up +/-70 degrees); outside it is no_gesture.")
    print("Hand-only detection: body position and clothing do not block gestures.")
    print("A valid gesture takes priority over the other hand's no_gesture, regardless of distance.")
    print("Face filtering removed: gestures can qualify in front of the face.\n")
    print(
        f"Runtime profile: {args.runtime_profile} | model: ONNX | "
        f"frame admission: latest only, {config.target_fps:.0f} FPS maximum"
    )
    if config.responsive_confirmation:
        print(
            "Confirmation: strong 92%/25% margin is immediate; otherwise 2 of 3. "
            "A confirmed no-gesture rearms repeats.\n"
        )

    status = engine.status()
    if not status.get("ready"):
        print(f"Error: InferenceEngine is not ready: {status}")
        return

    print("Models loaded successfully!")
    print("----------------------------------------------------------------------")
    print("   [SPACE] / [c] : Save 1 photo of the selected gesture")
    print("   [TAB] / [g]   : Cycle to the next target")
    if extension is not None:
        print(f"   Collecting six new gestures for {extension.participant_id} in {extension.store.root}")
        for _, _, _, action, hint in EXTENSION_TARGETS:
            print(f"   [{hint}]           : {action}")
        print("   [v]           : Change palm side / back of hand")
        print("   [j]           : Change left / right hand")
        print("   [t]           : Change fingers toward / away from camera")
        print("   [b]           : Start a 30-frame burst in the selected pose. Press again to cancel capture.")
    else:
        print("   [b]           : Start 30-frame BURST of active gesture (tilt/rotate hand)")
        print("   [0] - [9]     : Quick-jump to target gesture:")
        print("                   0: no_gesture    1: fist         2: open_palm")
        print("                   3: peace         4: like         5: thumb_down")
        print("                   6: ok            7: rock         8: stop_inverted")
        print("                   9 / [: left      ] / o: right    - / u: up    = / d: down")
    print("   [h]           : Toggle on-screen cheatsheet & gesture menu")
    print("   [r]           : Reset hand selection")
    print("   [q] / [ESC]   : Exit live camera")
    print("----------------------------------------------------------------------\n")
    recorder = LiveFeedbackRecorder(config, extension=extension)
    window_controls = "(SPACE: 1x, b: burst 30, TAB: select, h: help, q: exit)"
    if extension is not None:
        recorder.announce_target()
        window_controls = "(SPACE: save, B: burst 30, TAB: select, H: help)"

    if args.source == "ncm":
        print("Connecting to USB-NCM camera at 192.168.50.2:5000...")
        ncm_config = NcmCameraConfig(host_ip="192.168.50.1", device_ip="192.168.50.2", tcp_port=5000)
        client = NcmCameraClient(ncm_config)
        client.start()
        
        window_title = f"{profile_title} ONNX Gesture Recognition - USB-NCM {window_controls}"
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_title, 960, 720)

        last_frame_id = -1
        replaced_frames = 0
        next_inference_at = 0.0
        interval_seconds = config.frame_interval_ms / 1000.0
        latest_result = None
        latest_raw_frame = None
        try:
            while True:
                remaining = next_inference_at - time.monotonic()
                if remaining > 0.0:
                    wait_ms = max(1, min(30, round(remaining * 1000)))
                    if _handle_key(cv2.waitKey(wait_ms), session, recorder, latest_result, latest_raw_frame):
                        break
                    continue
                frame_id, jpeg_bytes = client.wait_for_frame(
                    last_frame_id, timeout_seconds=0.05
                )
                if jpeg_bytes is None or frame_id == last_frame_id:
                    if extension is not None:
                        recorder.poll_extension_burst()
                    # Check connection status
                    status = client.status()
                    if not status.get("connected"):
                        display = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(
                            display,
                            f"Connecting to NCM ({status.get('state', 'connecting')})...",
                            (30, 240),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 165, 255),
                            2,
                        )
                        cv2.imshow(window_title, display)
                        if _handle_key(cv2.waitKey(30), session, recorder, latest_result, latest_raw_frame):
                            break
                    continue

                if last_frame_id >= 0:
                    replaced_frames += max(0, frame_id - last_frame_id - 1)
                last_frame_id = frame_id
                frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    raw_frame = frame.copy()
                    latest_raw_frame = raw_frame
                    admitted_at = time.monotonic()
                    next_inference_at = admitted_at + interval_seconds
                    # Decode once: the same BGR frame goes to inference and display.
                    result = engine.process_frame(frame, session, now=admitted_at)
                    latest_result = result
                    _scheduler_result(
                        result,
                        source_frame_id=frame_id,
                        replaced_frames=replaced_frames,
                    )
                    if extension is not None:
                        extension.observe(jpeg_bytes)
                    if recorder.is_burst_active:
                        recorder.step_burst(result, raw_frame)
                    _draw_overlay(frame, result)
                    recorder.draw_hud(frame)
                    cv2.imshow(window_title, frame)

                if _handle_key(
                    cv2.waitKey(1),
                    session,
                    recorder,
                    latest_result,
                    latest_raw_frame,
                ):
                    break
        finally:
            client.stop()
            cv2.destroyAllWindows()
            engine.close()
            recorder.close()

    else:
        print(f"Opening PC Webcam (Index {args.webcam_id})...")
        cap = cv2.VideoCapture(args.webcam_id)
        if not cap.isOpened():
            print(f"Error: Could not open webcam at index {args.webcam_id}.")
            return

        # The default driver mode is often 640x480. Request more source detail
        # for fingers at 1 m+; unsupported modes fall back through the driver.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print(f"Webcam capture: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))} x "
              f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

        window_title = f"{profile_title} ONNX Gesture Recognition - PC Webcam {window_controls}"
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_title, 960, 720)

        source = LatestWebcamFrame(cap)
        source.start()
        last_frame_id = -1
        replaced_frames = 0
        next_inference_at = 0.0
        interval_seconds = config.frame_interval_ms / 1000.0
        latest_result = None
        latest_raw_frame = None
        try:
            while True:
                remaining = next_inference_at - time.monotonic()
                if remaining > 0.0:
                    wait_ms = max(1, min(30, round(remaining * 1000)))
                    if _handle_key(cv2.waitKey(wait_ms), session, recorder, latest_result, latest_raw_frame):
                        break
                    continue
                frame_id, frame, captured_at = source.wait_for_frame(
                    last_frame_id, timeout_seconds=0.05
                )
                if frame is None or frame_id == last_frame_id:
                    if _handle_key(cv2.waitKey(10), session, recorder, latest_result, latest_raw_frame):
                        break
                    continue
                if last_frame_id >= 0:
                    replaced_frames += max(0, frame_id - last_frame_id - 1)
                last_frame_id = frame_id
                raw_frame = frame.copy()
                latest_raw_frame = raw_frame
                admitted_at = time.monotonic()
                next_inference_at = admitted_at + interval_seconds
                # Pass BGR directly; avoid an unnecessary JPEG encode/decode pair.
                result = engine.process_frame(frame, session, now=captured_at)
                latest_result = result
                _scheduler_result(
                    result,
                    source_frame_id=frame_id,
                    replaced_frames=replaced_frames,
                )
                if extension is not None:
                    extension.observe()
                if recorder.is_burst_active:
                    recorder.step_burst(result, raw_frame)
                _draw_overlay(frame, result)
                recorder.draw_hud(frame)
                cv2.imshow(window_title, frame)

                if _handle_key(cv2.waitKey(1), session, recorder, latest_result, latest_raw_frame):
                    break
        finally:
            source.stop()
            cv2.destroyAllWindows()
            engine.close()
            recorder.close()


RECORDABLE_GESTURES: list[tuple[tuple[int, ...], str, str, str, str]] = [
    # (key_codes, label, display_name, action_name, key_hint)
    ((ord("0"), ord("n")), "no_gesture", "NO GESTURE", "Hard Negative / Rejection", "0 / N"),
    ((ord("1"), ord("f")), "fist", "FIST", GESTURE_TO_ACTION["fist"], "1 / F"),
    ((ord("2"), ord("p")), "open_palm", "OPEN PALM", GESTURE_TO_ACTION["open_palm"], "2 / P"),
    ((ord("3"), ord("v")), "peace", "PEACE", GESTURE_TO_ACTION["peace"], "3 / V"),
    ((ord("4"), ord("l")), "like", "LIKE", GESTURE_TO_ACTION["like"], "4 / L"),
    ((ord("5"), ord("t")), "thumb_down", "THUMB DOWN", GESTURE_TO_ACTION["thumb_down"], "5 / T"),
    ((ord("6"), ord("k")), "ok", "OK SIGN", GESTURE_TO_ACTION["ok"], "6 / K"),
    ((ord("7"),), "rock", "ROCK", GESTURE_TO_ACTION["rock"], "7"),
    ((ord("8"), ord("s")), "stop_inverted", "STOP INVERTED", GESTURE_TO_ACTION["stop_inverted"], "8 / S"),
    ((ord("9"), ord("[")), "left", "LEFT", GESTURE_TO_ACTION["left"], "9 / ["),
    ((ord("]"), ord("o")), "right", "RIGHT", GESTURE_TO_ACTION["right"], "] / O"),
    ((ord("-"), ord("u")), "up", "UP", GESTURE_TO_ACTION["up"], "- / U"),
    ((ord("="), ord("d")), "down", "DOWN", GESTURE_TO_ACTION["down"], "= / D"),
]
EXTENSION_TARGETS = [
    ((ord(str(key)),), label, action.upper(), action, str(key))
    for key, (label, action) in enumerate(EXTRA_GESTURE_ACTIONS.items(), start=1)
]


class ExtensionCapture:
    def __init__(self, store: CollectionStore, participant_id: str, source: str):
        self.store = store
        self.participant_id = participant_id
        self.source = source
        self.session_id = f"live-{time.time_ns()}"
        self.views = tuple(EXTENSION_VIEWS)
        self.view_index = 0
        self.handedness = "right"
        self.finger_orientation = "toward_camera"
        self.latest_jpeg: bytes | None = None
        self.latest_at = 0.0
        self.participant_added = False

    @property
    def view(self) -> str:
        return self.views[self.view_index]

    def describe_conditions(self) -> str:
        angle = self.finger_orientation.removesuffix("_camera")
        return f"{self.view.replace('_', ' ')} | {self.handedness} hand | tips {angle} camera"

    def adjust_condition(self, key: int) -> None:
        if key == ord("v"):
            self.view_index = (self.view_index + 1) % len(self.views)
        elif key == ord("j"):
            self.handedness = "left" if self.handedness == "right" else "right"
        elif key == ord("t"):
            self.finger_orientation = "away_from_camera" if self.finger_orientation == "toward_camera" else "toward_camera"

    def observe(self, jpeg: bytes | None = None) -> None:
        self.latest_jpeg = jpeg
        self.latest_at = time.monotonic()

    def frame_jpeg(self, frame: np.ndarray) -> bytes:
        if time.monotonic() - self.latest_at > 2.0:
            raise ValueError("Wait for a fresh camera frame.")
        if self.latest_jpeg is not None:
            return self.latest_jpeg
        encoded, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not encoded:
            raise ValueError("Could not encode the camera frame.")
        return buffer.tobytes()

    def settings(self, label: str) -> dict:
        return dict(participant_id=self.participant_id, session_id=self.session_id,
                    step_id=f"{label}/{self.view}", handedness=self.handedness,
                    finger_orientation=self.finger_orientation)

    def _prepare_participant(self):
        if not self.participant_added:
            self.store.add_participant(self.participant_id)
            self.participant_added = True

    def save(self, label: str, result: dict[str, Any], frame: np.ndarray) -> dict:
        jpeg = self.frame_jpeg(frame)
        self._prepare_participant()
        frame_id = result["frame_scheduler"]["source_frame_id"]
        snapshot = self.store.freeze_bytes(frame_id, jpeg, result, source=self.source)
        return self.store.save(token=snapshot["token"], **self.settings(label))

    def save_burst(self, burst: CollectionBurst, settings: dict) -> dict:
        self._prepare_participant()
        target = self.store.sample_target(**settings)
        return self.store.save_burst(burst, target)


class LiveFeedbackRecorder:
    def __init__(self, config, *, extension: ExtensionCapture | None = None):
        self.config = config
        self.extension = extension
        self.store = FeedbackStore(config) if extension is None else None
        self.targets = RECORDABLE_GESTURES if extension is None else EXTENSION_TARGETS
        self.status_message: str = ""
        self.status_until: float = 0.0
        self.status_color: tuple[int, int, int] = (0, 255, 255)
        self.burst_target: int = 0
        self.burst_count: int = 0
        self.burst_label: str = "no_gesture"
        self._last_saved_time: float = 0.0
        self._extension_burst: tuple[CollectionBurst, dict] | None = None
        self._burst_writer = ThreadPoolExecutor(max_workers=1) if extension is not None else None
        self._burst_save = None
        self.target_idx: int = 0
        self.show_help: bool = False

    @property
    def target_gesture(self) -> str:
        return self.targets[self.target_idx][1]

    @property
    def is_burst_active(self) -> bool:
        if self.extension is not None:
            return self._extension_burst is not None
        return self.burst_count < self.burst_target

    def close(self):
        if self._burst_writer is not None:
            self._extension_burst = None
            self._burst_writer.shutdown()
            self.poll_extension_burst()

    def get_target_info(self) -> tuple[tuple[int, ...], str, str, str, str]:
        return self.targets[self.target_idx]

    def get_gesture_display(self, label: str) -> str:
        for item in self.targets:
            if item[1] == label:
                return item[2]
        return label.upper()

    def set_target(self, label: str, announce: bool = True):
        for idx, item in enumerate(self.targets):
            if item[1] == label:
                self.target_idx = idx
                if announce:
                    self.announce_target()
                return

    def next_target(self, step: int = 1):
        self.target_idx = (self.target_idx + step) % len(self.targets)
        self.announce_target()

    def announce_target(self):
        _, label, display, action, _ = self.get_target_info()
        if self.extension is not None:
            self.set_message(f"CAPTURE {display}", duration=2.5)
            print(f"\n[COLLECTION] {action} | {self.extension.describe_conditions()}")
            print(EXTENSION_INSTRUCTIONS[label])
            return
        self.set_message(
            f"TARGET SET: {display} ({action}) - [SPACE: Log 1x | B: Burst 30]",
            duration=2.5,
            color=(0, 255, 255),
        )
        print(f"\n[FEEDBACK TARGET] Active gesture set to: '{label}' ({display} - {action})")

    def record_single(
        self,
        result: dict[str, Any] | None,
        clean_frame: np.ndarray | None,
        actual_label: str | None = None,
        note: str | None = None,
    ) -> bool:
        if actual_label is None:
            actual_label = self.target_gesture

        if result is None or clean_frame is None:
            self.set_message("No frame available to record", duration=2.0, color=(0, 0, 255))
            return False
        if self.extension is not None:
            try:
                saved = self.extension.save(actual_label, result, clean_frame)
            except (OSError, ValueError, cv2.error) as error:
                self.set_message(str(error), duration=4.0, color=(0, 0, 255))
                print(f"\n[COLLECTION] {error}")
                return False
            self.set_message(f"SAVED {self.get_gesture_display(actual_label)}", color=(50, 240, 120))
            print(f"\n[COLLECTION] Saved {saved['image_path']}")
            return True
        landmarks = result.get("landmarks")
        if not landmarks or len(landmarks) != 21:
            self.set_message("No hand detected! Position hand in frame.", duration=2.0, color=(0, 0, 255))
            print("\n[FEEDBACK] Cannot record: No hand landmarks detected in this frame.")
            return False

        success, buffer = cv2.imencode(".jpg", clean_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not success:
            return False
        data_url = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")

        raw_pred = result.get("raw_prediction") or result.get("runtime_prediction") or "unknown"
        if note is None:
            if actual_label == "no_gesture":
                record_note = f"hard_negative_suppressing_{raw_pred}"
            else:
                record_note = f"user_{actual_label}_positive"
        else:
            record_note = note

        record = FeedbackRecord(
            actual_label=actual_label,
            predicted_label=raw_pred,
            runtime_action=result.get("runtime_action", "Wait / No Action"),
            confidence=float(result.get("confidence", 0.0)),
            model_name="ONNX",
            probabilities=result.get("probabilities", {}),
            feature_vector=result.get("feature_vector"),
            landmarks=landmarks,
            note=record_note,
            snapshot_data_url=data_url,
        )
        saved = self.store.save(record)
        fid = saved.get("feedback_id", "")[:8]
        display = self.get_gesture_display(actual_label)
        if actual_label == "no_gesture":
            msg = f"SAVED #{fid}: Recorded as NO_GESTURE (suppressing '{raw_pred}')"
            color = (0, 255, 120)
        else:
            msg = f"SAVED #{fid}: Recorded positive sample as '{display}'"
            color = (50, 240, 120)
        self.set_message(msg, duration=2.5, color=color)
        print(f"\n[FEEDBACK] Logged sample ({actual_label}): ID={fid}, Predicted={raw_pred}, Conf={record.confidence:.2f}")
        return True

    def start_burst(self, target: int = BURST_FRAME_COUNT, actual_label: str | None = None):
        if actual_label is None:
            actual_label = self.target_gesture
        if self.extension is not None:
            if self._extension_burst is not None:
                self._extension_burst = None
                self.set_message("Burst cancelled.")
                return
            if self._burst_save is not None:
                self.set_message("Saving the previous burst...")
                return
            self._extension_burst = (CollectionBurst(self.extension.source, target), self.extension.settings(actual_label))
            self.burst_label = actual_label
            self.set_message(f"BURST 0/{target} - Hold {self.get_gesture_display(actual_label)}", duration=15.0)
            print(f"\n[COLLECTION] Burst started for {actual_label} | {self.extension.describe_conditions()}")
            return
        self.burst_target = target
        self.burst_count = 0
        self.burst_label = actual_label
        display = self.get_gesture_display(actual_label)
        self.set_message(f"BURST STARTED: Hold '{display}' (target: {target})...", duration=2.5, color=(0, 255, 255))
        print(f"\n[FEEDBACK] Burst recording started ({target} frames as '{actual_label}').")
        print("[FEEDBACK] Slowly tilt and rotate your hand in view of the camera...")

    def step_burst(self, result: dict[str, Any] | None, clean_frame: np.ndarray | None):
        if not self.is_burst_active or result is None or clean_frame is None:
            return
        if self._extension_burst is not None:
            burst, _ = self._extension_burst
            frame_id = result["frame_scheduler"]["source_frame_id"]
            if burst.accepts(frame_id, result):
                try:
                    jpeg = self.extension.frame_jpeg(clean_frame)
                except (ValueError, cv2.error) as error:
                    self._extension_burst = None
                    self.set_message(str(error), duration=4.0, color=(0, 0, 255))
                    return
                if burst.observe(frame_id, jpeg, result):
                    self.set_message(f"BURST {len(burst.frames)}/{burst.target} - Hold {self.get_gesture_display(self.burst_label)}",
                                     duration=15.0)
            self.poll_extension_burst()
            return
        now = time.monotonic()
        if now - self._last_saved_time < 0.10:
            return
        landmarks = result.get("landmarks")
        if not landmarks or len(landmarks) != 21:
            return
        raw_pred = result.get("raw_prediction") or result.get("runtime_prediction") or "unknown"
        if self.burst_label == "no_gesture":
            burst_note = f"burst_hard_negative_suppressing_{raw_pred}"
        else:
            burst_note = f"burst_user_{self.burst_label}_positive"

        if self.record_single(result, clean_frame, actual_label=self.burst_label, note=burst_note):
            self.burst_count += 1
            self._last_saved_time = now
            display = self.get_gesture_display(self.burst_label)
            if self.burst_count >= self.burst_target:
                msg = f"BURST COMPLETE: {self.burst_count} samples saved as '{display}'!"
                self.set_message(msg, duration=5.0, color=(0, 255, 0))
                print(f"\n[FEEDBACK] *** Burst complete: {self.burst_count} samples logged successfully as '{display}'! ***")
                print("[FEEDBACK] Run 'python scripts/retrain_with_feedback.py' to update the ONNX model.")
            else:
                pct = int(self.burst_count / self.burst_target * 100)
                msg = f"BURST: {self.burst_count}/{self.burst_target} ({pct}%) [{display}] - Tilt hand gently"
                self.set_message(msg, duration=1.0, color=(0, 255, 255))

    def poll_extension_burst(self):
        if self._extension_burst is not None:
            burst, settings = self._extension_burst
            if burst.finished:
                self._extension_burst = None
                if burst.frames:
                    self._burst_save = self._burst_writer.submit(self.extension.save_burst, burst, settings)
                    self.set_message("Saving burst photos...", duration=15.0)
                else:
                    self.set_message("No hand tracked during the burst.", duration=4.0, color=(0, 0, 255))
        if self._burst_save is None or not self._burst_save.done():
            return
        try:
            saved = self._burst_save.result()
            message = f"BURST SAVED {saved['saved']} photos of {self.get_gesture_display(self.burst_label)}"
            if saved["duplicates"]:
                print(f"[COLLECTION] Skipped {saved['duplicates']} already-saved images.")
            if saved["error"]:
                message += f". {saved['error']}"
            self.set_message(message, duration=5.0, color=(50, 240, 120) if not saved["error"] else (0, 0, 255))
            print(f"[COLLECTION] {message}")
        except (OSError, ValueError) as error:
            self.set_message(str(error), duration=5.0, color=(0, 0, 255))
            print(f"[COLLECTION] {error}")
        finally:
            self._burst_save = None

    def set_message(self, message: str, duration: float = 2.5, color: tuple[int, int, int] = (0, 255, 255)):
        self.status_message = message
        self.status_until = time.monotonic() + duration
        self.status_color = color

    def draw_hud(self, frame: np.ndarray):
        h, w = frame.shape[:2]

        # 1. Target Gesture Ribbon (h - 94 to h - 60)
        strip_y1 = h - 94
        strip_y2 = h - 60
        cv2.rectangle(frame, (0, strip_y1), (w, strip_y2), (20, 20, 20), -1)
        cv2.line(frame, (0, strip_y1), (w, strip_y1), (50, 50, 50), 1)
        cv2.line(frame, (0, strip_y2), (w, strip_y2), (50, 50, 50), 1)

        info = self.get_target_info()
        is_neg = (self.target_gesture == "no_gesture")
        tag_color = (0, 165, 255) if is_neg else (50, 240, 120)

        if self.extension is not None:
            cv2.putText(frame, f"CAPTURE {info[2]}", (15, strip_y1 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, tag_color, 1, cv2.LINE_AA)
            cv2.putText(frame, self.extension.describe_conditions() + "  |  SPACE save  |  B burst",
                        (15, strip_y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                        (190, 190, 190), 1, cv2.LINE_AA)
        else:
            tag_text = f"REC TARGET: [{info[2]}] - {info[3]}"
            cv2.putText(frame, tag_text, (15, strip_y1 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, tag_color, 2, cv2.LINE_AA)
            controls_text = "SPACE: Log 1x | B: Burst 30 | TAB: Next | 0-9: Select | H: Help"
            (cw, _), _ = cv2.getTextSize(controls_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            cv2.putText(frame, controls_text, (max(15, w - cw - 15), strip_y1 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 190, 190), 1, cv2.LINE_AA)

        # 2. Flash Status / Burst Message Notification Banner
        if time.monotonic() < self.status_until and self.status_message:
            box_h = 36
            box_y = strip_y1 - box_h - 6
            cv2.rectangle(frame, (10, box_y), (w - 10, box_y + box_h), (15, 15, 15), -1)
            cv2.rectangle(frame, (10, box_y), (w - 10, box_y + box_h), self.status_color, 2)
            cv2.putText(
                frame,
                self.status_message,
                (20, box_y + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                self.status_color,
                2,
                cv2.LINE_AA,
            )

        # 3. Help Cheatsheet Overlay
        if self.show_help:
            self._draw_help_overlay(frame)

    def _draw_help_overlay(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cw, ch = int(w * 0.84), int(h * 0.80)
        cx1, cy1 = (w - cw) // 2, (h - ch) // 2
        cx2, cy2 = cx1 + cw, cy1 + ch

        cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (18, 18, 18), -1)
        cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (0, 220, 220), 2)
        cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)

        # Header
        title = "SIX NEW GESTURES" if self.extension is not None else "LIVE CAMERA GESTURE TRAINING CHEATSHEET"
        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(frame, title, (cx1 + (cw - tw) // 2, cy1 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 240, 255), 2, cv2.LINE_AA)
        cv2.line(frame, (cx1 + 20, cy1 + 45), (cx2 - 20, cy1 + 45), (60, 60, 60), 1)

        # 2 Columns of Gestures
        mid_x = cx1 + cw // 2
        y_start = cy1 + 75
        row_h = 28

        for idx, (_, label, display, action, hint) in enumerate(self.targets):
            col_x = cx1 + 25 if idx < 7 else mid_x + 15
            row_y = y_start + (idx % 7) * row_h

            is_active = (label == self.target_gesture)
            if is_active:
                cv2.rectangle(frame, (col_x - 5, row_y - 18), (col_x + (cw // 2) - 30, row_y + 6), (40, 60, 40), -1)
                cv2.rectangle(frame, (col_x - 5, row_y - 18), (col_x + (cw // 2) - 30, row_y + 6), (50, 240, 120), 1)

            bullet_color = (50, 240, 120) if is_active else (200, 200, 200)
            hint_str = f"[{hint}]"
            cv2.putText(frame, f"{hint_str:<7}", (col_x, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(frame, f"{display:<13}", (col_x + 65, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bullet_color, 2 if is_active else 1, cv2.LINE_AA)
            if self.extension is None:
                cv2.putText(frame, f"-> {action}", (col_x + 195, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)

        # Bottom Instructions
        footer_y = cy2 - 40
        cv2.line(frame, (cx1 + 20, footer_y - 15), (cx2 - 20, footer_y - 15), (60, 60, 60), 1)
        if self.extension is not None:
            f_text1 = "SPACE save  |  B burst  |  TAB next  |  V surface  |  J hand  |  T tilt"
            f_text2 = "H or ESC closes this menu. See the terminal for the pose instructions."
        else:
            f_text1 = f"ACTIVE TARGET: [{self.target_gesture.upper()}] | SPACE: Save 1x | B: Burst 30 | TAB: Cycle"
            f_text2 = "Press 'H' or 'ESC' to close this cheatsheet"
        cv2.putText(frame, f_text1, (cx1 + 25, footer_y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (50, 240, 120), 1, cv2.LINE_AA)
        cv2.putText(frame, f_text2, (cx1 + 25, footer_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)


def _handle_key(
    key: int,
    session: RuntimeSession,
    recorder: LiveFeedbackRecorder | None = None,
    result: dict[str, Any] | None = None,
    clean_frame: np.ndarray | None = None,
) -> bool:
    if recorder is not None and recorder.extension is not None:
        recorder.poll_extension_burst()
    if key == -1:
        return False
    key &= 0xFF

    if key in (ord("q"), 27):
        if recorder is not None and recorder.show_help:
            recorder.show_help = False
            return False
        return True

    if key == ord("r"):
        session.reset()
        print("Hand selection reset; hold a clear gesture to select the visible hand.")
        return False

    if recorder is None:
        return False

    # Help cheatsheet toggle
    if key == ord("h"):
        recorder.show_help = not recorder.show_help
        return False

    if key in (ord("b"), ord("B")):
        recorder.start_burst()
        return False
    if recorder.extension is not None and (recorder.is_burst_active or recorder._burst_save is not None):
        return False

    # Target cycling with TAB or g/G
    if key in (9, ord("g")):
        recorder.next_target(step=1)
        return False
    if key in (ord("G"),):
        recorder.next_target(step=-1)
        return False

    # Single sample capture for current active target: SPACE or c or ENTER
    if key in (32, ord("c"), 13, 10):
        recorder.record_single(result, clean_frame)
        return False

    if recorder.extension is not None:
        if key in (ord("v"), ord("j"), ord("t")):
            recorder.extension.adjust_condition(key)
            recorder.announce_target()
            return False
    else:
        if key in (ord("n"), ord("f")):
            label = "no_gesture" if key == ord("n") else "fist"
            recorder.set_target(label, announce=False)
            recorder.record_single(result, clean_frame, actual_label=label)
            return False

    # Direct key selection for any gesture in taxonomy:
    for hotkeys, label, _, _, _ in recorder.targets:
        if key in hotkeys:
            recorder.set_target(label)
            return False

    return False


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
    (5, 9), (9, 13), (13, 17),             # Knuckle bridge
]


def _draw_axis_arrow(
    frame: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    label: str,
    label_offset: tuple[int, int] = (4, -4),
) -> None:
    # Dark outline keeps the axes visible on both bright and dark camera frames.
    cv2.arrowedLine(frame, start, end, (15, 15, 15), 6, cv2.LINE_AA, tipLength=0.24)
    cv2.arrowedLine(frame, start, end, color, 3, cv2.LINE_AA, tipLength=0.24)
    cv2.putText(
        frame,
        label,
        (end[0] + label_offset[0], end[1] + label_offset[1]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (15, 15, 15),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        label,
        (end[0] + label_offset[0], end[1] + label_offset[1]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        color,
        1,
        cv2.LINE_AA,
    )


def _unit_vector(vector: np.ndarray) -> np.ndarray | None:
    length = float(np.linalg.norm(vector))
    if length < 1e-6:
        return None
    return vector / length


def _draw_hand_axes(
    frame: np.ndarray,
    points: list[tuple[int, int]],
    world_landmarks: list | np.ndarray | None,
) -> None:
    """Draw a rotating hand-local XYZ triad with its origin on the wrist."""
    origin = np.asarray(points[0], dtype=np.float32)
    palm_center = np.asarray(
        [points[index] for index in (5, 9, 13, 17)], dtype=np.float32
    ).mean(axis=0)

    # Local +Y follows the wrist toward the fingers. Local +X runs from the
    # index-finger side toward the little-finger side of the palm.
    y_axis = _unit_vector(palm_center - origin)
    x_axis = _unit_vector(
        np.asarray(points[17], dtype=np.float32)
        - np.asarray(points[5], dtype=np.float32)
    )
    if x_axis is None or y_axis is None:
        return

    axis_length = float(np.clip(min(frame.shape[:2]) * 0.10, 36.0, 58.0))

    def endpoint(axis: np.ndarray, scale: float = 1.0) -> tuple[int, int]:
        target = origin + axis * axis_length * scale
        return int(round(float(target[0]))), int(round(float(target[1])))

    origin_px = int(round(float(origin[0]))), int(round(float(origin[1])))
    _draw_axis_arrow(frame, origin_px, endpoint(x_axis), (0, 55, 255), "X")
    _draw_axis_arrow(frame, origin_px, endpoint(y_axis), (40, 235, 40), "Y")

    z_projection = None
    z_depth = -1.0
    if world_landmarks is not None:
        world = np.asarray(world_landmarks, dtype=np.float32)
        if world.shape == (21, 3) and np.isfinite(world).all():
            world_y = _unit_vector(world[[5, 9, 13, 17]].mean(axis=0) - world[0])
            world_x_raw = world[17] - world[5]
            if world_y is not None:
                world_x = _unit_vector(
                    world_x_raw - float(np.dot(world_x_raw, world_y)) * world_y
                )
                if world_x is not None:
                    world_z = _unit_vector(np.cross(world_x, world_y))
                    if world_z is not None:
                        z_projection = world_z[:2]
                        z_depth = float(world_z[2])

    # When the palm normal points mostly into/out of the image, use the usual
    # circle-dot/circle-cross depth symbol rather than an unreadably short arrow.
    z_color = (255, 110, 35)
    if z_projection is None or float(np.linalg.norm(z_projection)) < 0.22:
        cv2.circle(frame, origin_px, 12, (15, 15, 15), 5, cv2.LINE_AA)
        cv2.circle(frame, origin_px, 12, z_color, 2, cv2.LINE_AA)
        if z_depth <= 0.0:
            cv2.circle(frame, origin_px, 3, z_color, -1, cv2.LINE_AA)
        else:
            cv2.line(frame, (origin_px[0] - 5, origin_px[1] - 5),
                     (origin_px[0] + 5, origin_px[1] + 5), z_color, 2, cv2.LINE_AA)
            cv2.line(frame, (origin_px[0] - 5, origin_px[1] + 5),
                     (origin_px[0] + 5, origin_px[1] - 5), z_color, 2, cv2.LINE_AA)
        cv2.putText(frame, "Z", (origin_px[0] + 14, origin_px[1] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 3, cv2.LINE_AA)
        cv2.putText(frame, "Z", (origin_px[0] + 14, origin_px[1] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, z_color, 1, cv2.LINE_AA)
    else:
        _draw_axis_arrow(frame, origin_px, endpoint(z_projection), z_color, "Z")

    # Keep the requested yellow wrist point visible as the common origin.
    cv2.circle(frame, origin_px, 5, (0, 165, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, origin_px, 6, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_corner_brackets(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    corner_len: int = 24,
) -> None:
    """Draws tech-styled corner brackets around a rectangle."""
    # Ensure points are ordered
    x_min, x_max = min(x1, x2), max(x1, x2)
    y_min, y_max = min(y1, y2), max(y1, y2)
    c_len = min(corner_len, (x_max - x_min) // 3, (y_max - y_min) // 3)

    # Top-Left
    cv2.line(img, (x_min, y_min), (x_min + c_len, y_min), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x_min, y_min), (x_min, y_min + c_len), color, thickness, cv2.LINE_AA)
    # Top-Right
    cv2.line(img, (x_max, y_min), (x_max - c_len, y_min), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x_max, y_min), (x_max, y_min + c_len), color, thickness, cv2.LINE_AA)
    # Bottom-Left
    cv2.line(img, (x_min, y_max), (x_min + c_len, y_max), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x_min, y_max), (x_min, y_max - c_len), color, thickness, cv2.LINE_AA)
    # Bottom-Right
    cv2.line(img, (x_max, y_max), (x_max - c_len, y_max), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x_max, y_max), (x_max, y_max - c_len), color, thickness, cv2.LINE_AA)


def _draw_overlay(
    frame: np.ndarray,
    result: dict,
) -> None:
    """Draw targeting guide, hand skeleton, XYZ motion axes, and HUD banners."""
    h, w = frame.shape[:2]
    status = result.get("status", "")
    pred = result.get("runtime_prediction", "no_gesture")
    action = result.get("runtime_action", "Wait / No Action")
    reason = result.get("action_reason", "")
    stop_details = (result.get("resolvers") or {}).get("hand_shape") or {}
    if (pred == "no_gesture"
            and (stop_details.get("stop_inverted_geometry") or {}).get("strong_geometry")
            and stop_details.get("stop_inverted_rejection_reason")):
        reason = stop_details["stop_inverted_rejection_reason"]
    conf = float(result.get("confidence", 0.0))
    mass = float(result.get("known_gesture_mass", 0.0))
    fps = float(result.get("actual_fps", 0.0))
    processing_ms = float((result.get("timing") or {}).get("total_ms", 0.0))
    replaced_frames = int(
        (result.get("frame_scheduler") or {}).get("replaced_frames", 0)
    )
    selected_preview = next((hand for hand in result.get("hands", []) if hand.get("selected")), {})
    landmarks = (result.get("display_landmarks") or selected_preview.get("display_landmarks")
                 or result.get("landmarks"))
    world_landmarks = result.get("world_landmarks")
    distance_m = result.get("distance_m")
    plane_angles = result.get("plane_angles")
    selection = result.get("hand_selection") or {}
    hands = result.get("hands") or []

    if distance_m is None and landmarks and len(landmarks) == 21:
        pts_arr = np.asarray(landmarks) * np.array([w, h])
        segs = [np.linalg.norm(pts_arr[a] - pts_arr[b]) for a, b in ((0, 5), (0, 9), (0, 17), (5, 17))]
        palm_scale = float(np.median(segs))
        if palm_scale >= 8:
            distance_m = round(float(np.clip((w * 0.85 * 0.075) / palm_scale, 0.15, 5.0)), 2)

    is_recognized = (pred != "no_gesture" and conf >= 0.8)

    # 1. Draw Centered Interaction Guide Frame
    gw = int(w * 0.52)
    gh = int(h * 0.58)
    gx1 = (w - gw) // 2
    gy1 = max(95, (h - gh) // 2)
    gx2 = gx1 + gw
    gy2 = min(h - 45, gy1 + gh)

    if landmarks and len(landmarks) == 21:
        # Faint guide frame when hand is active
        guide_color = (60, 60, 60)
        _draw_corner_brackets(frame, gx1, gy1, gx2, gy2, guide_color, thickness=1, corner_len=18)
    else:
        # Prompting guide frame when waiting for hand
        guide_color = (180, 180, 180)
        _draw_corner_brackets(frame, gx1, gy1, gx2, gy2, guide_color, thickness=2, corner_len=28)
        prompt_text = "Hold a clear gesture" if hands else "Place Hand Inside Frame"
        (tw, th), _ = cv2.getTextSize(prompt_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
        cv2.putText(
            frame,
            prompt_text,
            (gx1 + (gw - tw) // 2, gy2 - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    # Every observed hand gets a box and 21-point skeleton. The selected hand
    # additionally receives gesture feedback and motion axes below.
    for hand in hands:
        if hand.get("selected") and landmarks:
            continue
        points = hand.get("display_landmarks") or hand.get("landmarks") or []
        if len(points) != 21:
            continue
        pixels = [(int(point[0] * w), int(point[1] * h)) for point in points]
        color = (100, 220, 100)
        xs = [point[0] for point in pixels]
        ys = [point[1] for point in pixels]
        padding = max(5, round(max(max(xs) - min(xs), max(ys) - min(ys)) * .1))
        cv2.rectangle(
            frame,
            (max(0, min(xs) - padding), max(0, min(ys) - padding)),
            (min(w - 1, max(xs) + padding), min(h - 1, max(ys) + padding)),
            (255, 140, 190), 2, cv2.LINE_AA,
        )
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, pixels[start], pixels[end], color, 1, cv2.LINE_AA)
        for point in pixels:
            cv2.circle(frame, point, 3, (100, 255, 190), -1, cv2.LINE_AA)
        identifier = f" #{hand['track_id']}" if hand.get("track_id") else ""
        state_label = (hand.get("reason") or "observed").replace("_", " ")
        label = f"{hand.get('handedness') or 'Hand'}{identifier} | {state_label}"
        x = max(5, min(w - 230, min(point[0] for point in pixels)))
        y = max(100, min(h - 65, min(point[1] for point in pixels) - 8))
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)

    # 2. Draw selected Hand Skeleton, bounding box, and rotating local axes
    if landmarks and len(landmarks) == 21:
        pts = [(int(p[0] * w), int(p[1] * h)) for p in landmarks]

        # Determine theme color
        if is_recognized:
            box_color = (50, 220, 50)     # Green
            skel_color = (80, 240, 120)
        elif pred != "no_gesture":
            box_color = (0, 200, 255)     # Orange/Amber (pending/low confidence)
            skel_color = (0, 220, 255)
        else:
            box_color = (200, 200, 200)   # Neutral Gray
            skel_color = (200, 210, 220)

        # Draw skeleton bone lines
        for p1_idx, p2_idx in HAND_CONNECTIONS:
            cv2.line(frame, pts[p1_idx], pts[p2_idx], skel_color, 2, cv2.LINE_AA)

        # Draw joint circles
        for idx, (px, py) in enumerate(pts):
            if idx == 0:
                # Wrist
                cv2.circle(frame, (px, py), 6, (0, 165, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 7, (255, 255, 255), 1, cv2.LINE_AA)
            elif idx in (4, 8, 12, 16, 20):
                # Fingertips
                cv2.circle(frame, (px, py), 5, box_color, -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (px, py), 3, (240, 240, 240), -1, cv2.LINE_AA)

        # Calculate bounding box
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pad = 25
        bx1 = max(5, min(xs) - pad)
        by1 = max(90, min(ys) - pad)
        bx2 = min(w - 5, max(xs) + pad)
        by2 = min(h - 5, max(ys) + pad)

        # Draw bounding box rectangle + corner brackets
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 1, cv2.LINE_AA)
        _draw_corner_brackets(frame, bx1, by1, bx2, by2, box_color, thickness=3, corner_len=22)

        # Draw Badge/Tag over the hand box
        dist_suffix = f" | ~{distance_m:.2f}m" if distance_m is not None else ""
        if is_recognized:
            tag_label = f"{pred.upper()} ({conf*100:.0f}%){dist_suffix}"
        elif pred != "no_gesture":
            tag_label = f"DETECTING...{dist_suffix}"
        else:
            tag_label = f"HAND{dist_suffix}"
        if selection.get("selected_track_id") is not None:
            tag_label = f"#{selection['selected_track_id']} SELECTED | {tag_label}"
        (lw, lh), _ = cv2.getTextSize(tag_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tag_y1 = max(90, by1 - lh - 10)
        tag_y2 = tag_y1 + lh + 8
        tag_x2 = min(w - 5, bx1 + lw + 16)
        cv2.rectangle(frame, (bx1, tag_y1), (tag_x2, tag_y2), box_color, -1)
        cv2.putText(
            frame,
            tag_label,
            (bx1 + 8, tag_y2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (10, 10, 10),
            2,
            cv2.LINE_AA,
        )

        # Rotating hand-local axes, anchored at landmark 0 (the yellow wrist).
        _draw_hand_axes(frame, pts, world_landmarks)

    # 3. Top HUD Banner
    cv2.rectangle(frame, (0, 0), (w, 85), (20, 20, 20), -1)
    cv2.line(frame, (0, 85), (w, 85), (50, 50, 50), 1)

    # Prediction text
    if is_recognized:
        pred_color = (50, 220, 50)   # Green
        pred_text = f"Gesture: {pred.upper()} ({conf*100:.1f}%)"
    elif pred != "no_gesture":
        pred_color = (0, 200, 255)   # Amber
        pred_text = f"Gesture: {pred.upper()} ({conf*100:.1f}%) [HOLD]"
    else:
        pred_color = (170, 170, 170) # Gray
        pred_text = "Gesture: NO GESTURE"

    cv2.putText(frame, pred_text, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, pred_color, 2, cv2.LINE_AA)

    # Action text
    if action != "Wait / No Action":
        action_color = (0, 230, 230)  # Cyan/Yellow
    else:
        action_color = (150, 150, 150)
    action_text = f"Action: {action}"
    if reason:
        action_text += f" ({reason})"
    cv2.putText(frame, action_text, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.62, action_color, 2, cv2.LINE_AA)

    # Stats on top right
    dist_hud = f"Dist: ~{distance_m:.2f}m | " if distance_m is not None else ""
    stats_text = (
        f"{dist_hud}Mass: {mass:.2f} | Proc: {processing_ms:.0f}ms | "
        f"FPS: {fps:.1f} | Skip: {replaced_frames}"
    )
    (sw, _), _ = cv2.getTextSize(stats_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    cv2.putText(frame, stats_text, (max(20, w - sw - 20), 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1, cv2.LINE_AA)

    # 4. Bottom HUD Banner: 3D Palm Angles (XY, YZ, ZX) and Distance
    bar_h = 60
    cv2.rectangle(frame, (0, h - bar_h), (w, h), (18, 18, 18), -1)
    cv2.line(frame, (0, h - bar_h), (w, h - bar_h), (45, 45, 45), 1)
    selection_text = selection.get("message", "Automatic hand selection")
    if selection.get("reason") == "active_hand_missing":
        selection_text += " Press R to reset now."
    label = f"{len(hands)} hand(s) | {selection_text}"
    text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)[0][0]
    text_scale = min(.45, .45 * max(100, w - 24) / max(text_width, 1))
    cv2.putText(frame, label, (12, h - 39), cv2.FONT_HERSHEY_SIMPLEX,
                text_scale, (220, 200, 140), 1, cv2.LINE_AA)

    if plane_angles:
        xy_val = plane_angles.get("xy", 0.0)
        yz_val = plane_angles.get("yz", 0.0)
        zx_val = plane_angles.get("zx", plane_angles.get("xz", 0.0))
        angles_str = f"XY: {xy_val:+.0f}deg   YZ: {yz_val:+.0f}deg   ZX: {zx_val:+.0f}deg"
        angles_color = (0, 230, 230)
    else:
        angles_str = "XY: --deg   YZ: --deg   ZX: --deg"
        angles_color = (130, 130, 130)

    dist_display = f"~{distance_m:.2f} m" if distance_m is not None else "--"
    bottom_left = f"3D ANGLES:  {angles_str}"
    bottom_right = f"DISTANCE: {dist_display}"

    cv2.putText(frame, bottom_left, (20, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.50, angles_color, 1, cv2.LINE_AA)
    (rw, _), _ = cv2.getTextSize(bottom_right, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.putText(frame, bottom_right, (max(20, w - rw - 20), h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 220, 200), 1, cv2.LINE_AA)



if __name__ == "__main__":
    main()
