import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.config import EXTRA_GESTURE_ACTIONS, PROJECT_ROOT, load_runtime_config
from backend.extra_gestures import MODEL_FILE, ExtraPoseClassifier
from backend.geometry import hand_surface_orientation
from backend.model_runtime import InferenceEngine, RuntimeSession
from backend.runtime import TemporalGate
from scripts.run_live_camera import _apply_runtime_profile


RUNTIME = PROJECT_ROOT / "static_gesture_runtime"
CASES = json.loads((RUNTIME / "validation/extra_pose_reference.json").read_text(encoding="utf-8"))["cases"]
COMMAND_CASES = {label: next(row for row in CASES if row["label"] == label)
                 for label in EXTRA_GESTURE_ACTIONS}


@pytest.fixture(scope="module")
def model():
    path = PROJECT_ROOT / "models" / MODEL_FILE
    assert path.read_bytes() == (RUNTIME / "flutter/assets/models" / MODEL_FILE).read_bytes()
    return ExtraPoseClassifier.load(path)


@pytest.mark.parametrize("case", CASES, ids=[row["name"] for row in CASES])
def test_extra_pose_views_and_angles(case, model):
    match = model.match(case["image"], (case["height"], case["width"]), case["world"])
    assert (match.label if match and match.label != "no_gesture" else None) == case["label"]
    if case.get("blocked_motion"):
        assert match is not None and match.label == "no_gesture" and match.reserves_pose
    if match:
        assert match.confidence == pytest.approx(case["score"], abs=2e-5)
    if case.get("surface"):
        points = np.asarray(case["image"])[:, :2]
        assert hand_surface_orientation(points, case["side"], .99)["surface"] == case["surface"]


@pytest.fixture(scope="module")
def engine():
    config = load_runtime_config()
    _apply_runtime_profile(config, "responsive")
    runtime = InferenceEngine(config)
    runtime.detector.close()
    # Feed measured MediaPipe landmarks into the real ONNX and command path
    # without relying on camera availability or a USB-NCM connection.
    runtime.detector = SimpleNamespace(ready=True)
    return runtime


@pytest.mark.parametrize("label", EXTRA_GESTURE_ACTIONS)
def test_live_runtime_emits_new_command_once_after_hold(engine, label):
    case = COMMAND_CASES[label]
    engine.detector.detect = lambda _: np.asarray(case["image"], dtype=np.float32)[:, :2]
    engine.detector.world_landmarks = lambda: case["world"]
    session = RuntimeSession(engine.config)
    if label == "stop_holder_movement":
        session.follow_object.start(now=1.)
    image = np.full((case["height"], case["width"], 3), 137, dtype=np.uint8)
    results = [engine.process_frame(image, session, now=1 + index / 10) for index in range(6)]
    assert all(row["runtime_prediction"] == label for row in results)
    events = [index for index, row in enumerate(results) if row["runtime_action"] != "Wait / No Action"]
    assert events == [2]
    assert results[2]["runtime_action"] == EXTRA_GESTURE_ACTIONS[label]
    if label == "stop_holder_movement":
        assert not session.follow_object.active


def test_one_original_model_frame_cannot_interrupt_a_new_pose(model):
    config = load_runtime_config()
    _apply_runtime_profile(config, "responsive")
    gate = TemporalGate(config)
    case = COMMAND_CASES["progress_bar_backward"]
    extra = model.match(case["image"], (case["height"], case["width"]))
    assert extra is not None
    original = np.zeros(len(config.class_names))
    original[config.class_to_idx["like"]] = 1.

    assert not gate.update(original, now=1., extra_gesture=extra).execute
    assert not gate.update(original, now=1.1).execute
    assert gate.update(original, now=1.2).execute


@pytest.mark.parametrize(("fixture", "original_label", "want"), [
    ("camera gun right", "left", "progress_bar_forward"),
    ("same camera gun reflected left", "right", "progress_bar_backward"),
    ("same camera gun turned upright waits", "up", None),
    ("Three pointing down with dorsal view", "down", "decrease_brightness"),
    ("legacy left", "left", "left"),
    ("legacy left", "right", "right"),
])
def test_seek_and_three_down_are_separate_from_original_movement(engine, monkeypatch, fixture, original_label, want):
    row = next(example for example in CASES if example["name"] == fixture)
    engine.detector.detect = lambda _: np.asarray(row["image"], dtype=np.float32)[:, :2]
    engine.detector.world_landmarks = lambda: row["world"]
    probabilities = np.zeros(len(engine.config.class_names))
    probabilities[engine.config.class_to_idx[original_label]] = 1.
    monkeypatch.setattr(engine, "model_manager", SimpleNamespace(
        ready=True, models={"ONNX": object()},
        resolve_name=lambda _: "ONNX",
        predict_many=lambda *_: {"ONNX": (probabilities, 0., {"known_gesture_mass": 1.})},
    ))
    monkeypatch.setattr(engine, "resolver", SimpleNamespace(
        resolve=lambda *_args, **_kwargs: (
            probabilities, {"pose_validation": {"valid": True, "gesture": original_label}}
        )
    ))
    session = RuntimeSession(engine.config)
    image = np.full((row["height"], row["width"], 3), 137, dtype=np.uint8)
    results = [engine.process_frame(image, session, now=1 + i / 10) for i in range(6)]
    assert all(frame["raw_prediction"] == original_label for frame in results)
    events = [frame["runtime_prediction"] for frame in results if frame["runtime_action"] != "Wait / No Action"]
    assert events == ([want] if want is not None else [])
    if want is None:
        assert all(frame["runtime_prediction"] == "no_gesture" for frame in results)
