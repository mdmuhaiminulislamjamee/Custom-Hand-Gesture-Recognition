import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.data_collection as collection_module
from backend.config import EXTRA_GESTURE_ACTIONS
from backend.data_collection import CollectionStore, RETIRED_NEGATIVE_VIEWS, collection_plan, extension_collection_plan
from backend.tests.test_collection_and_rejection import jpeg_bytes
from backend.video_lab import reviewed_scenarios
from research.collection_dataset import load_collection_dataset
from scripts import run_live_camera


def test_collection_prompts_keep_each_new_command_and_surface_distinct():
    plan = extension_collection_plan()
    assert {step["label"] for step in plan} == set(EXTRA_GESTURE_ACTIONS)
    assert len({step["id"] for step in plan}) == len(plan) == 12
    for label in EXTRA_GESTURE_ACTIONS:
        prompts = [step for step in plan if step["label"] == label]
        assert {step["view"] for step in prompts} == {"palm_side", "back_of_hand"}
        assert {step["group"] for step in prompts} == {EXTRA_GESTURE_ACTIONS[label]}
        assert all(set(step["allowed_orientations"]) == {"toward_camera", "away_from_camera"} for step in prompts)
    prompts = {step["id"]: step for step in plan}
    assert "LEFT edge" in prompts["progress_bar_forward/palm_side"]["instruction"]
    assert "RIGHT edge" in prompts["progress_bar_backward/palm_side"]["instruction"]
    assert "downward" in prompts["decrease_brightness/back_of_hand"]["instruction"]
    assert RETIRED_NEGATIVE_VIEWS.isdisjoint(step["view"] for step in collection_plan())
    assert RETIRED_NEGATIVE_VIEWS.isdisjoint(scenario["id"] for scenario in reviewed_scenarios())


@pytest.mark.parametrize(("endpoint", "source", "upload"), [
    ("preview", "ncm", False),
    ("preview", "webcam", True),
    ("image-preview", "ncm", True),
])
def test_dashboard_extension_capture_review_and_delete(monkeypatch, tmp_path, endpoint, source, upload):
    import backend.app as module

    original = CollectionStore(tmp_path)
    extension = CollectionStore(tmp_path, extension=True)
    monkeypatch.setattr(module, "collection_store", original)
    monkeypatch.setattr(module, "extension_collection_store", extension)
    monkeypatch.setattr(module, "ncm_camera", SimpleNamespace(status=lambda: {"connected": True}))
    diagnostics = {"status": "no_hand", "runtime_prediction": "no_gesture"}

    async def process(*_):
        return diagnostics

    monkeypatch.setattr(module, "_process_frame_with_limit", process)
    client = TestClient(module.app)
    dataset = {"dataset": "extension"}
    participant = {"participant_id": "person-001"}
    original.add_participant("person-001")
    created = client.post("/api/collection/participants", params=dataset, json=participant)
    assert created.status_code == 200, created.text
    assert created.json()["plan"] == extension_collection_plan()
    jpeg = jpeg_bytes()
    if upload:
        preview = client.post(f"/api/collection/{endpoint}", params={**dataset, "source": source},
                              files={"image": ("photo.jpg", jpeg, "image/jpeg")})
    else:
        original.observe(4, jpeg, diagnostics)
        preview = client.post(f"/api/collection/{endpoint}", params={**dataset, "source": source})
    assert preview.status_code == 200, preview.text
    assert preview.json()["source"] == source
    assert not preview.json()["has_features"]
    payload = dict(**participant, token=preview.json()["token"], session_id="session-001",
                   step_id="decrease_brightness/back_of_hand",
                   handedness="left", finger_orientation="away_from_camera")
    original_result = client.post("/api/collection/samples", json={**payload, "step_id": "down/front"})
    assert original_result.status_code == 409
    assert "expired" in original_result.json()["detail"]
    wrong_label = client.post("/api/collection/samples", params=dataset, json={**payload, "step_id": "down/front"})
    assert wrong_label.status_code == 409
    saved = client.post("/api/collection/samples", params=dataset, json=payload)
    assert saved.status_code == 200, saved.text
    assert saved.json()["summary"]["counts"] == {"decrease_brightness/back_of_hand": 1}
    assert original.summary("person-001")["total"] == 0
    listed = client.get("/api/collection/samples", params={**dataset, **participant}).json()["samples"]
    reference = listed[0]["sample_ref"]
    assert client.get("/api/collection/image", params={**dataset, **participant, "sample_ref": reference}).content == jpeg
    deleted = client.post("/api/collection/samples/delete-selected", params=dataset,
                          json={**participant, "sample_refs": [reference]})
    assert deleted.json()["summary"]["total"] == 0


@pytest.mark.parametrize("first_extension", [True, False])
def test_identical_image_cannot_receive_conflicting_collection_labels(tmp_path, first_extension):
    original = CollectionStore(tmp_path)
    extension = CollectionStore(tmp_path, extension=True)
    settings = dict(participant_id="person-001", session_id="session-001",
                    handedness="right", finger_orientation="toward_camera")
    for store in (original, extension):
        store.add_participant(settings["participant_id"])
    jpeg = jpeg_bytes()
    stores_and_prompts = [(extension, "mute_unmute/palm_side"), (original, "no_gesture/relaxed_hand")]
    if not first_extension:
        stores_and_prompts.reverse()
    for index, (store, step) in enumerate(stores_and_prompts):
        token = store.freeze_bytes(index, jpeg, {})["token"]
        if index == 0:
            store.save(token=token, step_id=step, **settings)
        else:
            with pytest.raises(ValueError, match="already saved as"):
                store.save(token=token, step_id=step, **settings)
    if first_extension:
        token = extension.freeze_bytes(3, jpeg, {})["token"]
        with pytest.raises(ValueError, match="already saved as mute_unmute"):
            extension.save(token=token, step_id="stop_holder_movement/back_of_hand", **settings)


def test_concurrent_collectors_save_one_label_for_the_same_image(tmp_path):
    original = CollectionStore(tmp_path)
    extension = CollectionStore(tmp_path, extension=True)
    participant = "person-001"
    jpeg = jpeg_bytes()
    ready = Barrier(2)
    for store in (original, extension):
        store.add_participant(participant)

    def save(store, step_id):
        token = store.freeze_bytes(1, jpeg, {})["token"]
        ready.wait(timeout=5)
        try:
            store.save(token=token, participant_id=participant, session_id="one",
                       step_id=step_id, handedness="right", finger_orientation="toward_camera")
        except ValueError as error:
            assert "already saved as" in str(error)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [executor.submit(save, original, "no_gesture/relaxed_hand"),
                   executor.submit(save, extension, "mute_unmute/palm_side")]
        assert sum(future.result(timeout=15) for future in results) == 1
    assert original.summary(participant)["total"] + extension.summary(participant)["total"] == 1


def test_retired_negative_keeps_its_images_and_is_excluded_from_new_training(tmp_path):
    store = CollectionStore(tmp_path)
    store.add_participant("person-001")
    settings = dict(participant_id="person-001", session_id="session-001")
    token = store.freeze_bytes(1, jpeg_bytes(), {})["token"]
    with pytest.raises(ValueError, match="Unknown collection prompt"):
        store.save(token=token, step_id="no_gesture/thumb_little_sign", **settings)
    saved = Path(store.save(token=token, step_id="no_gesture/relaxed_hand", **settings)["image_path"])
    historical = tmp_path / "participants/person-001/no_gesture/thumb_little_sign/session-001" / saved.name
    historical.parent.mkdir(parents=True)
    saved.rename(historical)
    sidecar = saved.with_suffix(".json")
    row = json.loads(sidecar.read_text(encoding="utf-8"))
    row.update(step_id="no_gesture/thumb_little_sign", view="thumb_little_sign",
               image_path=historical.relative_to(tmp_path).as_posix())
    historical.with_suffix(".json").write_text(json.dumps(row), encoding="utf-8")
    sidecar.unlink()
    assert len(store.list_samples("person-001", row["step_id"])["samples"]) == 1
    _, report = load_collection_dataset(tmp_path)
    assert report["usable_feature_rows"] == 0
    assert report["excluded_by_design"][0]["reason"] == "historical_prompt_overlaps_an_active_command"
    assert historical.read_bytes() == jpeg_bytes()


@pytest.mark.parametrize("source", ["webcam", "ncm"])
def test_python_live_camera_saves_all_six_into_the_dashboard_dataset(tmp_path, monkeypatch, source):
    store = CollectionStore(tmp_path, extension=True)
    extension = run_live_camera.ExtensionCapture(store, "person-001", source)

    def unexpected_feedback(*_):
        pytest.fail("Extension collection must not open the original feedback store")

    monkeypatch.setattr(run_live_camera, "FeedbackStore", unexpected_feedback)
    recorder = run_live_camera.LiveFeedbackRecorder(None, extension=extension)
    for key in "vjtf":
        run_live_camera._handle_key(ord(key), None, recorder)
    assert not recorder.is_burst_active
    for index, label in enumerate(EXTRA_GESTURE_ACTIONS, start=1):
        frame = np.full((60, 80, 3), index * 30, dtype=np.uint8)
        raw_jpeg = run_live_camera.cv2.imencode(".jpg", frame)[1].tobytes() if source == "ncm" else None
        extension.observe(raw_jpeg)
        result = run_live_camera._scheduler_result(
            {"status": "no_hand", "runtime_prediction": "no_gesture"},
            source_frame_id=index, replaced_frames=0,
        )
        run_live_camera._handle_key(ord(str(index)), None, recorder, result, frame)
        assert recorder.target_gesture == label
        assert store.summary("person-001")["total"] == index - 1
        run_live_camera._handle_key(32, None, recorder, result, frame)
        row = store.list_samples("person-001", f"{label}/back_of_hand")["samples"][0]
        assert (row["label"], row["handedness"], row["finger_orientation"]) == (label, "left", "away_from_camera")
        if raw_jpeg is not None:
            assert store.sample_image("person-001", row["sample_ref"]) == raw_jpeg
    assert store.summary("person-001")["total"] == len(EXTRA_GESTURE_ACTIONS)
    assert not (tmp_path / "participants").exists()
    descriptor = json.loads((store.root / "dataset.json").read_text(encoding="utf-8"))
    assert descriptor["type"] == "gesture_extension_collection"
    assert descriptor["class_names"] == list(EXTRA_GESTURE_ACTIONS)


@pytest.mark.parametrize("source", ["webcam", "ncm"])
def test_dashboard_burst_uses_the_live_camera_frames_for_one_label(tmp_path, monkeypatch, source):
    import backend.app as module

    store = CollectionStore(tmp_path, extension=True)
    store.add_participant("person-001")
    monkeypatch.setattr(module, "collection_store", CollectionStore(tmp_path))
    monkeypatch.setattr(module, "extension_collection_store", store)
    monkeypatch.setattr(module, "current_health", lambda: {})
    monkeypatch.setattr(collection_module, "BURST_FRAME_INTERVAL_SECONDS", 0)
    ncm_frames = Queue()
    frames = [run_live_camera.cv2.imencode(".jpg", np.full((60, 80, 3), value, dtype=np.uint8))[1].tobytes()
              for value in range(5, 151, 5)]
    empty_frame = jpeg_bytes()
    observed = []

    class Camera:
        def start(self):
            pass

        def stop(self):
            pass

        def status(self):
            return {"camera_fps": 15.0, "connected": True}

        def wait_for_frame(self, after_frame_id, timeout):
            try:
                return ncm_frames.get(timeout=0.05)
            except Empty:
                return after_frame_id, None

    async def predict(jpeg, *_):
        observed.append(jpeg)
        return {"landmarks": [] if jpeg == empty_frame else [[0.4, 0.5]] * 21,
                "status": "predicted", "runtime_prediction": "right" if len(observed) % 2 else "no_gesture"}

    @asynccontextmanager
    async def no_lifespan(_):
        yield

    monkeypatch.setattr(module, "ncm_camera", Camera())
    monkeypatch.setattr(module, "_process_frame_with_limit", predict)
    monkeypatch.setattr(module.app.router, "lifespan_context", no_lifespan)
    path = "/ws/live" if source == "webcam" else "/ws/ncm-live"
    with TestClient(module.app) as client, client.websocket_connect(path) as socket, ThreadPoolExecutor(1) as worker:
        camera_session_id = socket.receive_json()["session_id"]
        payload = dict(camera_session_id=camera_session_id, participant_id="person-001",
                       session_id="burst-session", step_id="decrease_brightness/back_of_hand",
                       handedness="left", finger_orientation="away_from_camera")
        response_pending = worker.submit(client.post, "/api/collection/burst", json=payload)
        deadline = time.monotonic() + 4
        while camera_session_id not in module.active_collection_bursts and time.monotonic() < deadline:
            if response_pending.done():
                pytest.fail(response_pending.result().text)
            time.sleep(.01)
        assert camera_session_id in module.active_collection_bursts
        attempts = [empty_frame, frames[0], *frames]
        for frame_id, jpeg in enumerate(attempts):
            if source == "webcam":
                socket.send_bytes(jpeg)
            else:
                ncm_frames.put((frame_id, jpeg))
            while socket.receive_json()["type"] != "prediction":
                pass
        response = response_pending.result(timeout=8)
    assert response.status_code == 200, response.text
    assert response.json()["saved"] == 30
    assert observed == attempts
    rows = store.list_samples("person-001", "decrease_brightness/back_of_hand")["samples"]
    assert len(rows) == 30
    assert {store.sample_image("person-001", row["sample_ref"]) for row in rows} == set(frames)
    assert {(row["handedness"], row["finger_orientation"]) for row in rows} == {("left", "away_from_camera")}
    row = rows[0]
    assert json.loads((store.root / row["sample_ref"]).read_text(encoding="utf-8"))["source"] == source
    assert camera_session_id not in module.active_collection_bursts


@pytest.mark.parametrize("source", ["webcam", "ncm"])
def test_python_burst_starts_with_b_and_keeps_capture_conditions_fixed(tmp_path, monkeypatch, source):
    store = CollectionStore(tmp_path, extension=True)
    extension = run_live_camera.ExtensionCapture(store, "person-001", source)
    recorder = run_live_camera.LiveFeedbackRecorder(None, extension=extension)
    monkeypatch.setattr(collection_module, "BURST_FRAME_INTERVAL_SECONDS", 0)
    for key in "5vjt":
        run_live_camera._handle_key(ord(key), None, recorder)

    def offer_frame(frame_id, value, tracked=True):
        frame = np.full((60, 80, 3), value, dtype=np.uint8)
        jpeg = run_live_camera.cv2.imencode(".jpg", frame)[1].tobytes() if source == "ncm" else None
        extension.observe(jpeg)
        prediction = {"landmarks": [[0.4, 0.5]] * 21 if tracked else [], "runtime_prediction": "no_gesture"}
        recorder.step_burst(run_live_camera._scheduler_result(prediction, source_frame_id=frame_id, replaced_frames=0),
                            frame)

    try:
        run_live_camera._handle_key(ord("b"), None, recorder)
        assert recorder.is_burst_active
        offer_frame(1, 2)
        run_live_camera._handle_key(ord("B"), None, recorder)
        assert not recorder.is_burst_active
        assert store.summary("person-001")["total"] == 0
        run_live_camera._handle_key(ord("b"), None, recorder)
        for key in "2vjt":
            run_live_camera._handle_key(ord(key), None, recorder)
        offer_frame(2, 3, tracked=False)
        for frame_id in range(3, 33):
            offer_frame(frame_id, frame_id * 5)
        assert not recorder.is_burst_active
    finally:
        recorder.close()
    samples = store.list_samples("person-001")["samples"]
    assert len(samples) == 30
    assert {(row["label"], row["view"], row["handedness"], row["finger_orientation"]) for row in samples} == {
        ("mute_unmute", "back_of_hand", "left", "away_from_camera")
    }
    assert "BURST SAVED 30" in recorder.status_message
