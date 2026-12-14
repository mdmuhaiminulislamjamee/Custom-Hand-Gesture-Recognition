"""Local, image-first dataset collection. Labels come from the operator.

Per-image JSON is authoritative; exports can be rebuilt without losing raw
images when the current detector misses a hand. No prediction is a save gate.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path, PurePosixPath

from PIL import Image

from .config import ACTIVE_CLASS_NAMES, CLASS_NAMES, EXTRA_GESTURE_ACTIONS


DEFAULT_COLLECTION_ROOT = Path(os.getenv("GESTURE_COLLECTION_DIR", "D:/Data-Collection"))
EXTENSION_COLLECTION_DIR = "gesture-extension"
BURST_FRAME_COUNT = 30
BURST_FRAME_INTERVAL_SECONDS = 0.10
BURST_TIMEOUT_SECONDS = 15.0
FINGER_ORIENTATIONS = {"toward_camera", "away_from_camera"}
EXTENSION_VIEWS = {
    "palm_side": "Show the palm side. Capture both hands separately with the fingertips angled toward and away from the camera.",
    "back_of_hand": "Show the back of the hand. Capture both hands separately with the fingertips angled toward and away from the camera.",
}
EXTENSION_INSTRUCTIONS = {
    "progress_bar_forward": (
        "HaGRID Gun Left. Raise the thumb and extend the index and middle fingers "
        "together toward the LEFT edge of the unmirrored preview. Fold the ring "
        "and little fingers. Keep the two fingers primarily horizontal."
    ),
    "progress_bar_backward": (
        "HaGRID Gun Right. Raise the thumb and extend the index and middle fingers "
        "together toward the RIGHT edge of the unmirrored preview. Fold the ring "
        "and little fingers. Keep the two fingers primarily horizontal."
    ),
    "increase_brightness": (
        "HaGRID Three Up. Extend the index, middle, and ring fingers upward. "
        "Fold the thumb and little finger. Include examples with the three "
        "fingers close together and examples with them spread."
    ),
    "decrease_brightness": (
        "HaGRID Three Down. Extend the index, middle, and ring fingers downward. "
        "Fold the thumb and little finger. Include examples with the three "
        "fingers close together and examples with them spread."
    ),
    "mute_unmute": (
        "HaGRID Call. Extend the thumb and little finger. Fold the index, middle, "
        "and ring fingers. Vary wrist direction and tilt across captures."
    ),
    "stop_holder_movement": (
        "HaGRID Three3. Extend the index, middle, and little fingers. Fold the "
        "ring finger and thumb. Keep the hand upright or tilt it up to 70 degrees "
        "from upright, using the same angle range as Open Palm."
    ),
}
RETIRED_NEGATIVE_VIEWS = frozenset({"thumb_little_sign", "three_fingers", "dorsal_one_finger_curled"})
VIEWS = {
    "front": "Face the hand toward the camera. Keep the wrist visible.",
    "yaw_left": "Turn the hand slightly left while keeping the gesture's direction.",
    "yaw_right": "Turn the hand slightly right while keeping the gesture's direction.",
    "pitch_toward": "Tilt the fingers slightly toward the camera.",
    "pitch_away": "Tilt the fingers slightly away from the camera.",
    "roll_left": "Relax the wrist with a small left tilt; keep the intended direction clear.",
    "roll_right": "Relax the wrist with a small right tilt; keep the intended direction clear.",
    "casual": "Place the hand naturally. Vary its position and distance between photos.",
}
LABEL_TITLES: dict[str, str] = dict(zip(CLASS_NAMES, (
    "Left", "Right", "Up · index finger", "Down · index finger", "Open palm",
    "Like · thumb up", "Dorsal · fingers down", "OK",
)))
LABEL_TITLES.update({
    "fist": "Fist - mute",
    "thumb_down": "Thumb down - volume down",
    "peace": "Peace - turn 90 degrees",
    "rock": "Rock - backup",
    "stop_inverted": "Stop inverted - return to main position",
})


# Keep existing step IDs stable: saved images and their JSON sidecars use them.
# Context and detector cases are reviewed raw images, but cannot safely train a
# classifier whose only input is one hand's 76 landmark features.
NEGATIVE_GROUPS = (
    ("Dorsal hard negatives", "single", "hand_classifier", "Vary distance, background and lighting for both hands. Keep all four fingers extended.", tuple(
        (f"dorsal_{view}", "Show the back of the hand with index, middle, ring and little fingers extended outside XY -145 to -35 degrees. Include near-horizontal and downward poses with all four fingers extended. Upright four-finger poses inside that band may be Stop inverted.")
        for view in ("front", "yaw_left", "yaw_right", "casual")
    )),
    ("No hand", "none", "detector_only", "Vary the person, background, lighting and camera position; keep every hand out of view.", (
        ("background", "Keep both hands out of view. Vary your head position and the background."),
        ("face_ear", "Keep hands out of view while your face and ears are visible."),
        ("torso_no_hands", "Show your torso and shoulders with both hands outside the frame."),
        ("desk_clutter_no_hands", "Show a desk with ordinary objects but no visible hands."),
    )),
    ("Unrelated hand shapes", "single", "hand_classifier", "Use both hands and vary yaw, pitch, roll, distance and lighting. Keep the pose distinct from every command.", (
        ("middle_finger", "Raise only the middle finger. This is not a directional command."),
        ("ring_finger", "Raise only the ring finger. This is not a directional command."),
        ("little_finger", "Raise only the little finger. This is not a directional command."),
        ("relaxed_hand", "Let all four fingers curve loosely inward with the thumb at rest."),
        ("thumb_little_sign", "Historical prompt. The thumb-and-little pose now belongs to Mute / Unmute."),
        ("partial_fist", "Curl all four fingers halfway with the thumb resting beside them. Leave the palm open enough to distinguish it from Fist."),
        ("downward_fist", "Close the fist and tilt its wrist-to-knuckle direction below horizontal, from right toward down or left toward down. Include fingers toward the camera and a 30-degree forward pitch; all these lower angles are no_gesture."),
        ("bent_index", "Bend the index finger halfway while keeping the others relaxed; do not point in a command direction."),
        ("three_fingers", "Historical prompt. Review these images for Brightness or Stop Holder Movement."),
        ("four_fingers_spread", "Show four loosely curled or downward spread fingers with the thumb tucked. Avoid valid upright Stop inverted and full Open Palm."),
        ("thumb_sideways", "Show a sideways thumb with all four other fingers curled."),
        ("almost_ok", "Bring thumb and index near each other without closing an OK circle; keep the other fingers relaxed."),
        ("crossed_fingers", "Cross index and middle fingers; keep the remaining fingers folded. This is not Peace."),
    )),
    ("Near-command shapes", "single", "hand_classifier", "Make the stated difference from the command obvious in the saved frame. Retake any image that could fairly be labeled as a real command.", (
        ("index_middle_together", "Extend index and middle fingers close together with the thumb tucked. Straight touching fingers can be valid Peace. Save this ambiguous boundary for context review only."),
        ("thumb_up_half", "Raise the thumb partway with all four other fingers curled. Keep the thumb visibly bent to distinguish it from Like."),
        ("thumb_down_half", "Lower the thumb partway with all four other fingers curled. Keep the thumb visibly bent to distinguish it from Thumb Down."),
        ("palm_thumb_tucked", "Show the palm with four fingers extended but the thumb clearly tucked; this is not a five-finger Open Palm."),
        ("palm_two_fingers_curled", "Show the palm with the index and middle fingers clearly curled. Keep the ring and little fingers open."),
        ("ok_circle_fingers_folded", "Make a thumb-index circle but curl at least two of the other fingers; this is not the three-finger-extended OK command."),
        ("rock_middle_partly_open", "Extend the index and little fingers. Hold the middle finger halfway bent and keep the ring finger folded. A straight middle finger can make Stop Holder Movement."),
        ("dorsal_fingers_spread", "Show the back of the hand with all four fingers extended and spread outside XY -145 to -35 degrees. Keep the little finger extended in downward poses."),
        ("dorsal_one_finger_curled", "Historical prompt. Review these images for Brightness or Stop Holder Movement."),
        ("fist_one_finger_loose", "Curl most fingers but leave the ring or little finger clearly partly open; do not make a closed Fist."),
    )),
    ("Resting Dorsal", "single", "context_only", "Capture ordinary rest, not an intentional command. Include shoulder, elbow and wrist when possible; vary seated and standing views.", (
        ("dorsal_body_not_visible", "Crop out the body. Show the back of the hand with all four fingers extended outside XY -145 to -35 degrees. Keep the little finger extended in downward poses."),
        ("standing_arm_hanging", "Stand naturally with one arm hanging and the back of its relaxed hand toward the camera."),
        ("standing_hand_on_thigh", "Stand with a relaxed hand resting against the hip or thigh, fingers dropping downward."),
        ("seated_hand_on_lap", "Sit with a relaxed hand lying on the lap, back of hand visible."),
        ("seated_hand_on_desk", "Sit with forearm resting on the desk and hand relaxed near the desk edge."),
        ("seated_fingers_over_edge", "Let the relaxed fingers hang over the desk edge as in the reported false Dorsal example."),
        ("seated_folded_arm_dropped", "Sit with elbow bent beside the body and the relaxed hand hanging downward."),
        ("chin_rest_dorsal", "Rest the chin or cheek lightly on a relaxed hand, with the back of the hand visible."),
        ("hand_on_keyboard", "Rest the hand naturally over a keyboard without making a command."),
        ("hand_on_mouse", "Rest the hand naturally on a mouse without making a command."),
    )),
    ("Resting Fist", "single", "context_only", "Capture ordinary rest or grasping, not an intentional command. A closed hand alone can look identical to Fist.", (
        ("fist_fingers_away", "Close the hand with its fingers facing away from the camera. This opposite-facing view is no_gesture; retain the full image and orientation for review."),
        ("standing_loose_fist", "Stand with a loosely closed hand hanging at the side."),
        ("seated_fist_on_lap", "Sit with a naturally closed hand resting on the lap."),
        ("seated_fist_on_desk", "Sit with a naturally closed hand resting on the desk."),
        ("fist_near_chest_rest", "Keep a relaxed closed hand near the chest without presenting a command."),
        ("gripping_phone", "Hold a phone naturally; the fingers may resemble a fist."),
        ("gripping_cup", "Hold a cup or bottle naturally; do not present a Fist command."),
        ("gripping_bag", "Hold a bag handle or strap naturally with curled fingers."),
        ("holding_small_object", "Hold a small everyday object with curled fingers; keep the object visible."),
    )),
    ("Incidental pointing", "single", "context_only", "Capture everyday index-finger use, not an intended Left, Right, Up or Down command. Keep the surrounding activity visible.", (
        ("index_resting_on_desk", "Rest or tap the index finger on the desk while the arm remains supported."),
        ("index_touching_face", "Touch or scratch the face with the index finger without signaling a command."),
        ("index_holding_pen", "Hold or use a pen with the index finger extended along it."),
        ("index_partly_extended", "Leave the index finger only partly extended during a relaxed hand movement."),
        ("pointing_during_reach", "Reach for an object with an incidental extended index finger; keep the object visible."),
        ("index_near_camera", "Move an incidental extended index finger toward the camera during ordinary activity."),
    )),
    ("Occlusion and motion", "single", "detector_only", "Save raw difficult frames for detector and tracking evaluation. A partly observed hand may not provide trustworthy classifier features.", (
        ("partial_hand_frame", "Let part of a relaxed hand leave the image edge; do not form a command."),
        ("fingers_hidden_object", "Hide some relaxed fingers behind an object while keeping part of the hand visible."),
        ("hand_under_sleeve", "Let a sleeve partly cover the wrist or hand while the hand remains relaxed."),
        ("hand_over_face", "Place a relaxed hand partly in front of the face without making a command."),
        ("hand_turning", "Capture a relaxed hand during a wrist turn between poses, away from a stable command."),
        ("moving_hand_blur", "Move a relaxed hand during capture to include realistic motion blur."),
    )),
    ("Two hands", "both", "context_only", "Show both hands. These raw images test hand selection and context; the single-hand classifier cannot learn the two-hand relationship.", (
        ("both_hands_relaxed", "Keep both hands relaxed and visible, seated or standing."),
        ("both_hands_same_distance", "Show two relaxed hands at approximately the same camera distance."),
        ("both_hands_different_distances", "Show two relaxed hands with one clearly nearer the camera."),
        ("hands_crossed", "Cross or overlap two relaxed hands without forming a command."),
        ("one_hand_behind_other", "Partly hide one relaxed hand behind the other."),
    )),
)


def extension_collection_plan():
    return [
        dict(id=f"{label}/{view}", label=label, title=title, view=view,
             instruction=EXTENSION_INSTRUCTIONS[label], variation=variation,
             group=title, hand_mode="single", training_use="hand_classifier",
             allowed_orientations=sorted(FINGER_ORIENTATIONS), target=12,
             per_hand_target=6, per_orientation_target=3)
        for label, title in EXTRA_GESTURE_ACTIONS.items()
        for view, variation in EXTENSION_VIEWS.items()
    ]


def collection_plan(*, include_retired=False):
    plan = []
    for label in ACTIVE_CLASS_NAMES:
        views = list(VIEWS) if label in {*CLASS_NAMES[:4], "peace", "rock"} else ["front", "yaw_left", "yaw_right", "casual"]
        instruction = {
            "left": "Extend ONLY the index finger toward your left (right side of the unmirrored preview). Use either hand; vary palm, back and edge views, thumb position and a small upward/downward tilt while keeping the index primarily horizontal. Fold the middle, ring and little fingers.",
            "right": "Extend ONLY the index finger toward your right (left side of the unmirrored preview). Use either hand; vary palm, back and edge views, thumb position and a small upward/downward tilt while keeping the index primarily horizontal. Fold the middle, ring and little fingers.",
            "up": "Point ONLY the index finger upward. Fold the middle, ring, and little fingers.",
            "down": "Point ONLY the index finger downward. Fold the middle, ring, and little fingers.",
            "open_palm": "Show your palm with all five fingers visible. Start upright and tilt at most 70 degrees toward either side: image XY -160 to -20 degrees, including endpoints. Beyond either limit is no_gesture. Vary the wrist angle within this range across captures.",
            "like": "Give a thumbs-up with the other four fingers folded.",
            "ok": "Join thumb and index into a circle; extend the other three fingers.",
            "fist": "Close all four fingers into the palm and keep the thumb across them. Sweep from horizontal left through up to horizontal right with both hands. Include a 30-degree pitch toward the camera. Fists below horizontal are no_gesture.",
            "thumb_down": "Point the thumb downward and keep the other four fingers folded.",
            "peace": "Extend only the index and middle fingers as a V. Keep the thumb relaxed against the folded ring and little fingers. Vary wrist direction.",
            "rock": "Extend index and little finger. Fold middle and ring fingers. The thumb may be folded or extended.",
            "stop_inverted": "Show the back of the hand with four fingers extended, together or spread. Start upright and tilt at most 55 degrees toward either side: image XY -145 to -35 degrees, including endpoints. Beyond either limit is no_gesture. Use both hands in separate captures. This returns to the main position.",
        }[label]
        for view in views:
            plan.append(dict(id=f"{label}/{view}", label=label, title=LABEL_TITLES[label],
                             view=view, instruction=instruction, variation=VIEWS[view],
                             group="Commands", hand_mode="single", training_use="hand_classifier",
                             allowed_orientations=["toward_camera"] if label == "fist" else sorted(FINGER_ORIENTATIONS),
                             target=12, per_hand_target=6, per_orientation_target=6 if label == "fist" else 3))
    for group, hand_mode, training_use, variation, cases in NEGATIVE_GROUPS:
        for view, instruction in cases:
            if view in RETIRED_NEGATIVE_VIEWS and not include_retired:
                continue
            single = hand_mode == "single"
            plan.append(dict(id=f"no_gesture/{view}", label="no_gesture", title="No gesture",
                             view=view, instruction=instruction, variation=variation,
                             group=group, hand_mode=hand_mode,
                             training_use=("hand_classifier" if view == "dorsal_body_not_visible" else
                                           "context_only" if view in RETIRED_NEGATIVE_VIEWS | {"index_middle_together", "downward_fist", "fist_fingers_away"} else training_use),
                             allowed_orientations=(["away_from_camera"] if view == "fist_fingers_away"
                                                   else sorted(FINGER_ORIENTATIONS)) if single else [],
                             target=12, per_hand_target=6 if single else None,
                             per_orientation_target=(6 if view == "fist_fingers_away" else 3) if single else None))
    return plan


def identifier(value, description):
    value = str(value).strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", value):
        raise ValueError(f"{description}: use 1–48 letters, numbers, hyphens, or underscores.")
    if value.upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        raise ValueError(f"{description} is a reserved Windows name.")
    return value


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Include a random component so two store instances cannot overwrite one
    # another's temporary file before either one replaces the destination.
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _lock_sample_writes(root):
    # The dashboard and standalone recorder can save to this folder at once.
    with (root / ".collection-write.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield


class CollectionBurst:
    """Sample distinct, already processed frames from one camera stream."""

    def __init__(self, source, target=BURST_FRAME_COUNT):
        self.source = source
        self.target = target
        self.deadline = time.monotonic() + BURST_TIMEOUT_SECONDS
        self.frames = []
        self._seen_images = set()
        self._latest_frame_id = None
        self._last_at = float("-inf")

    @property
    def finished(self):
        return len(self.frames) >= self.target or time.monotonic() >= self.deadline

    def accepts(self, frame_id, result):
        return (not self.finished and frame_id != self._latest_frame_id
                and time.monotonic() - self._last_at >= BURST_FRAME_INTERVAL_SECONDS
                and len(result.get("landmarks") or []) == 21)

    def observe(self, frame_id, jpeg, result):
        if not self.accepts(frame_id, result):
            return False
        self._latest_frame_id = frame_id
        digest = hashlib.sha256(jpeg).hexdigest()
        if digest in self._seen_images:
            return False
        self._seen_images.add(digest)
        self._last_at = time.monotonic()
        frame = (self._last_at, int(frame_id), bytes(jpeg), copy.deepcopy(result), self.source)
        self.frames.append((frame, digest))
        return True


class CollectionStore:
    def __init__(self, root=DEFAULT_COLLECTION_ROOT, *, extension=False):
        self.original_root = self.root = Path(root).resolve()
        self.extension = extension
        if extension:
            self.root = self._inside(EXTENSION_COLLECTION_DIR)
            if self.root == self.original_root:
                raise ValueError("The two gesture collections need distinct storage folders.")
        self._lock = threading.RLock()
        self._frames = OrderedDict()
        self._latest = None
        self._latest_at = 0.0

    def _inside(self, *parts):
        path = self.root.joinpath(*parts).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Collection path escapes the configured storage folder.")
        return path

    def _plan(self, *, include_retired=False):
        return extension_collection_plan() if self.extension else collection_plan(include_retired=include_retired)

    def initialize(self):
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            self._inside("participants").mkdir(exist_ok=True)
            descriptor_path = self._inside("dataset.json")
            required = {
                "schema_version": 2,
                "type": "gesture_image_collection",
                "class_names": [*ACTIVE_CLASS_NAMES, "no_gesture"],
                "direction_semantics": "NCM unmirrored: image +x is left, -x is right, -y is up",
                "labels": "Human-confirmed; model predictions are diagnostics only",
                "split_policy": "Keep each participant in one split during retraining",
                "raw_images": "Original NCM or webcam JPEGs, no overlays or augmentation",
            }
            if self.extension:
                required.update(
                    type="gesture_extension_collection",
                    class_names=list(EXTRA_GESTURE_ACTIONS),
                    direction_semantics=(
                        "Unmirrored image: Gun Left (-x) = progress_bar_forward, "
                        "Gun Right (+x) = progress_bar_backward, Three Up (-y) = "
                        "increase_brightness, Three Down (+y) = decrease_brightness"
                    ),
                )
            if descriptor_path.exists():
                try:
                    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    raise ValueError("Collection dataset descriptor is not valid JSON.") from error
                if not isinstance(descriptor, dict):
                    raise ValueError("Collection dataset descriptor must be a JSON object.")
                existing_type = descriptor.get("type")
                if (existing_type in ("gesture_image_collection", "gesture_extension_collection")
                        and existing_type != required["type"]):
                    raise ValueError("This folder belongs to a different gesture collection.")
                migrated = {**descriptor, **required}
                if migrated != descriptor:
                    atomic_json(descriptor_path, migrated)
            else:
                atomic_json(descriptor_path, required)

    def observe(self, frame_id, jpeg, result, source="ncm"):
        # One immutable image/result pair avoids attaching the next camera frame
        # to the previous frame's landmarks. No disk I/O in the inference path.
        with self._lock:
            if source not in {"ncm", "webcam"}:
                raise ValueError("Unknown collection camera source.")
            self._latest = (
                int(frame_id), bytes(jpeg), copy.deepcopy(result), source
            )
            self._latest_at = time.monotonic()

    def _freeze_entry(self, frame_id, jpeg, result, source):
        if source not in {"ncm", "webcam"}:
            raise ValueError("Unknown collection camera source.")
        token = secrets.token_hex(16)
        self._frames[token] = (
            time.monotonic(), int(frame_id), bytes(jpeg), copy.deepcopy(result), source
        )
        while len(self._frames) > 12:
            self._frames.popitem(last=False)
        return dict(
            token=token,
            frame_id=int(frame_id),
            source=source,
            image_url="data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
            prediction=result.get("runtime_prediction", "no_gesture"),
            reason=result.get("action_reason", result.get("message", "")),
            landmarks=result.get("landmarks") or [],
            world_landmarks=result.get("world_landmarks") or [],
            plane_angles=result.get("plane_angles"),
            has_features=len(result.get("feature_vector") or []) == 76,
            issues=(result.get("quality") or {}).get("issues", []),
        )

    def freeze_bytes(self, frame_id, jpeg, result, source="webcam"):
        with self._lock:
            if source not in {"ncm", "webcam"}:
                raise ValueError("Unknown collection camera source.")
            try:
                with Image.open(BytesIO(jpeg)) as image:
                    if image.format != "JPEG":
                        raise ValueError("The uploaded webcam frame must be a JPEG image.")
                    image.verify()
            except Exception as error:
                raise ValueError("The uploaded webcam frame is not a valid image.") from error
            return self._freeze_entry(frame_id, jpeg, result, source)

    def freeze(self, *, frames_from=None):
        source_store = frames_from if frames_from is not None else self
        with source_store._lock:
            if source_store._latest is None or time.monotonic() - source_store._latest_at > 2.0:
                raise ValueError("No fresh camera frame. Connect the camera and wait for the preview.")
            entry = source_store._latest
        with self._lock:
            return self._freeze_entry(*entry)

    def add_participant(self, participant_id):
        participant_id = identifier(participant_id, "Participant ID")
        with self._lock:
            self.initialize()
            path = self._inside("participants", participant_id, "participant.json")
            if not path.exists():
                atomic_json(path, dict(participant_id=participant_id,
                                       created_at_utc=datetime.now(timezone.utc).isoformat()))
            labels = EXTRA_GESTURE_ACTIONS if self.extension else [*CLASS_NAMES, "no_gesture"]
            for label in labels:
                self._inside("participants", participant_id, label).mkdir(exist_ok=True)
            return self.summary(participant_id)

    def summary(self, participant_id=None):
        with self._lock:
            participants = []
            if self._inside("participants").exists():
                participants = sorted(p.parent.name for p in self._inside("participants").glob("*/participant.json"))
            counts, counts_by_hand, counts_by_hand_orientation, recent = {}, {}, {}, []
            if participant_id:
                participant_id = identifier(participant_id, "Participant ID")
                base = self._inside("participants", participant_id)
                for path in base.glob("*/*/*/*.json"):
                    if not path.resolve().is_relative_to(self.root):
                        continue
                    record = json.loads(path.read_text(encoding="utf-8"))
                    key = record["step_id"]
                    counts[key] = counts.get(key, 0) + 1
                    hand = record.get("handedness", "unspecified")
                    hand_counts = counts_by_hand.setdefault(key, {})
                    hand_counts[hand] = hand_counts.get(hand, 0) + 1
                    orientation = record.get("finger_orientation", "unspecified")
                    orientation_counts = counts_by_hand_orientation.setdefault(key, {}).setdefault(hand, {})
                    orientation_counts[orientation] = orientation_counts.get(orientation, 0) + 1
                    recent.append(dict(sample_id=record["sample_id"], label=record["label"],
                                       view=record["view"], image_path=record["image_path"],
                                       handedness=hand, finger_orientation=orientation,
                                       created_at_utc=record["created_at_utc"]))
            return dict(root=str(self.root), available=self.root.is_dir(), participants=participants,
                        participant_id=participant_id, counts=counts, counts_by_hand=counts_by_hand,
                        counts_by_hand_orientation=counts_by_hand_orientation,
                        total=sum(counts.values()),
                        recent=sorted(recent, key=lambda r: r["created_at_utc"], reverse=True)[:5],
                        plan=self._plan())

    def _metadata_from_ref(self, participant_id, sample_ref):
        reference = PurePosixPath(str(sample_ref))
        if reference.is_absolute() or ".." in reference.parts or reference.suffix.lower() != ".json":
            raise ValueError("Invalid selected image reference.")
        metadata_path = self._inside(*reference.parts)
        participant_base = self._inside("participants", participant_id)
        if not metadata_path.is_relative_to(participant_base):
            raise ValueError("Selected image does not belong to this participant.")
        if not metadata_path.is_file():
            raise ValueError("A selected image no longer exists.")
        return metadata_path

    def list_samples(self, participant_id, step_id=None):
        participant_id = identifier(participant_id, "Participant ID")
        if step_id is not None and not any(step["id"] == step_id for step in self._plan(include_retired=True)):
            raise ValueError("Unknown collection prompt.")
        with self._lock:
            base = self._inside("participants", participant_id)
            if not self._inside("participants", participant_id, "participant.json").is_file():
                raise ValueError("Create or select a participant first.")
            samples = []
            for metadata_path in base.glob("*/*/*/*.json"):
                if not metadata_path.resolve().is_relative_to(base):
                    continue
                record = json.loads(metadata_path.read_text(encoding="utf-8"))
                if step_id is not None and record.get("step_id") != step_id:
                    continue
                samples.append(dict(
                    sample_ref=metadata_path.relative_to(self.root).as_posix(),
                    sample_id=record["sample_id"], step_id=record["step_id"],
                    label=record["label"], view=record["view"],
                    handedness=record.get("handedness", "unspecified"),
                    finger_orientation=record.get("finger_orientation", "unspecified"),
                    image_path=record["image_path"], created_at_utc=record["created_at_utc"],
                ))
            return dict(samples=sorted(samples, key=lambda item: item["created_at_utc"], reverse=True))

    def sample_image(self, participant_id, sample_ref):
        participant_id = identifier(participant_id, "Participant ID")
        with self._lock:
            metadata_path = self._metadata_from_ref(participant_id, sample_ref)
            image_path = metadata_path.with_suffix(".jpg")
            if not image_path.is_file():
                raise ValueError("The selected image file is missing.")
            return image_path.read_bytes()

    def delete_selected(self, participant_id, sample_refs):
        participant_id = identifier(participant_id, "Participant ID")
        references = list(dict.fromkeys(str(reference) for reference in sample_refs))
        if not references or len(references) > 100:
            raise ValueError("Select between 1 and 100 images to delete.")
        with self._lock:
            selected = []
            for reference in references:
                metadata_path = self._metadata_from_ref(participant_id, reference)
                record = json.loads(metadata_path.read_text(encoding="utf-8"))
                selected.append((metadata_path, metadata_path.with_suffix(".jpg"), record))
            deleted = []
            for metadata_path, image_path, record in selected:
                if image_path.is_file():
                    image_path.unlink()
                metadata_path.unlink()
                deleted.append(dict(
                    sample_ref=metadata_path.relative_to(self.root).as_posix(),
                    sample_id=record.get("sample_id"), label=record.get("label"),
                    view=record.get("view"), handedness=record.get("handedness", "unspecified"),
                    finger_orientation=record.get("finger_orientation", "unspecified"),
                    image_path=record.get("image_path"),
                ))
            return dict(status="deleted", deleted=deleted, summary=self.summary(participant_id))

    def delete_last(self, participant_id):
        participant_id = identifier(participant_id, "Participant ID")
        with self._lock:
            base = self._inside("participants", participant_id)
            if not self._inside("participants", participant_id, "participant.json").is_file():
                raise ValueError("Create or select a participant first.")
            latest = None
            for metadata_path in base.glob("*/*/*/*.json"):
                resolved_metadata = metadata_path.resolve()
                if not resolved_metadata.is_relative_to(base) or resolved_metadata.suffix.lower() != ".json":
                    continue
                try:
                    record = json.loads(resolved_metadata.read_text(encoding="utf-8"))
                    created = datetime.fromisoformat(record["created_at_utc"])
                except (OSError, UnicodeError, json.JSONDecodeError, KeyError, ValueError):
                    continue
                candidate = (created, resolved_metadata, record)
                if latest is None or candidate[0] > latest[0]:
                    latest = candidate
            if latest is None:
                raise ValueError("This participant has no saved images to delete.")
            _, metadata_path, record = latest
            image_path = metadata_path.with_suffix(".jpg").resolve()
            if not image_path.is_relative_to(base):
                raise ValueError("The last image path is outside this participant's folder.")
            if image_path.is_file():
                image_path.unlink()
            metadata_path.unlink()
            return dict(status="deleted", deleted=dict(
                            sample_id=record.get("sample_id"), label=record.get("label"),
                            view=record.get("view"), handedness=record.get("handedness", "unspecified"),
                            finger_orientation=record.get("finger_orientation", "unspecified"),
                            image_path=record.get("image_path")),
                        summary=self.summary(participant_id))

    def _extension_duplicates(self, sample_ids):
        extension_root = self.original_root / EXTENSION_COLLECTION_DIR
        roots = (extension_root, self.original_root) if self.extension else (extension_root,)
        pattern = f"*/*/*/*/{next(iter(sample_ids))}.json" if len(sample_ids) == 1 else "*/*/*/*/*.json"
        duplicates = {}
        for root in roots:
            participants = root / "participants"
            if participants.is_symlink() or not participants.resolve().is_relative_to(self.original_root):
                continue
            for sidecar in participants.glob(pattern):
                if (sidecar.stem in sample_ids and sidecar.is_file()
                        and sidecar.resolve().is_relative_to(self.original_root)):
                    duplicates[sidecar.stem] = sidecar.relative_to(participants).parts[1]
        return duplicates

    def sample_target(self, *, participant_id, session_id, step_id, handedness="unspecified",
                      finger_orientation="unspecified", lighting="normal", distance="medium", note=""):
        participant_id = identifier(participant_id, "Participant ID")
        session_id = identifier(session_id, "Session ID")
        step = next((s for s in self._plan() if s["id"] == step_id), None)
        if step is None:
            raise ValueError("Unknown collection prompt.")
        if step["label"] == "fist" and finger_orientation == "away_from_camera":
            raise ValueError("Opposite-facing fists are no_gesture. Use the reverse-facing Fist negative prompt.")
        if step["view"] == "fist_fingers_away" and finger_orientation == "toward_camera":
            raise ValueError("Reverse-facing Fist negatives must have their fingers away from the camera.")
        if handedness not in {"left", "right", "both", "none", "unspecified"} or finger_orientation not in {*FINGER_ORIENTATIONS, "none", "unspecified"} or lighting not in {"normal", "dim", "backlit"} or distance not in {"near", "medium", "far"}:
            raise ValueError("Unknown recording condition.")
        if self.extension and (handedness not in {"left", "right"} or finger_orientation not in step["allowed_orientations"]):
            raise ValueError("Choose the physical hand and finger angle for this image.")
        if not self._inside("participants", participant_id, "participant.json").is_file():
            raise ValueError("Create or select a participant first.")
        return dict(participant_id=participant_id, session_id=session_id, step=step,
                    handedness=handedness, finger_orientation=finger_orientation,
                    lighting=lighting, distance=distance, note=str(note).strip()[:500])

    def _write_sample(self, entry, digest, *, participant_id, session_id, step,
                      handedness, finger_orientation, lighting, distance, note):
        _, frame_id, jpeg, prediction, source = entry
        try:
            with Image.open(BytesIO(jpeg)) as image:
                if image.format != "JPEG":
                    raise ValueError("The frozen camera frame is not a JPEG image.")
                width, height = image.size
                image.verify()
        except Exception as error:
            raise ValueError("The frozen camera frame is not a valid JPEG image.") from error
        sample_id = digest[:24]
        directory = self._inside("participants", participant_id, step["label"], step["view"], session_id)
        metadata_path = directory / f"{sample_id}.json"
        if metadata_path.exists():
            raise ValueError("This image is already saved in this session. Move the hand and capture again.")
        image_path = directory / f"{sample_id}.jpg"
        captured_at = datetime.now(timezone.utc).isoformat()
        record = dict(schema_version=2, sample_id=sample_id, participant_id=participant_id,
                      session_id=session_id, step_id=step["id"], label=step["label"], view=step["view"],
                      group=step["group"], hand_mode=step["hand_mode"], training_use=step["training_use"],
                      created_at_utc=captured_at, source=source, frame_id=frame_id,
                      image_path=image_path.relative_to(self.root).as_posix(), image_sha256=digest,
                      width=width, height=height, handedness=handedness,
                      finger_orientation=finger_orientation, lighting=lighting,
                      distance=distance, note=note, reviewed=True,
                      feature_vector=prediction.get("feature_vector"), landmarks=prediction.get("landmarks"),
                      feature_space="smoothed_landmarks_in_center_92_percent_square",
                      prediction={k: prediction.get(k) for k in (
                          "raw_prediction", "runtime_prediction", "known_gesture_mass", "action_reason", "quality")})
        # The sidecar is published last so incomplete writes are undiscoverable.
        temporary = image_path.with_name(f".{image_path.name}.{secrets.token_hex(8)}.tmp")
        directory.mkdir(parents=True, exist_ok=True)
        try:
            temporary.write_bytes(jpeg)
            temporary.replace(image_path)
            atomic_json(metadata_path, record)
        except Exception:
            image_path.unlink(missing_ok=True)
            raise
        finally:
            temporary.unlink(missing_ok=True)
        return dict(status="saved", image_path=str(image_path), sample_id=sample_id,
                    has_features=bool(record["feature_vector"]))

    def save(self, *, token, **settings):
        with self._lock:
            entry = self._frames.get(token)
            if entry is None or time.monotonic() - entry[0] > 180:
                raise ValueError("The reviewed image expired. Capture a fresh image.")
            target = self.sample_target(**settings)
            digest = hashlib.sha256(entry[2]).hexdigest()
            sample_id = digest[:24]
            with _lock_sample_writes(self.original_root):
                other_label = self._extension_duplicates({sample_id}).get(sample_id)
                if other_label is not None:
                    raise ValueError(f"This image is already saved as {other_label}. Use a different photo or review the existing label.")
                saved = self._write_sample(entry, digest, **target)
            self._frames.pop(token)
            return dict(**saved, summary=self.summary(target["participant_id"]))

    def save_burst(self, burst, target):
        saved = duplicates = 0
        error_message = None
        if not burst.frames:
            raise ValueError("No hand was tracked during the burst. Hold the selected pose in view and try again.")
        sample_ids = {digest[:24] for _, digest in burst.frames}
        with self._lock, _lock_sample_writes(self.original_root):
            known_ids = set(self._extension_duplicates(sample_ids))
            for entry, digest in burst.frames:
                sample_id = digest[:24]
                if sample_id in known_ids:
                    duplicates += 1
                    continue
                try:
                    self._write_sample(entry, digest, **target)
                except (OSError, ValueError) as error:
                    if saved == 0:
                        raise
                    error_message = str(error)
                    break
                saved += 1
                known_ids.add(sample_id)
        return dict(saved=saved, duplicates=duplicates, error=error_message,
                    summary=self.summary(target["participant_id"]))
