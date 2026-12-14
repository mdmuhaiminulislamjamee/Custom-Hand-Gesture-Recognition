"""HaGRID pose extension using the same landmarks as the original classifier."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .config import OPEN_PALM_MAX_TILT_FROM_UP_DEGREES


MODEL_FILE = "gesture_extra_poses.json"
POSE_CLASSES = ("other", "three_gun", "three", "call", "three3")
REFINED_POSE_CLASSES = ("other", "three_gun", "three")
FEATURE_COUNT = 31
_CHAINS = np.arange(1, 21).reshape(5, 4)
_PAIRS = np.array(((4, 5), (4, 8), (4, 12), (4, 16), (4, 20), (4, 17),
                   (8, 12), (12, 16), (16, 20), (8, 20), (8, 16)))
_EXTENDED = np.array(((True, True, False, False), (True, True, True, False),
                      (False, False, False, True), (True, True, False, True)))


@dataclass(frozen=True, slots=True)
class ExtraGesture:
    label: str
    pose: str
    confidence: float
    margin: float
    participant_refined: bool = False

    @property
    def reserves_pose(self) -> bool:
        return (not self.participant_refined
                and (self.pose == "three_gun" or self.label == "decrease_brightness"))


def pose_features(points: np.ndarray) -> np.ndarray:
    """Extract scale, rotation and reflection invariant features in XY or XYZ."""
    scale = np.maximum(np.linalg.norm(points[..., 9, :] - points[..., 0, :], axis=-1), 1e-8)
    chains = points[..., _CHAINS, :]
    bones = np.diff(chains, axis=-2)
    lengths = np.linalg.norm(bones, axis=-1)
    chord = np.linalg.norm(chains[..., 3, :] - chains[..., 0, :], axis=-1)
    radial = (np.linalg.norm(chains[..., 3, :] - points[..., None, 0, :], axis=-1)
              - np.linalg.norm(chains[..., 0, :] - points[..., None, 0, :], axis=-1))
    joints = (bones[..., 1:, :] * bones[..., :-1, :]).sum(axis=-1)
    joints /= np.maximum(lengths[..., 1:] * lengths[..., :-1], 1e-8)
    # Distal joint alignment and fingertip gaps provide extra shape evidence.
    gaps = np.linalg.norm(points[..., _PAIRS[:, 0], :] - points[..., _PAIRS[:, 1], :], axis=-1)
    return np.concatenate((chord / np.maximum(lengths.sum(axis=-1), 1e-8),
                           chord / scale[..., None], radial / scale[..., None],
                           joints[..., :, -1], gaps / scale[..., None]), axis=-1)


def shape_candidates(features: np.ndarray) -> np.ndarray:
    """Require the expected long and folded fingers before running the model."""
    straight, reach, gain = features[..., 1:5], features[..., 6:10], features[..., 11:15]
    extended = (straight >= .83) & (reach >= .38) & (gain >= .14)
    folded = (straight <= .82) | (reach <= .34) | (gain <= .13)
    match = np.where(_EXTENDED, extended[..., None, :], folded[..., None, :]).all(axis=-1)
    match[..., 0] &= (features[..., 0] >= .81) & (features[..., 20] >= .49)
    match[..., 2] &= ((features[..., 0] >= .81) & (features[..., 20] >= .27)
                      & (features[..., 24] >= .98) & (features[..., 9] >= .60)
                      & (features[..., 14] >= .58))
    return match


def refined_shape_candidates(features: np.ndarray) -> np.ndarray:
    """Require two long fingers for seek and a clearly folded pinky for Three."""
    straight = features[..., 1:5]
    reach = features[..., 6:10]
    gain = features[..., 11:15]
    long = (straight >= .78) & (reach >= .34) & (gain >= .12)
    short = (straight <= .84) | (reach <= .34) | (gain <= .13)
    # A hidden folded pinky can be reconstructed as a straight but short chain.
    # Compare its extension to Ring instead of accepting a four-finger palm.
    folded_pinky = short[..., 3] | (
        (gain[..., 3] <= .48 * gain[..., 2]) & (reach[..., 3] <= .86 * reach[..., 2])
    )
    gun = (long[..., 0] & long[..., 1] & short[..., 2] & folded_pinky
           & (features[..., 0] >= .78) & (features[..., 20] >= .43)
           & (features[..., 25] >= .54))
    three = long[..., :3].all(axis=-1) & folded_pinky
    return np.stack((gun, three), axis=-1)


def participant_shape_candidates(features: np.ndarray, image_features: np.ndarray | None = None) -> np.ndarray:
    """Allow a foreshortened folded pinky in camera captures of Three."""
    candidates = refined_shape_candidates(features)
    straight, reach, gain = features[..., 1:5], features[..., 6:10], features[..., 11:15]
    long = (straight >= .76) & (reach >= .33) & (gain >= .11)
    pinky_short = (straight[..., 3] <= .84) | (
        (reach[..., 3] <= .76 * reach[..., 2]) & (gain[..., 3] <= .74 * gain[..., 2])
    )
    candidates[..., 1] = long[..., :3].all(axis=-1) & pinky_short
    if image_features is not None:
        visible_three = ((image_features[1:4] >= .76) & (image_features[6:9] >= .33)
                         & (image_features[11:14] >= .11)).all()
        metric_pinky_short = (features[4] <= .89
                              or (features[9] <= .80 * features[8] and features[14] <= .74 * features[13])
                              or (features[9] <= .88 * features[8] and features[14] <= 0.))
        candidates[1] |= visible_three and metric_pinky_short
    return candidates


class PoseHead:
    """Dense landmark classifier shared by the original and refined poses."""

    def __init__(self, model: dict, classes: tuple[str, ...]):
        self.classes = classes
        self.hidden = np.asarray(model["hidden"], dtype=np.float64)
        self.hidden_bias = np.asarray(model["hidden_bias"], dtype=np.float64)
        self.output = np.asarray(model["output"], dtype=np.float64)
        self.output_bias = np.asarray(model["output_bias"], dtype=np.float64)
        self.thresholds = np.asarray(model["thresholds"], dtype=np.float64)
        width = len(self.hidden_bias)
        if (model.get("schema_version") != 1 or tuple(model["pose_classes"]) != classes
                or width < 1 or width > 64 or self.hidden.shape != (FEATURE_COUNT, width)
                or self.output.shape != (width, len(classes))
                or self.output_bias.shape != (len(classes),) or self.thresholds.shape != (len(classes) - 1,)
                or not all(np.isfinite(x).all() for x in (
                    self.hidden, self.hidden_bias, self.output, self.output_bias, self.thresholds))
                or not np.all((self.thresholds >= .75) & (self.thresholds <= 1))):
            raise ValueError("Invalid HaGRID pose extension model")

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        hidden = np.maximum(features @ self.hidden + self.hidden_bias, 0.)
        logits = hidden @ self.output + self.output_bias
        terms = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return terms / terms.sum(axis=-1, keepdims=True)

    def pose(self, features: np.ndarray, candidates: np.ndarray) -> tuple[str, float, float] | None:
        if not candidates.any():
            return None
        probabilities = self.probabilities(features)
        index = int(probabilities.argmax())
        if index == 0 or not candidates[index - 1]:
            return None
        confidence = float(probabilities[index])
        margin = confidence - float(np.partition(probabilities, -2)[-2])
        if confidence < self.thresholds[index - 1] or margin < .30:
            return None
        return self.classes[index], confidence, margin


class ExtraPoseClassifier(PoseHead):
    def __init__(self, model: dict, minimum_axis_dominance: float = .73):
        super().__init__(model, POSE_CLASSES)
        self.minimum_axis_dominance = minimum_axis_dominance
        self.refinement = (PoseHead(model["seek_and_brightness_down"], REFINED_POSE_CLASSES)
                           if "seek_and_brightness_down" in model else None)
        self.participant_refinement = (PoseHead(model["participant_refinement"], REFINED_POSE_CLASSES)
                                       if "participant_refinement" in model else None)

    @classmethod
    def load(cls, path: Path, minimum_axis_dominance: float = .73) -> ExtraPoseClassifier | None:
        if not path.is_file():
            return None
        return cls(json.loads(path.read_text(encoding="utf-8")), minimum_axis_dominance)

    def match(self, landmarks, image_shape, world_landmarks=None, *,
              allow_other_poses: bool = True) -> ExtraGesture | None:
        if image_shape is None:
            return None
        pixels = np.asarray(landmarks)[:, :2] * (image_shape[1], image_shape[0])
        world = None if world_landmarks is None else np.asarray(world_landmarks, dtype=np.float64)
        if world is not None and (
                world.shape != (21, 3) or not np.isfinite(world).all()
                or np.linalg.norm(world[9] - world[0]) < 1e-6):
            world = None
        # Projected landmarks are often more faithful around hidden knuckles.
        # Metric landmarks provide a second view when projection hides joints.
        image_features = pose_features(pixels)
        image_refined = None
        if self.refinement is not None:
            image_refined = self._match_refined(image_features, pixels, None)
            if image_refined is not None and image_refined.label != "no_gesture":
                return image_refined
        if image_refined is None and allow_other_poses:
            match = self._match_original(image_features, pixels, None)
            if match is not None:
                return match
        if world is None:
            return image_refined or self._match_participant(image_features, pixels, None)
        world_features = pose_features(world)
        if self.refinement is not None:
            match = self._match_refined(world_features, pixels, world)
            if match is not None and (image_refined is None or match.pose == image_refined.pose):
                return match
        if image_refined is not None:
            return image_refined
        original = self._match_original(world_features, pixels, world) if allow_other_poses else None
        return (original or self._match_participant(image_features, pixels, None)
                or self._match_participant(world_features, pixels, world, image_features))

    def _match_participant(self, features, pixels, world, image_features=None) -> ExtraGesture | None:
        if self.participant_refinement is None:
            return None
        match = self.participant_refinement.pose(features, participant_shape_candidates(features, image_features))
        if match is None:
            return None
        pose, confidence, margin = match
        label = self._command(pose, pixels, world)
        return ExtraGesture(label, pose, confidence, margin, participant_refined=True) if label else None

    def _match_refined(self, features, pixels, world) -> ExtraGesture | None:
        match = self.refinement.pose(features, refined_shape_candidates(features))
        if match is None:
            return None
        pose, confidence, margin = match
        label = self._command(pose, pixels, world)
        if pose == "three_gun":
            # A verified gun pose outside the horizontal sector must abstain.
            # It cannot become an original single-finger movement command.
            return ExtraGesture(label or "no_gesture", pose, confidence, margin)
        if label == "decrease_brightness":
            return ExtraGesture(label, pose, confidence, margin)
        return None

    def _match_original(self, features, pixels, world) -> ExtraGesture | None:
        match = self.pose(features, shape_candidates(features))
        if match is None:
            return None
        pose, confidence, margin = match
        label = self._command(pose, pixels, world)
        if self.refinement is not None and (pose == "three_gun" or label == "decrease_brightness"):
            return None
        return ExtraGesture(label, pose, confidence, margin) if label else None

    def _command(self, pose: str, pixels: np.ndarray, world: np.ndarray | None) -> str | None:
        if pose == "call":
            return "mute_unmute"

        palm = pixels[[5, 9, 13, 17]].mean(axis=0) - pixels[0]
        palm_scale = max(float(np.linalg.norm(pixels[9] - pixels[0])), 1e-8)
        if pose == "three3":
            # The Open Palm angle band is applied to the same wrist-to-MCP axis.
            tilt = abs(float(np.degrees(np.arctan2(palm[0], -palm[1]))))
            if np.linalg.norm(palm) > 1e-8 and tilt <= OPEN_PALM_MAX_TILT_FROM_UP_DEGREES + 1e-4:
                return "stop_holder_movement"
            return None

        if pose == "three_gun":
            # Match the Left/Right screen sectors using the index axis. The
            # second finger must follow it. Image-left is Forward.
            index, middle = pixels[[8, 12]] - pixels[[5, 9]]
            norm = float(np.linalg.norm(index))
            middle_norm = float(np.linalg.norm(middle))
            if (norm < .18 * palm_scale
                    or abs(index[0]) < self.minimum_axis_dominance * norm):
                return None
            if middle_norm >= .18 * palm_scale:
                if np.dot(index, middle) < .65 * norm * middle_norm:
                    return None
            elif world is None or self.refinement is None:
                return None
            else:
                axis = world[8] - world[5]
                peer = world[12] - world[9]
                if (np.linalg.norm(axis[:2]) < .20 * np.linalg.norm(axis)
                        or np.dot(axis, peer) < .70 * np.linalg.norm(axis) * np.linalg.norm(peer)):
                    return None
            return "progress_bar_forward" if index[0] < 0 else "progress_bar_backward"

        fingers = pixels[[8, 12, 16]] - pixels[[5, 9, 13]]
        axis = fingers.mean(axis=0)
        # World joints establish the shape on foreshortened views. Use the
        # visible palm direction when pointing into the lens collapses XY.
        if np.linalg.norm(axis) < .25 * palm_scale and world is not None:
            axis = palm
        norm = float(np.linalg.norm(axis))
        if norm < .18 * palm_scale or abs(axis[1]) < self.minimum_axis_dominance * norm:
            return None
        return "increase_brightness" if axis[1] < 0 else "decrease_brightness"
