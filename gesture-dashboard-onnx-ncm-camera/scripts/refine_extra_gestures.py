"""Train the HaGRID seek and downward Three classifier on the published splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from backend.config import PROJECT_ROOT
from backend.extra_gestures import (
    MODEL_FILE,
    REFINED_POSE_CLASSES,
    ExtraPoseClassifier,
    PoseHead,
    pose_features,
    refined_shape_candidates,
)
from scripts.collect_extra_gesture_data import CACHE, HAGRID_URL, cache_samples, POSES, NEARBY_POSES
from scripts.train_extra_gestures import augment, load_split


HARD_NEGATIVES = ("one", "thumb_index", "point", "peace_inverted")
ASSET_DIR = PROJECT_ROOT / "static_gesture_runtime/flutter/assets/models"


def samples(cache: Path, split: str):
    points, labels, people, source, provenance = load_split(cache, split)
    frames, targets, subjects, origins = [points], [np.where(labels > 2, 0, labels)], [people], [source]
    for name in HARD_NEGATIVES:
        with np.load(cache / f"{split}_{name}.npz", allow_pickle=False) as data:
            hands = data["landmarks"]
            frames.append(hands)
            targets.append(np.zeros(len(hands), dtype=np.int64))
            subjects.append(data["groups"])
            origins.append(np.full(len(hands), name))
            provenance[name] = {
                "samples": len(hands),
                "participants": len(set(data["groups"].tolist())),
                "annotation_payload_sha256": data["member_sha256"].item(),
            }
    return tuple(np.concatenate(part) for part in (frames, targets, subjects, origins)) + (provenance,)


def rotate_in_image(points: np.ndarray, degrees: np.ndarray) -> np.ndarray:
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    transforms = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
    return points @ transforms.transpose(0, 2, 1)


def directed_pose(points: np.ndarray, label: int, angles: np.ndarray) -> np.ndarray:
    centered = points - points[:, :1]
    if label == 1:
        axis = centered[:, 8] - centered[:, 5]
    else:
        axis = (centered[:, [8, 12, 16]] - centered[:, [5, 9, 13]]).mean(axis=1)
    direction = np.rad2deg(np.arctan2(axis[:, 1], axis[:, 0]))
    return rotate_in_image(centered, angles - direction)


def training_views(points: np.ndarray, labels: np.ndarray, rng: np.random.Generator):
    """Create paired horizontal gun poses and downward Three at varied pitch."""
    altered = augment(points, labels, rng)
    x = [pose_features(points), pose_features(altered)]
    y = [labels, labels]
    counts = {}
    for label, center, positive_key, opposite_key in (
            (1, 0., "gun_right", "gun_left"), (2, 90., "three_down", "three_down_reflected")):
        hand = altered[labels == label]
        angle = center + rng.uniform(-34., 34., len(hand))
        hand = directed_pose(hand, label, angle)
        # Compress horizontal and vertical projection independently. Reflected
        # pairs preserve the thumb's vertical placement and the finger shape.
        hand *= rng.uniform(.58, 1.08, size=(len(hand), 1, 2))
        x.extend((pose_features(hand), pose_features(hand * [-1., 1.])))
        y.extend([np.full(len(hand), label, dtype=np.int64)] * 2)
        counts.update({positive_key: len(hand), opposite_key: len(hand)})
    return np.concatenate(x), np.concatenate(y), counts


def photo_features(photo_dir: Path, cache: Path):
    """Re-detect official training images in source and camera command views."""
    import cv2
    import mediapipe as mp

    selected: dict[str, tuple[int, str, np.ndarray]] = {}
    for name, label in (("one", 0), ("three_gun", 1), ("three", 2)):
        with np.load(cache / f"train_{name}.npz", allow_pickle=False) as data:
            for image, person, points in zip(data["ids"], data["groups"], data["landmarks"]):
                selected[f"{name}--{image.split(':')[0]}"] = (label, person, points)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(PROJECT_ROOT / "models/hand_landmarker.task")),
        num_hands=2, min_hand_detection_confidence=.55, min_hand_presence_confidence=.55,
    )
    feature_rows, labels, people, evidence = [], [], set(), {}
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        def measured(image, expected, label):
            h, w = image.shape[:2]
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image))
            if not result.hand_landmarks:
                return False
            points = [np.asarray([(p.x * w, p.y * h) for p in landmarks])
                      for landmarks in result.hand_landmarks]
            distances = [np.linalg.norm(p.mean(axis=0) - expected) for p in points]
            index = int(np.argmin(distances))
            if distances[index] > .13 * min(w, h):
                return False
            world = np.asarray([(p.x, p.y, p.z) for p in result.hand_world_landmarks[index]])
            feature_rows.extend((pose_features(points[index]), pose_features(world)))
            labels.extend((label, label))
            return True

        for path in sorted(photo_dir.glob("*.jpg")):
            if path.stem not in selected:
                continue
            label, person, annotation = selected[path.stem]
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]
            pixels = annotation * [w, h]
            center = pixels.mean(axis=0)
            start = len(labels)
            measured(rgb, center, label)
            axis = (pixels[8] - pixels[5] if label != 2 else
                    (pixels[[8, 12, 16]] - pixels[[5, 9, 13]]).mean(axis=0))
            angle = np.rad2deg(np.arctan2(axis[1], axis[0]))
            size = 130. / max(float(np.ptp(pixels, axis=0).max()), 1.)
            target_angle = 90. if label == 2 else 0.
            transform = cv2.getRotationMatrix2D(tuple(center), angle - target_angle, size)
            target = np.array([320., 240.])
            transform[:, 2] += target - center
            cropped = cv2.warpAffine(rgb, transform, (640, 480), borderMode=cv2.BORDER_REPLICATE)
            measured(cropped, target, label)
            if label == 1:
                measured(cv2.flip(cropped, 1), target, label)
            if len(labels) > start:
                people.add(person)
                evidence[path.stem] = {
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "feature_rows": len(labels) - start,
                }
    return np.asarray(feature_rows), np.asarray(labels), people, evidence


def qualify(model: dict, split) -> dict:
    points, expected, subjects, source, _ = split
    classifier = PoseHead(model, REFINED_POSE_CLASSES)
    features = pose_features(points)
    scores = classifier.probabilities(features)
    top = scores.argmax(axis=1)
    best = scores[np.arange(len(scores)), top]
    margin = best - np.partition(scores, -2, axis=1)[:, -2]
    column = np.maximum(0, top - 1)
    eligible = (top > 0) & refined_shape_candidates(features)[np.arange(len(scores)), column]
    accepted = np.where(eligible & (margin >= .30) & (best >= classifier.thresholds[column]), top, 0)
    return {
        "participants": len(set(subjects.tolist())),
        "claims_on_legacy": int(np.count_nonzero((source == "legacy") & (accepted != 0))),
        "poses": {
            pose: {
                "samples": int(np.count_nonzero(expected == index)),
                "correct": int(np.count_nonzero((expected == index) & (accepted == index))),
                "incorrect_accepts": int(np.count_nonzero((expected != index) & (accepted == index))),
                "incorrect_sources": sorted(set(source[(expected != index) & (accepted == index)].tolist())),
            }
            for index, pose in enumerate(REFINED_POSE_CLASSES[1:], start=1)
        },
    }


def fit(cache: Path, photos: Path | None):
    data = {split: samples(cache, split) for split in ("train", "val", "test")}
    subjects = {key: set(row[2].tolist()) for key, row in data.items()}
    if any(subjects[a] & subjects[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("HaGRID participant overlap across the published splits")
    points, labels, _, _, _ = data["train"]
    features, targets, directions = training_views(points, labels, np.random.default_rng(20261213))
    photo_evidence = {}
    if photos is not None:
        photo_x, photo_y, photo_subjects, photo_evidence = photo_features(photos, cache)
        if photo_subjects & (subjects["val"] | subjects["test"]):
            raise ValueError("Detector landmark training data overlaps validation or test subjects")
        if len(photo_y):
            # Real image and metric landmarks get enough weight to influence
            # the model alongside the much larger 2-D annotation set.
            features = np.concatenate((features, np.tile(photo_x, (20, 1))))
            targets = np.concatenate((targets, np.tile(photo_y, 20)))
    scaler = StandardScaler().fit(features)
    net = MLPClassifier(hidden_layer_sizes=(44,), max_iter=125, batch_size=768,
                        random_state=20261213, n_iter_no_change=14,
                        alpha=.004, learning_rate_init=.002)
    net.fit(scaler.transform(features), targets)
    hidden = net.coefs_[0] / scaler.scale_[:, None]
    head = {
        "schema_version": 1,
        "pose_classes": list(REFINED_POSE_CLASSES),
        "hidden": hidden.round(10).tolist(),
        "hidden_bias": (net.intercepts_[0] - scaler.mean_ @ hidden).round(10).tolist(),
        "output": net.coefs_[1].round(10).tolist(),
        "output_bias": net.intercepts_[1].round(10).tolist(),
        "thresholds": [.92, .92],
    }
    for index, pose in enumerate(REFINED_POSE_CLASSES[1:]):
        # Select on validation only. Original pointing and thumb-index samples
        # are in the negative set.
        for threshold in (.90, .92, .94, .96, .98, .99, .995, .999):
            head["thresholds"][index] = threshold
            metric = qualify(head, data["val"])["poses"][pose]
            if metric["incorrect_accepts"] <= 2 and "legacy" not in metric["incorrect_sources"]:
                break
    report = {
        "source": "https://github.com/hukenovs/hagrid",
        "annotation_archive": HAGRID_URL,
        "base_head_preserved": True,
        "fit_samples_including_augmentation": len(targets),
        "direction_training_views": directions,
        "detector_training_photos": photo_evidence,
        "annotation_members": {key: row[-1] for key, row in data.items()},
        "metrics": {split: qualify(head, data[split]) for split in ("val", "test")},
        "thresholds": head["thresholds"],
    }
    return head, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--report", type=Path, default=Path(".runtime/extra-gestures/correction/retraining.json"))
    args = parser.parse_args()
    if args.collect:
        cache_samples(args.cache, (*POSES, *NEARBY_POSES, *HARD_NEGATIVES))
    head, report = fit(args.cache, args.photos)
    desktop = PROJECT_ROOT / "models" / MODEL_FILE
    bundle = json.loads(desktop.read_text(encoding="utf-8"))
    bundle["seek_and_brightness_down"] = head
    ExtraPoseClassifier(bundle)
    payload = (json.dumps(bundle, separators=(",", ":")) + "\n").encode("utf-8")
    desktop.write_bytes(payload)
    (ASSET_DIR / MODEL_FILE).write_bytes(payload)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("direction_training_views", "metrics", "thresholds")}, indent=2))


if __name__ == "__main__":
    main()
