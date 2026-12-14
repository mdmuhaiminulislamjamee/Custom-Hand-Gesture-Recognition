"""Fit the seek and brightness extension on reviewed participant captures."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from backend.config import PROJECT_ROOT
from backend.extra_gestures import (
    MODEL_FILE, REFINED_POSE_CLASSES, ExtraPoseClassifier, PoseHead,
    participant_shape_candidates, pose_features,
)
from scripts.collect_extra_gesture_data import CACHE
from scripts.refine_extra_gestures import samples, training_views
from scripts.train_extra_gestures import augment


LABELS = dict(progress_bar_forward=1, progress_bar_backward=1,
              increase_brightness=2, decrease_brightness=2)


def collect(root, baseline):
    import cv2
    import mediapipe as mp

    groups = defaultdict(list)
    for path in root.glob("participants/*/*/*/*/*.json"):
        if path.parts[-4] not in LABELS:
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("reviewed") and row["label"] == path.parts[-4]:
            groups[row["participant_id"], row["label"], row["session_id"]].append(
                (datetime.fromisoformat(row["created_at_utc"]), path, row))

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(PROJECT_ROOT / "models/hand_landmarker.task")),
        num_hands=2, min_hand_detection_confidence=.55, min_hand_presence_confidence=.55,
    )
    rows, seen = [], set()
    excluded, used = Counter(), Counter()
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        for (person, label, _), frames in sorted(groups.items()):
            last_time = None
            burst = -1
            for time, path, row in sorted(frames):
                if last_time is None or (time - last_time).total_seconds() > .75:
                    burst += 1
                    index = 0
                last_time = time
                index += 1
                if label == "decrease_brightness":
                    split = {"person-007": "val", "person-009": "test"}.get(person, "train")
                else:
                    split = {2: "val", 4: "test"}.get(burst % 5, "train")
                if split == "train" and index % 3 != 2:
                    continue
                image = path.with_suffix(".jpg")
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                if digest != row["image_sha256"]:
                    raise ValueError(f"Image checksum does not match {path.name}")
                if digest in seen:
                    excluded["duplicate"] += 1
                    continue
                seen.add(digest)
                if label == "decrease_brightness" and person in {"person-004", "person-005"} and burst == 0 and index <= 12:
                    excluded["pose_transition"] += 1
                    continue
                points = np.asarray(row.get("landmarks"), dtype=float)
                if (points.shape != (21, 2) or not np.isfinite(points).all()
                        or np.any(points[[4, 8, 12, 16, 20]] < .005)
                        or np.any(points[[4, 8, 12, 16, 20]] > .995)):
                    excluded["missing_or_clipped_landmarks"] += 1
                    continue
                width, height = row["width"], row["height"]
                pose = REFINED_POSE_CLASSES[LABELS[label]]
                if baseline._command(pose, points * [width, height], None) != label:
                    excluded["direction_disagrees_with_label"] += 1
                    continue
                frame = cv2.imread(str(image))
                if frame is None or frame.shape[:2] != (height, width):
                    excluded["unreadable_image"] += 1
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                world = np.full((21, 3), np.nan)
                detected = points.copy()
                if result.hand_landmarks:
                    detections = [np.asarray([(p.x, p.y) for p in hand]) for hand in result.hand_landmarks]
                    distances = [np.linalg.norm((hand - points).mean(axis=0)) for hand in detections]
                    pick = int(np.argmin(distances))
                    projected = detections[pick]
                    if distances[pick] < .11 and baseline._command(pose, projected * [width, height], None) == label:
                        detected = projected
                        world = np.asarray([(p.x, p.y, p.z) for p in result.hand_world_landmarks[pick]])
                rows.append((points, detected, world, width, height, label, person, split, burst))
                used[f"{split}/{label}"] += 1
    if not rows:
        raise ValueError("No usable reviewed captures")
    names = ("points", "detected", "world", "width", "height", "label", "person", "split", "burst")
    return {name: np.asarray(values) for name, values in zip(names, zip(*rows))}, {
        "usable": dict(used), "excluded": dict(excluded),
    }


def pose_claims(head, features):
    classifier = PoseHead(head, REFINED_POSE_CLASSES)
    probabilities = classifier.probabilities(features)
    top = probabilities.argmax(axis=1)
    row = np.arange(len(top))
    column = np.maximum(top - 1, 0)
    score = probabilities[row, top]
    margin = score - np.partition(probabilities, -2, axis=1)[:, -2]
    accepted = (top > 0) & participant_shape_candidates(features)[row, column]
    return np.where(accepted & (score >= classifier.thresholds[column]) & (margin >= .30), top, 0)


def fit(captures, cache):
    rng = np.random.default_rng(20261214)
    public = {split: samples(cache, split) for split in ("train", "val", "test")}
    subjects = {split: set(data[2]) for split, data in public.items()}
    if subjects["train"] & (subjects["val"] | subjects["test"]) or subjects["val"] & subjects["test"]:
        raise ValueError("Public participant splits overlap")
    public_x, public_y, _ = training_views(*public["train"][:2], rng)
    train = captures["split"] == "train"
    sizes = np.stack((captures["width"], captures["height"]), axis=-1)[:, None, :]
    labels = np.asarray([LABELS[label] for label in captures["label"][train]])
    stored = captures["points"][train] * sizes[train]
    detected = captures["detected"][train] * sizes[train]
    world = captures["world"][train]
    has_world = np.isfinite(world).all(axis=(1, 2))
    x = [public_x, pose_features(stored), pose_features(detected), pose_features(world[has_world])]
    y = [public_y, labels, labels, labels[has_world]]
    for _ in range(12):
        projected = augment(stored, labels, rng)
        scale = np.linalg.norm(projected[:, 9] - projected[:, 0], axis=-1)[:, None, None]
        projected += rng.normal(0, .009, size=projected.shape) * scale
        x.append(pose_features(projected))
        y.append(labels)
        metric = world[has_world] * rng.uniform(.9, 1.1, (has_world.sum(), 1, 3))
        x.append(pose_features(metric))
        y.append(labels[has_world])
    features, targets = np.concatenate(x), np.concatenate(y)
    scaler = StandardScaler().fit(features)
    net = MLPClassifier(hidden_layer_sizes=(52,), max_iter=140, batch_size=512,
                        random_state=20261214, n_iter_no_change=12,
                        alpha=.006, learning_rate_init=.0018)
    net.fit(scaler.transform(features), targets)
    hidden = net.coefs_[0] / scaler.scale_[:, None]
    head = {
        "schema_version": 1,
        "pose_classes": list(REFINED_POSE_CLASSES),
        "hidden": hidden.round(10).tolist(),
        "hidden_bias": (net.intercepts_[0] - scaler.mean_ @ hidden).round(10).tolist(),
        "output": net.coefs_[1].round(10).tolist(),
        "output_bias": net.intercepts_[1].round(10).tolist(),
        "thresholds": [.90, .90],
    }
    return head, calibrate(head, public), len(targets)


def calibrate(head, public):
    validation = pose_features(public["val"][0])
    expected, sources = public["val"][1], public["val"][3]
    for column in range(2):
        for threshold in (.90, .94, .97, .99, .995, .999, .9999, .99999, 1.):
            head["thresholds"][column] = threshold
            pred = pose_claims(head, validation)
            wrong = (expected != column + 1) & (pred == column + 1)
            if wrong.sum() <= 2 and not np.any(wrong & (sources == "legacy")):
                break
    metrics = {}
    for split in ("val", "test"):
        points, expected, people, source, _ = public[split]
        pred = pose_claims(head, pose_features(points))
        metrics[split] = {
            "subjects": len(set(people)),
            "legacy_rows": int(np.sum(source == "legacy")),
            "legacy_claims": int(np.sum((source == "legacy") & (pred != 0))),
            "wrong_claims": dict(Counter(source[(expected != pred) & (pred != 0)].tolist())),
        }
    return metrics


def evaluate(captures, model):
    counts = defaultdict(Counter)
    for i, (label, split) in enumerate(zip(captures["label"], captures["split"])):
        if split == "train":
            continue
        shape = (captures["height"][i], captures["width"][i])
        actual, world = captures["detected"][i], captures["world"][i]
        report = counts[f"{split}/{label}"]
        report["samples"] += 1
        for name, points, metric in (("stored", captures["points"][i], None), ("redetected", actual, world)):
            match = model.match(points, shape, metric)
            if match and match.label == label:
                report[name] += 1
            elif match and match.label not in {label, "no_gesture"}:
                report[f"{name}_wrong_command"] += 1
    return {key: dict(value) for key, value in sorted(counts.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-measurements", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((PROJECT_ROOT / "models" / MODEL_FILE).read_text(encoding="utf-8"))
    bundle.pop("participant_refinement", None)
    baseline = ExtraPoseClassifier(bundle)
    measurements = args.output / "measurements.npz"
    audit_path = args.output / "capture_audit.json"
    if args.reuse_measurements:
        with np.load(measurements, allow_pickle=False) as cached:
            captures = {key: cached[key] for key in cached.files}
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        captures, audit = collect(args.collection, baseline)
        np.savez_compressed(measurements, **captures)
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    head, public_metrics, rows = fit(captures, args.cache)
    bundle["participant_refinement"] = head
    model = ExtraPoseClassifier(bundle)
    report = dict(capture_audit=audit, training_feature_rows=rows, thresholds=head["thresholds"],
                  public=public_metrics, participant_baseline=evaluate(captures, baseline),
                  participant_candidate=evaluate(captures, model))
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output / MODEL_FILE).write_text(json.dumps(bundle, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
