"""Fit the portable HaGRID pose extension while freezing the original models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from backend.config import PROJECT_ROOT
from backend.extra_gestures import ExtraPoseClassifier, MODEL_FILE, POSE_CLASSES, pose_features, shape_candidates
from scripts.collect_extra_gesture_data import CACHE, HAGRID_URL, NEARBY_POSES, POSES, cache_samples


def load_split(cache: Path, split: str):
    points, labels, groups, source, provenance = [], [], [], [], {}
    call_ids: set[str] = set()
    for name in (*POSES, *NEARBY_POSES):
        with np.load(cache / f"{split}_{name}.npz", allow_pickle=False) as data:
            rows = data["landmarks"]
            subjects = data["groups"]
            points.append(rows)
            groups.extend(subjects.tolist())
            labels.extend([POSE_CLASSES.index(name) if name in POSES else 0] * len(rows))
            source.extend([name] * len(rows))
            provenance[name] = {
                "samples": len(rows),
                "participants": len(set(subjects.tolist())),
                "annotation_payload_sha256": data["member_sha256"].item(),
                "annotation_prefix": bool(data["annotation_prefix"].item()),
            }
            if name == "call":
                call_ids.update(data["labeled_ids" if "labeled_ids" in data else "ids"].tolist())
    # Old pointing, peace, fist, thumb, palm, OK and rock rows teach the new
    # classifier to abstain. Call was previously treated as out of vocabulary.
    with np.load(PROJECT_ROOT / f"data/ten_gesture/hagrid_{split}.npz", allow_pickle=False) as legacy:
        keep = ((legacy["variant"] != "source_call")
                & ~np.isin(legacy["source_id"], list(call_ids)))
        rows = legacy["landmarks"][keep]
        points.append(rows)
        labels.extend([0] * len(rows))
        groups.extend(s.removeprefix("hagrid:") for s in legacy["group"][keep].tolist())
        source.extend(["legacy"] * len(rows))
    with np.load(PROJECT_ROOT / f"data/stop_inverted/hagrid_{split}.npz", allow_pickle=False) as dorsal:
        points.append(dorsal["landmarks"])
        labels.extend([0] * len(dorsal["landmarks"]))
        groups.extend(s.removeprefix("hagrid:") for s in dorsal["group"].tolist())
        source.extend(["legacy"] * len(dorsal["landmarks"]))
    return np.concatenate(points), np.asarray(labels), np.asarray(groups), np.asarray(source), provenance


def augment(points: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    variant = points.astype(np.float64).copy()
    # Vary the spacing of the index and ring around the middle finger on Three.
    # Each rotation is around the finger's own knuckle and preserves flexion.
    three = labels == POSE_CLASSES.index("three")
    middle = variant[three, 12] - variant[three, 9]
    for mcp in (5, 13):
        ray = variant[three, mcp + 3] - variant[three, mcp]
        delta = np.arctan2(ray[:, 0] * middle[:, 1] - ray[:, 1] * middle[:, 0],
                           (ray * middle).sum(axis=1))
        angles = np.clip(delta * rng.uniform(-.7, .9, size=len(ray)), -.27, .27)
        cos, sin = np.cos(angles), np.sin(angles)
        rotation = np.stack((cos, -sin, sin, cos), axis=1).reshape(-1, 2, 2)
        origin = variant[three, mcp:mcp + 1]
        variant[three, mcp + 1:mcp + 4] = (
            (variant[three, mcp + 1:mcp + 4] - origin) @ rotation.transpose(0, 2, 1) + origin
        )
    # Mild aspect changes model annotation aspect ratio and camera projection.
    variant -= variant[:, :1].copy()
    variant *= rng.uniform(.80, 1.22, (len(variant), 1, 2))
    return variant


def accepted(features, probabilities, thresholds) -> np.ndarray:
    top = probabilities.argmax(axis=1)
    rows = np.arange(len(top))
    picked = np.maximum(top - 1, 0)
    margin = probabilities[rows, top] - np.partition(probabilities, -2, axis=1)[:, -2]
    keep = ((top > 0) & shape_candidates(features)[rows, picked]
            & (probabilities[rows, top] >= np.asarray(thresholds)[picked]) & (margin >= .30))
    return np.where(keep, top, 0)


def fit(cache: Path) -> tuple[dict, dict]:
    splits = {split: load_split(cache, split) for split in ("train", "val", "test")}
    participants = {split: set(values[2].tolist()) for split, values in splits.items()}
    # Published participant splits must stay independent, even when merging in
    # old project caches assembled at different times.
    if any(participants[a] & participants[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("HaGRID participant overlap across splits")
    points, labels, _, _, _ = splits["train"]
    rng = np.random.default_rng(20261212)
    samples = np.concatenate((pose_features(points), pose_features(augment(points, labels, rng))))
    scaler = StandardScaler().fit(samples)
    net = MLPClassifier(hidden_layer_sizes=(40,), max_iter=165, early_stopping=False,
                        batch_size=384, random_state=20261212, n_iter_no_change=14,
                        alpha=.003, learning_rate_init=.002)
    net.fit(scaler.transform(samples), np.tile(labels, 2))
    hidden = net.coefs_[0] / scaler.scale_[:, None]
    model = {
        "schema_version": 1,
        "pose_classes": list(POSE_CLASSES),
        "hidden": hidden.round(10).tolist(),
        "hidden_bias": (net.intercepts_[0] - scaler.mean_ @ hidden).round(10).tolist(),
        "output": net.coefs_[1].round(10).tolist(),
        "output_bias": net.intercepts_[1].round(10).tolist(),
        "thresholds": [.90] * 4,
    }
    classifier = ExtraPoseClassifier(model)
    val, expected, _, _, _ = splits["val"]
    features = pose_features(val)
    p = classifier.probabilities(features)
    for index in range(1, len(POSE_CLASSES)):
        for threshold in (.90, .92, .94, .96, .98, .99, .995, .999):
            model["thresholds"][index - 1] = threshold
            selected = accepted(features, p, model["thresholds"]) == index
            if np.count_nonzero(selected & (expected != index)) <= max(2, int(selected.sum() * .004)):
                break
    classifier = ExtraPoseClassifier(model)
    metrics = {}
    for split in ("val", "test"):
        rows, expected, groups, source, _ = splits[split]
        features = pose_features(rows)
        predicted = accepted(features, classifier.probabilities(features), model["thresholds"])
        metrics[split] = {
            "participants": len(set(groups.tolist())),
            "legacy_rows": int((source == "legacy").sum()),
            "legacy_rows_claimed": int(((source == "legacy") & (predicted != 0)).sum()),
            "poses": {
                name: {
                    "samples": int((expected == index).sum()),
                    "correct": int(((expected == index) & (predicted == index)).sum()),
                    "incorrect_accepts": int(((expected != index) & (predicted == index)).sum()),
                }
                for index, name in enumerate(POSE_CLASSES) if index
            },
        }
    report = {
        "source": "https://github.com/hukenovs/hagrid",
        "archive": HAGRID_URL,
        "terms": "https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf",
        "data": "Official labeled 2-D landmarks with original participant splits. "
                "Angle rules and 3-D landmark use are checked separately.",
        "fit_samples_including_augmentation": len(samples),
        "thresholds": dict(zip(POSES, model["thresholds"])),
        "annotations": {split: values[-1] for split, values in splits.items()},
        "metrics": metrics,
    }
    return model, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--report", type=Path, default=Path(".runtime/extra-gestures/training.json"))
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        cache_samples(args.cache, (*POSES, *NEARBY_POSES))
    model, report = fit(args.cache)
    model["source"] = report["source"]
    model["terms"] = report["terms"]
    payload = (json.dumps(model, separators=(",", ":")) + "\n").encode("utf-8")
    for directory in ("models", "static_gesture_runtime/flutter/assets/models"):
        (PROJECT_ROOT / directory / MODEL_FILE).write_bytes(payload)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
