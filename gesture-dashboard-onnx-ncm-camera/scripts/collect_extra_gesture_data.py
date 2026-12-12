"""Cache labeled landmark samples from HaGRIDv2's official subject splits."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np

from scripts.collect_stop_inverted_data import HAGRID_URL, RangeArchive


POSES = ("three_gun", "three", "call", "three3")
NEARBY_POSES = ("three2", "four", "two_up", "two_up_inverted")
CACHE = Path(".runtime/extra-gestures/annotations")


def read_sample(archive: RangeArchive, member: zipfile.ZipInfo, budget: int) -> bytes:
    """Read a bounded compressed prefix. Complete members also get a CRC check."""
    def fetch(start: int, count: int) -> bytes:
        with archive._request(f"bytes={start}-{start + count - 1}") as response:
            data = response.read()
        if len(data) != count:
            raise ValueError(f"Incomplete response for {member.filename}")
        return data

    start = member.header_offset
    total = 30 + min(member.compress_size, budget) + 4096
    first = b"".join(fetch(start + offset, min(1_600_000, total - offset))
                     for offset in range(0, total, 1_600_000))
    name_length, extra_length = struct.unpack_from("<HH", first, 26)
    offset = 30 + name_length + extra_length
    if offset > 4096:
        raise ValueError(f"Unexpected ZIP header length in {member.filename}")
    compressed = first[offset:offset + min(member.compress_size, budget)]
    payload = zlib.decompressobj(-15).decompress(compressed)
    if len(compressed) == member.compress_size and zlib.crc32(payload) != member.CRC:
        raise ValueError(f"CRC mismatch for {member.filename}")
    return payload


def records(payload: bytes):
    # A truncated compressed prefix always ends with a partial JSON entry.
    # Parse only complete image records, skipping metadata unrelated to poses.
    text = payload.decode("utf-8", errors="ignore")
    whitespace = json.decoder.WHITESPACE.match
    pos = whitespace(text, 0).end()
    if text[pos] != "{":
        raise ValueError("Expected an object of image annotations")
    decoder = json.JSONDecoder()
    while True:
        pos = whitespace(text, pos + 1).end()
        if pos >= len(text) or text[pos] == "}":
            break
        try:
            key, pos = decoder.raw_decode(text, pos)
            separator = whitespace(text, pos).end()
            row, pos = decoder.raw_decode(text, whitespace(text, separator + 1).end())
        except json.JSONDecodeError:
            break
        yield key, row
        pos = whitespace(text, pos).end()
        if pos >= len(text) or text[pos] != ",":
            break


def cache_samples(directory: Path, names: tuple[str, ...]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    archive = RangeArchive(HAGRID_URL)
    def needs_sample(split, label):
        path = directory / f"{split}_{label}.npz"
        if not path.is_file():
            return True
        with np.load(path, allow_pickle=False) as cached:
            try:
                cached["groups"]
            except (KeyError, ValueError):
                return True
            return ("annotation_prefix" not in cached
                    or (label == "call" and split != "train" and "labeled_ids" not in cached))

    with zipfile.ZipFile(archive) as index:
        jobs = [(split, label, index.getinfo(f"annotations/{split}/{label}.json"))
                for split in ("val", "test", "train") for label in names
                if needs_sample(split, label)]

    def collect(job):
        split, label, member = job
        for attempt in range(3):
            try:
                budget = member.compress_size if label == "call" and split != "train" else 2_400_000
                payload = read_sample(archive, member, budget)
                break
            except (OSError, ValueError, http.client.HTTPException):
                if attempt == 2:
                    raise

        points, groups, ids, per_person = [], [], [], {}
        annotations = sorted(records(payload), key=lambda item: hashlib.sha256(item[0].encode()).digest())
        extra = {}
        if label == "call" and split != "train":
            # Some older caches store Call among neutral hands without a
            # source class. Identify those examples from the official labels.
            extra["labeled_ids"] = np.asarray([
                f"{key}:{hand}" for key, row in annotations
                for hand, name in enumerate(row["labels"]) if name == "call"
            ])
        for key, row in annotations:
            user_id = row.get("user_id")
            if not isinstance(user_id, (str, int)) or not str(user_id):
                continue
            group = str(user_id)
            if per_person.get(group, 0) >= 5:
                continue
            for hand, (target, landmarks) in enumerate(zip(row["labels"], row.get("hand_landmarks", []))):
                if target != label or landmarks is None:
                    continue
                array = np.asarray(landmarks, dtype=np.float32)
                if (array.shape != (21, 2) or not np.isfinite(array).all()
                        or np.linalg.norm(array[9] - array[0]) <= .01):
                    continue
                points.append(array)
                groups.append(group)
                ids.append(f"{key}:{hand}")
                per_person[group] = per_person.get(group, 0) + 1
                break
            if len(points) >= (3600 if split == "train" else 1000):
                break
        if not points:
            raise ValueError(f"No labeled landmarks in {member.filename}")
        destination = directory / f"{split}_{label}.npz"
        np.savez_compressed(destination, landmarks=points, groups=groups, ids=ids,
                            member_sha256=hashlib.sha256(payload).hexdigest(),
                            annotation_prefix=len(payload) < member.file_size, **extra)
        print(f"{split}/{label}: {len(points)} hands from {len(per_person)} people", flush=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(collect, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    args = parser.parse_args()
    cache_samples(args.output, (*POSES, *NEARBY_POSES))
