"""Prepare FER-2013 without changing its official splits or source archive."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

from PIL import Image
from configs.config import Config

USAGE = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
LABELS = {0: "angry", 1: "disgust", 2: "fear", 3: "happy", 4: "sad", 5: "surprise", 6: "neutral"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def image_records(source):
    if source.suffix.lower() == ".csv":
        with source.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"emotion", "pixels", "Usage"}.issubset(reader.fieldnames or []):
                raise ValueError("CSV needs emotion, pixels, Usage columns to preserve official splits.")
            for index, row in enumerate(reader):
                emotion = LABELS.get(int(row["emotion"]))
                if emotion is None:
                    continue
                split = USAGE.get(row["Usage"])
                if split is None:
                    raise ValueError(f"Unknown Usage on row {index + 2}")
                values = bytes(int(value) for value in row["pixels"].split())
                if len(values) != 48 * 48:
                    raise ValueError(f"Wrong pixel count on row {index + 2}")
                output = io.BytesIO()
                Image.frombytes("L", (48, 48), values).save(output, format="PNG")
                yield split, emotion, f"fer_{index:07d}.png", output.getvalue()
        return

    def classify(name):
        path = PurePosixPath(name.replace("\\", "/"))
        if ".." in path.parts or path.is_absolute():
            raise ValueError(f"Unsafe archive path: {name}")
        if path.suffix.lower() not in EXTENSIONS or path.parent.name not in Config.CLASS_NAMES:
            return None
        split = USAGE.get(path.name.split("_", 1)[0])
        if split is None:
            raise ValueError(f"Cannot recover official split from {name}. Use original FER filenames or CSV.")
        return split, path.parent.name, path.name

    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file():
                record = classify(path.relative_to(source).as_posix())
                if record:
                    yield (*record, path.read_bytes())
    else:
        with zipfile.ZipFile(source) as archive:
            for entry in sorted(archive.infolist(), key=lambda item: item.filename):
                if entry.is_dir():
                    continue
                record = classify(entry.filename)
                if record:
                    yield (*record, archive.read(entry))


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new --output; existing data is preserved.")
    if source.is_dir() and (output == source or source in output.parents):
        raise ValueError("Output must be outside the source directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, hashes, overlaps, samples = Counter(), {}, [], []
    with tempfile.TemporaryDirectory(prefix="fer_prepare_", dir=output.parent) as temporary:
        staging = Path(temporary) / "processed"
        for split in ("train", "val", "test"):
            for emotion in Config.CLASS_NAMES:
                (staging / split / emotion).mkdir(parents=True)
        for split, emotion, filename, data in image_records(source):
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if image.size != (48, 48):
                    raise ValueError(f"Expected 48x48 image: {filename} ({image.size})")
                digest = hashlib.sha256(image.convert("L").tobytes()).hexdigest()
            relative = Path(split) / emotion / filename
            target = staging / relative
            if target.exists():
                raise ValueError(f"Duplicate destination filename: {relative}")
            target.write_bytes(data)
            if digest in hashes and hashes[digest][0] != split:
                overlaps.append([hashes[digest][1], relative.as_posix()])
            else:
                hashes.setdefault(digest, (split, relative.as_posix()))
            counts[(split, emotion)] += 1
            samples.append({"path": relative.as_posix(), "class": emotion, "split": split})
        for split in ("train", "val", "test"):
            for emotion in Config.CLASS_NAMES:
                if not counts[(split, emotion)]:
                    raise ValueError(f"Empty class: {split}/{emotion}")
        summary = {
            "dataset": "FER-2013", "source": str(source),
            "class_to_idx": {name: i for i, name in enumerate(Config.CLASS_NAMES)},
            "split_policy": USAGE,
            "counts": {split: {name: counts[(split, name)] for name in Config.CLASS_NAMES}
                       for split in ("train", "val", "test")},
            "cross_split_duplicates": overlaps,
        }
        (staging / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with (staging / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "class", "split"])
            writer.writeheader()
            writer.writerows(samples)
        shutil.move(str(staging), str(output))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Config.ROOT / "archive.zip")
    parser.add_argument("--output", type=Path, default=Config.DATA_DIR)
    args = parser.parse_args()
    summary = prepare(args.source, args.output)
    print(json.dumps(summary["counts"], indent=2))
    print(f"Prepared: {args.output}")
    if summary["cross_split_duplicates"]:
        print(f"Warning: {len(summary['cross_split_duplicates'])} duplicates across official splits; see manifest.json. Official splits preserved.")


if __name__ == "__main__":
    main()
