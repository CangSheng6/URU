#!/usr/bin/env python3
"""Prepare the MealRec+H input files used by the BGCN and MultiCBR loaders."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


REVISION = "8bd7d7d7effb505be4a7d2074b28abad802fe0f7"
DATA_URL = f"https://raw.githubusercontent.com/WUT-IDEA/MealRecPlus/{REVISION}/MealRec%2B/MealRec%2BH/"
PUBLIC_FILES = {
    "user_bundle_train.txt": (
        "user_meal_train.txt",
        "1fa4763f443c7e2714dd84efbe4955a109a333c163dbbd15890c6e88cfa22c15",
    ),
    "user_bundle_tune.txt": (
        "user_meal_tune.txt",
        "b340c168ac70bd997cd4fdabdde1f0e336f09130422c34da0f74daf239dfd5f2",
    ),
    "user_bundle_test.txt": (
        "user_meal_test.txt",
        "946070f62fe4c06d19ff45fcecab2b0b755067700ed5c3fc4db437cfafd9e79e",
    ),
    "user_item.txt": (
        "user_course.txt",
        "05433944d431045d0b904a12da87c378e70d4b6c9ddb72d7f6d4bb0a837ccc21",
    ),
    "bundle_item.txt": (
        "meal_course.txt",
        "d629c2a8d5e95a608e0a83ffed046f43eb3487c3c61fa067f8a992d65384a6fe",
    ),
}


def checked_bytes(data, expected, label):
    actual = sha256(data).hexdigest()
    if actual != expected:
        data = data.replace(b"\r\n", b"\n")
        actual = sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{label}: expected SHA-256 {expected}, found {actual}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Local copy of MealRec+/MealRec+H for offline preparation")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "MealRec+H",
        help="Output directory for model inputs",
    )
    args = parser.parse_args()

    files = {}
    for name, (source, digest) in PUBLIC_FILES.items():
        if args.source_dir:
            data = checked_bytes((args.source_dir / source).read_bytes(), digest, source)
        else:
            with urlopen(f"{DATA_URL}{source}", timeout=30) as response:
                data = checked_bytes(response.read(), digest, source)
        files[name] = data
    files["user_bundle_val.txt"] = files["user_bundle_tune.txt"]
    files["MealRec+H_data_size.txt"] = b"1575\t3817\t7280"

    for name, data in files.items():
        path = args.output_dir / name
        if path.exists() and path.read_bytes() != data:
            parser.error(f"{path} contains different data; choose a new output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.output_dir / name).write_bytes(data)

    count = len(files["user_bundle_train.txt"].splitlines())
    print(f"Prepared {args.output_dir} using MealRecPlus ({count} training interactions).")


if __name__ == "__main__":
    main()
