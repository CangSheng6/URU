#!/usr/bin/env python3
"""Fetch the upstream BGCN metrics module and apply its CUDA indexing fix."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


REVISION = "a81cbd803ac64e8afb071150308cb7250219f3a0"
URL = f"https://raw.githubusercontent.com/cjx0525/BGCN/{REVISION}/metric.py"
SOURCE_SHA256 = "6634057b63a10884b6a67d8c0733816874b47660d1453b01e8dfea627dd4c064"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Unmodified upstream metric.py for offline setup")
    args = parser.parse_args()

    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        parser.error("The source does not match the pinned upstream BGCN metric.py")

    old = b"idcg = self.IDCGs[num_pos]"
    if raw.count(old) != 1:
        parser.error("Cannot locate the upstream NDCG indexing expression")
    updated = raw.replace(old, b"idcg = self.IDCGs.to(device)[num_pos]", 1)
    destination = Path(__file__).resolve().parents[1] / "BGCN" / "metric.py"
    if destination.exists() and destination.read_bytes() not in (raw, updated):
        parser.error(f"{destination} differs from both the upstream and fixed versions")
    destination.write_bytes(updated)
    print(f"Prepared {destination}")


if __name__ == "__main__":
    main()
