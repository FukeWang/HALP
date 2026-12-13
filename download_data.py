#!/usr/bin/env python3
"""Download the SCD-ML dataset from Zenodo (record 12804622).

The four files have no filename extension and are comma-separated text.
Checksums are verified after download. Total size is about 168 MB.

Usage:
    python download_data.py [--dest data/scd_ml_data]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RECORD = "12804622"
ZENODO_BASE = f"https://zenodo.org/records/{RECORD}/files"

# name -> md5 of the file as distributed by Zenodo
FILES = {
    "satellite_data": "574ce84bad3633458639b72378e4a26c",
    "sequential_data_smj": "3cb27c99f1ee6561edcc218c1d07d28a",
    "sequential_data_svmmj": "29b377a5b58bfbf6f1107aefa6b8a299",
    "sgdp4_celestial_data": "ae9468ee974c7c9a316e14569051f58f",
}


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, dest_dir: Path) -> None:
    dest = dest_dir / name
    expected = FILES[name]
    if dest.exists():
        if md5_of(dest) == expected:
            print(f"  {name}: already present, checksum OK")
            return
        print(f"  {name}: checksum mismatch, re-downloading")

    url = f"{ZENODO_BASE}/{name}?download=1"
    print(f"  {name}: downloading from {url}")
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = 100.0 * done / total
                print(f"\r    {pct:5.1f}%  {done/1e6:6.1f} / {total/1e6:6.1f} MB", end="")
        print()

    got = md5_of(tmp)
    if got != expected:
        tmp.unlink()
        sys.exit(f"  {name}: checksum mismatch after download (got {got}, expected {expected})")
    tmp.rename(dest)
    print(f"  {name}: OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default="data/scd_ml_data",
                    help="destination directory (default: data/scd_ml_data)")
    args = ap.parse_args()

    dest_dir = Path(args.dest).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SCD-ML (Zenodo record {RECORD}) into {dest_dir}")
    for name in FILES:
        download(name, dest_dir)
    print("\nAll four files present and verified.")


if __name__ == "__main__":
    main()
