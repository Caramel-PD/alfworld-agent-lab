"""Download only the official ALFWorld text data, not the unused 3D detector.

The three release URLs are those used by ALFWorld 0.4.2's alfworld-download.
Can run on Windows with standard-library Python or inside the Linux container.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile

SOURCES = [
    "https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_json.zip",
    "https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_pddl.zip",
    "https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.getenv("ALFWORLD_DATA", "data"))
    args = parser.parse_args()
    root = Path(args.data_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "downloads"
    cache.mkdir(exist_ok=True)
    for url in SOURCES:
        dest = cache / url.rsplit("/", 1)[1]
        marker = cache / (dest.name + ".extracted")
        if marker.exists():
            print(f"Already extracted: {dest.name}", flush=True)
            continue
        if not dest.exists():
            partial = dest.with_suffix(".partial")
            for attempt in range(3):
                try:
                    print(f"Downloading {url}", flush=True)
                    with urllib.request.urlopen(url, timeout=90) as src, partial.open("wb") as out:
                        total = int(src.headers.get("Content-Length", 0))
                        done = 0
                        last = time.monotonic()
                        while chunk := src.read(1024 * 1024):
                            out.write(chunk)
                            done += len(chunk)
                            if time.monotonic() - last > 15:
                                print(f"  {done / 1e6:.1f} / {total / 1e6:.1f} MB", flush=True)
                                last = time.monotonic()
                    partial.replace(dest)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    print("Download interrupted; retrying.", flush=True)
        print(f"Extracting {dest.name}", flush=True)
        with zipfile.ZipFile(dest) as archive:
            for item in archive.infolist():
                if not (root / item.filename).resolve().is_relative_to(root):
                    raise ValueError(f"Unsafe zip path: {item.filename}")
            archive.extractall(root)
        marker.write_text(url, encoding="utf-8")

    # Logic files are shipped with the official package, not with the zips.
    try:
        from alfworld.info import ALFRED_PDDL_PATH, ALFRED_TWL2_PATH
    except ImportError:
        print("Data downloaded. Container will copy packaged logic files next.", flush=True)
        return
    logic = root / "logic"
    logic.mkdir(exist_ok=True)
    shutil.copyfile(ALFRED_PDDL_PATH, logic / "alfred.pddl")
    shutil.copyfile(ALFRED_TWL2_PATH, logic / "alfred.twl2")
    print("Official text data and logic files are ready.", flush=True)


if __name__ == "__main__":
    main()
