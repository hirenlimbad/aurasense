#!/usr/bin/env python3
"""
Pre-download and store all Pyrfume datasets locally into `pyrfume_cache/`
so benchmarks and training scripts never re-fetch CSVs remotely.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pyrfume
from pyrfume import localize_remote_data

CACHE_ROOT = Path(__file__).resolve().parent / "pyrfume_cache"

PYRFUME_FILES = [
    "mayhew_2022/behavior_1.csv",
    "mayhew_2022/molecules.csv",
    "keller_2016/behavior.csv",
    "keller_2016/stimuli.csv",
    "keller_2016/molecules.csv",
    "keller_2016/subjects.csv",
    "leffingwell/behavior.csv",
    "leffingwell/molecules.csv",
    "goodscents/behavior.csv",
    "goodscents/molecules.csv",
    "goodscents/stimuli.csv",
    "snitz_2013/behavior.csv",
    "snitz_2013/molecules.csv",
    "ravia_2020/behavior_2.csv",
    "ravia_2020/molecules.csv",
    "ravia_2020/stimuli.csv",
    "mainland_2015/behavior_2.csv",
    "mainland_2015/molecules.csv",
    "mainland_2015/stimuli.csv",
]


def main() -> None:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    pyrfume.set_data_path(str(CACHE_ROOT))
    print(f"Target Pyrfume cache: {CACHE_ROOT}")

    for rel_path in PYRFUME_FILES:
        dest = CACHE_ROOT / rel_path
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[SKIP] {rel_path} (already cached: {dest.stat().st_size / 1024:.1f} KB)")
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[FETCH] {rel_path} ...")
        remote_file = localize_remote_data(rel_path)
        shutil.copy2(remote_file, dest)
        print(f"[SAVED] {dest} ({dest.stat().st_size / 1024:.1f} KB)")

    print("All Pyrfume datasets are cached locally.")


if __name__ == "__main__":
    main()
