#!/usr/bin/env python3
"""Print, per proc file of a PHARE/SAMRAI restart, the patches and cells it holds per level.

usage: inspect_restart.py TIME_DIR [TIME_DIR ...]
"""

import sys
from pathlib import Path

import h5py
import numpy as np


def summarize(time_dir):
    nodes = next((Path(time_dir) / "restore.000000").glob("nodes.*"))
    print(f"{nodes}")
    for proc in sorted(nodes.glob("proc.*")):
        with h5py.File(proc, "r") as f:
            hier = f["PHARE_hierarchy"]
            parts = []
            for lk in sorted(k for k in hier if k.startswith("level_")):
                lvl = hier[lk]
                patches = [k for k in lvl if "-patch_" in k]
                owners = {int(lvl[p]["d_patch_owner"][()][0]) for p in patches}
                cells = 0
                for p in patches:
                    box = lvl[p]["d_box"][()]
                    dim = int(box[0]["dim"]); lo, hi = box[0]["lo"][:dim], box[0]["hi"][:dim]
                    cells += int(np.prod(hi - lo + 1))
                parts.append(
                    f"{lk}: {len(patches):2d} patches {cells:5d} cells owners={sorted(owners)}"
                )
            print(f"  {proc.name}  " + " | ".join(parts) + f"  phare={'phare' in f}")


for d in sys.argv[1:]:
    summarize(d)
