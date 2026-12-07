#!/usr/bin/env python3
"""Redistribute a PHARE restart written on N ranks to M ranks with SAMRAI's restart-redistribute.

usage: redistribute.py IN_TIME_DIR OUT_TIME_DIR M [--np K] [--tool PATH]

IN_TIME_DIR is one PHARE restart time folder, e.g. <restart dir>/00000.01000, holding
restore.000000/nodes.<N>/proc.<rank>. OUT_TIME_DIR receives restore.000000/nodes.<M>/...

The tool rejects PHARE's /phare group (/phare/patch/ids has no SAMRAI type attribute), so:
  1. copy the input files to a staging folder and delete /phare from the copies,
  2. run restart-redistribute on the staging folder,
  3. copy /phare (datasets + attributes) from input proc.0000000 into every output file.
/phare is rank independent (patch data ids, serialized simulation, time), checked below.

  4. repair + verify: SAMRAI's HDFDatabase::getAllKeys() on a nested database searches the
     whole file for the first group with the same leaf name and returns *its* keys. Every
     patch has a "<pop>##default" group, so all patches get the key list of the first one in
     the file (an L0 patch, without levelGhostParticles*), and the tool silently drops the
     L1 level-ghost particle arrays. Each output patch is matched to its input patch by
     (level, box); objects missing in the output are copied from the input, then every
     input patch tree is checked to be present and equal (NaN-equal) in the output, apart
     from d_patch_owner which the tool rewrites.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

DEFAULT_TOOL = "/tmp/claude-redistribute/tool/restart-redistribute"


def nodes_dir(time_dir):
    restore = Path(time_dir) / "restore.000000"
    nodes = sorted(restore.glob("nodes.*"))
    if len(nodes) != 1:
        sys.exit(f"expected exactly one nodes.* folder in {restore}, found {nodes}")
    return nodes[0]


def check_phare_groups_agree(files):
    with h5py.File(files[0], "r") as f0:
        ref_ids = f0["/phare/patch/ids"][()]
        ref_attrs = dict(f0["/phare"].attrs)
    for path in files[1:]:
        with h5py.File(path, "r") as f:
            if not np.array_equal(np.sort(f["/phare/patch/ids"][()]), np.sort(ref_ids)):
                sys.exit(f"/phare/patch/ids differs in {path}")
            attrs = dict(f["/phare"].attrs)
            if attrs.keys() != ref_attrs.keys() or any(
                attrs[k] != ref_attrs[k] for k in attrs
            ):
                sys.exit(f"/phare attributes differ in {path}")


def patch_index(files):
    index = {}
    for path in files:
        with h5py.File(path, "r") as f:
            hier = f["PHARE_hierarchy"]
            for lk in (k for k in hier if k.startswith("level_")):
                for pk in (k for k in hier[lk] if "-patch_" in k):
                    box = hier[lk][pk]["d_box"][()].tobytes()
                    key = (lk, box)
                    if key in index:
                        sys.exit(f"duplicate patch {lk} {pk} in {path} and {index[key][0]}")
                    index[key] = (path, f"PHARE_hierarchy/{lk}/{pk}")
    return index


def tree(group):
    out = {}
    group.visititems(lambda name, obj: out.__setitem__(name, obj))
    return out


def equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")


def repair_and_verify(in_files, out_files):
    src_index, dst_index = patch_index(in_files), patch_index(out_files)
    if src_index.keys() != dst_index.keys():
        sys.exit(f"patch sets differ: {len(src_index)} input vs {len(dst_index)} output patches")
    copied, checked = 0, 0
    handles = {p: h5py.File(p, "r") for p in in_files}
    try:
        for out_path in out_files:
            with h5py.File(out_path, "r+") as dst:
                for key, (path, gpath) in dst_index.items():
                    if path != out_path:
                        continue
                    src_path, src_gpath = src_index[key]
                    sg, dg = handles[src_path][src_gpath], dst[gpath]
                    st = tree(sg)
                    for name in sorted(st):
                        if name not in dg:
                            parent = name.rsplit("/", 1)[0] if "/" in name else ""
                            target = dg[parent] if parent else dg
                            if isinstance(st[name], h5py.Group):
                                continue
                            sg.copy(st[name], target, name=name.rsplit("/", 1)[-1])
                            copied += 1
                    dt = tree(dg)
                    for name, obj in st.items():
                        if name not in dt or type(obj) is not type(dt[name]):
                            sys.exit(f"{gpath}/{name} missing after repair in {out_path}")
                        if isinstance(obj, h5py.Dataset):
                            if name != "d_patch_owner" and not equal(obj[()], dt[name][()]):
                                sys.exit(f"{gpath}/{name} differs from input in {out_path}")
                            if dict(obj.attrs) != dict(dt[name].attrs):
                                sys.exit(f"{gpath}/{name} attributes differ in {out_path}")
                            checked += 1
                    extra = set(dt) - set(st)
                    if extra:
                        sys.exit(f"{gpath} has objects not in input: {sorted(extra)[:5]}")
    finally:
        for h in handles.values():
            h.close()
    print(f"repair: copied {copied} datasets dropped by the tool; verified {checked} datasets "
          f"in {len(src_index)} patches")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("m", type=int)
    p.add_argument("--np", type=int, default=None)
    p.add_argument("--tool", default=DEFAULT_TOOL)
    p.add_argument("--keep-staging", action="store_true")
    args = p.parse_args()

    in_nodes = nodes_dir(args.input)
    in_files = sorted(in_nodes.glob("proc.*"))
    n = len(in_files)
    k = args.np or min(n, args.m)
    if k > min(n, args.m):
        sys.exit(f"--np must be <= min(N={n}, M={args.m})")

    check_phare_groups_agree(in_files)

    out = Path(args.output)
    if out.exists():
        sys.exit(f"{out} exists")

    staging = Path(tempfile.mkdtemp(prefix="phare-redist-"))
    staged_nodes = staging / "restore.000000" / in_nodes.name
    staged_nodes.mkdir(parents=True)
    for f in in_files:
        dst = staged_nodes / f.name
        shutil.copy2(f, dst)
        with h5py.File(dst, "r+") as h:
            del h["/phare"]

    cmd = ["mpirun", "-np", str(k), args.tool, str(staging), str(out), "0", str(args.m)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    out_files = sorted(nodes_dir(out).glob("proc.*"))
    if len(out_files) != args.m:
        sys.exit(f"expected {args.m} output files, got {len(out_files)}")
    with h5py.File(in_files[0], "r") as src:
        for path in out_files:
            with h5py.File(path, "r+") as dst:
                src.copy(src["/phare"], dst, name="phare")

    repair_and_verify(in_files, out_files)

    if not args.keep_staging:
        shutil.rmtree(staging)
    print(f"wrote {len(out_files)} files to {nodes_dir(out)}")


if __name__ == "__main__":
    main()
