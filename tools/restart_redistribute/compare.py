#!/usr/bin/env python3
"""Compare two phareh5 diagnostic folders independently of their domain decomposition.

usage: compare.py REF_DIR CMP_DIR [--levels 0 1] [--verbose]

Fields: each level is reassembled on global AMR indices from the patch domains (ghosts
dropped; primal nodes shared by neighbour patches must agree within a run, any
disagreement is reported as 'shared'). Particles (domain only): all particles of a level
are sorted on (iCell, delta, v, weight) and compared as one array.
Prints per file and level the max |diff| over all times and components, and whether the
data are bitwise identical. levelGhost particles and particle_count are skipped: they
depend on the decomposition by construction.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

SKIP = ("levelGhost", "particle_count")


def assemble_field(level_group, name):
    vals, shared_diff = {}, 0.0
    for pname, patch in level_group.items():
        ds = patch[name]
        g = int(ds.attrs["ghosts"])
        lower = patch.attrs["lower"]
        ncells = patch.attrs["nbrCells"].astype(int)
        data = ds[()]
        primal = np.array(data.shape) - ncells - 2 * g
        inner = data[tuple(slice(g, g + n + p) for n, p in zip(ncells, primal))]
        for idx in np.ndindex(inner.shape):
            key = tuple(int(lower[d]) + idx[d] for d in range(len(idx)))
            v = inner[idx]
            if key in vals:
                shared_diff = max(shared_diff, abs(vals[key] - v))
            else:
                vals[key] = v
    keys = sorted(vals)
    return keys, np.array([vals[k] for k in keys]), shared_diff


def assemble_particles(level_group):
    cols = []
    for patch in level_group.values():
        if "iCell" not in patch or patch["iCell"].shape[0] == 0:
            continue
        cols.append(
            np.hstack(
                [
                    patch["iCell"][()].astype(np.float64),
                    patch["delta"][()],
                    patch["v"][()],
                    patch["weight"][()],
                ]
            )
        )
    if not cols:
        return np.zeros((0, 0))
    arr = np.vstack(cols)
    return arr[np.lexsort(arr.T[::-1])]


def compare_file(ref, cmp, levels, report):
    with h5py.File(ref, "r") as h0, h5py.File(cmp, "r") as h1:
        times0, times1 = list(h0["t"]), list(h1["t"])
        if times0 != times1:
            report.append((ref.name, "-", f"time mismatch {times0} vs {times1}"))
            return
        for ilvl in levels:
            maxdiff, maxrel, bitwise, shared, note = 0.0, 0.0, True, 0.0, ""
            difftimes = set()
            for t in times0:
                key = f"pl{ilvl}"
                if key not in h0["t"][t] or key not in h1["t"][t]:
                    note = "level missing"
                    continue
                g0, g1 = h0["t"][t][key], h1["t"][t][key]
                if "domain" in ref.name:
                    a, b = assemble_particles(g0), assemble_particles(g1)
                    if a.shape != b.shape:
                        bitwise = False
                        note = f"particle count {a.shape[0]} vs {b.shape[0]} at t={t}"
                        continue
                    d = np.abs(a - b)
                    maxdiff = max(maxdiff, float(d.max()) if d.size else 0.0)
                    if a.tobytes() != b.tobytes():
                        bitwise = False
                        difftimes.add(t)
                    continue
                names = list(next(iter(g0.values())).keys())
                for name in names:
                    k0, v0, s0 = assemble_field(g0, name)
                    k1, v1, s1 = assemble_field(g1, name)
                    shared = max(shared, s0, s1)
                    if k0 != k1:
                        bitwise = False
                        note = f"{name}: level coverage differs at t={t}"
                        continue
                    d = np.abs(v0 - v1)
                    maxdiff = max(maxdiff, float(d.max()))
                    scale = float(np.abs(v0).max()) or 1.0
                    maxrel = max(maxrel, float(d.max()) / scale)
                    if v0.tobytes() != v1.tobytes():
                        bitwise = False
                        difftimes.add(t)
            status = "BITWISE" if bitwise and not note else f"max|d|={maxdiff:.3e} rel={maxrel:.3e}"
            if difftimes:
                ts = sorted(float(x) for x in difftimes)
                status += f" in {len(ts)}/{len(times0)} dumps, first t={ts[0]:g}"
            if shared:
                status += f" shared={shared:.1e}"
            report.append((ref.name, ilvl, status + (f" [{note}]" if note else "")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ref")
    p.add_argument("cmp")
    p.add_argument("--levels", type=int, nargs="+", default=[0, 1])
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    report = []
    for ref in sorted(Path(args.ref).glob("*.h5")):
        if any(s in ref.name for s in SKIP):
            continue
        cmp = Path(args.cmp) / ref.name
        if not cmp.exists():
            report.append((ref.name, "-", "missing in cmp"))
            continue
        compare_file(ref, cmp, args.levels, report)

    allbit = all(r[2].startswith("BITWISE") and "[" not in r[2] for r in report)
    print(f"{args.ref}  vs  {args.cmp}:  {'ALL BITWISE' if allbit else 'DIFFERENCES'}")
    for ilvl in args.levels:
        rows = [r for r in report if r[1] == ilvl]
        f = [r for r in rows if "domain" not in r[0]]
        pt = [r for r in rows if "domain" in r[0]]
        def mx(rs):
            vals = [float(r[2].split("max|d|=")[1].split()[0]) for r in rs if "max|d|=" in r[2]]
            return max(vals) if vals else 0.0
        notes = [r[2] for r in rows if "[" in r[2]]
        nb = sum(not r[2].startswith("BITWISE") for r in f)
        print(f"  SUMMARY L{ilvl}: fields max|d|={mx(f):.2e} ({len(f) - nb}/{len(f)} files bitwise)"
              f"  particles(sorted set) {'bitwise' if all(r[2].startswith('BITWISE') for r in pt) else f'max|d|={mx(pt):.2e}'}"
              + (f"  NOTES: {notes}" if notes else ""))
    if args.verbose:
        for name, lvl, status in report:
            print(f"  {name:45s} L{lvl}  {status}")


if __name__ == "__main__":
    main()
