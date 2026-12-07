#!/usr/bin/env python3
"""Diff two HDF5 files object by object: missing paths, dtype/shape, values, attributes.

usage: h5treediff.py A B [--max N]
"""

import sys

import h5py
import numpy as np


def walk(f):
    out = {}

    def visit(name, obj):
        out[name] = obj

    f.visititems(visit)
    out["/"] = f
    return out


def attrs(obj):
    return {k: obj.attrs[k] for k in obj.attrs}


def same(a, b):
    try:
        a, b = np.asarray(a), np.asarray(b)
        return np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
    except Exception:
        return str(a) == str(b)


def main():
    a, b = sys.argv[1], sys.argv[2]
    nmax = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 40
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        ta, tb = walk(fa), walk(fb)
        msgs = []
        for k in sorted(set(ta) - set(tb)):
            msgs.append(f"only in A: {k}")
        for k in sorted(set(tb) - set(ta)):
            msgs.append(f"only in B: {k}")
        for k in sorted(set(ta) & set(tb)):
            oa, ob = ta[k], tb[k]
            if type(oa) is not type(ob):
                msgs.append(f"kind differs: {k}")
                continue
            if isinstance(oa, h5py.Dataset):
                if oa.dtype != ob.dtype or oa.shape != ob.shape:
                    msgs.append(f"dtype/shape {k}: {oa.dtype}{oa.shape} vs {ob.dtype}{ob.shape}")
                elif not same(oa[()], ob[()]):
                    msgs.append(f"values differ: {k}")
            aa, ab = attrs(oa), attrs(ob)
            if aa.keys() != ab.keys():
                msgs.append(f"attr keys {k}: {sorted(aa)} vs {sorted(ab)}")
            else:
                for n in aa:
                    if not same(aa[n], ab[n]):
                        msgs.append(f"attr value {k}@{n}: {aa[n]!r} vs {ab[n]!r}")
        print(f"{len(msgs)} differences")
        for m in msgs[:nmax]:
            print("  " + m)


if __name__ == "__main__":
    main()
