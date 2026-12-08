import itertools

import numpy as np


def _level(hier, time, ilvl):
    (key,) = [key for key in hier.time_hier if abs(float(key) - time) < 1e-10]
    return hier.time_hier[key].get(ilvl)


def nbr_levels(hier, time):
    (key,) = [key for key in hier.time_hier if abs(float(key) - time) < 1e-10]
    return len(hier.time_hier[key])


def level_cells(hier, time, ilvl):
    cells = set()
    for patch in _level(hier, time, ilvl).patches:
        lower, upper = patch.box.lower, patch.box.upper
        ranges = [range(lo, up + 1) for lo, up in zip(lower, upper)]
        cells.update(itertools.product(*ranges))
    return cells


def _field_values(patch_data):
    values = {}
    data = np.asarray(patch_data.dataset[:])
    box = patch_data.box
    offset = np.asarray(box.lower) - np.asarray(patch_data.ghosts_nbr)
    ranges = [
        range(lo, up + (2 if centering == "primal" else 1))
        for lo, up, centering in zip(box.lower, box.upper, patch_data.centerings)
    ]
    for index in itertools.product(*ranges):
        values[index] = data[tuple(np.asarray(index) - offset)]
    return values


def _particle_rows(patch_data):
    particles = patch_data.dataset
    n = particles.weights.size
    if n == 0:
        return np.zeros((0, 0))
    return np.column_stack(
        [
            np.asarray(particles.iCells).reshape(n, -1),
            np.asarray(particles.deltas).reshape(n, -1),
            np.asarray(particles.v).reshape(n, -1),
            np.asarray(particles.weights).reshape(n, -1),
        ]
    )


def _sorted_rows(rows, unique):
    rows = [r for r in rows if r.size]
    if not rows:
        return np.zeros((0, 0))
    rows = np.concatenate(rows)
    if unique:
        rows = np.unique(rows, axis=0)
    return rows[np.lexsort(rows.T[::-1])]


def _level_quantities(hier, time, ilvl):
    quantities = {}
    for patch in _level(hier, time, ilvl).patches:
        for name, patch_data in patch.patch_datas.items():
            quantities.setdefault(name, []).append(patch_data)
    return quantities


def _same(a, b, atol):
    if atol == 0:
        return np.array_equal(a, b)
    return np.allclose(a, b, atol=atol, rtol=0)


def assert_levels_equal(this, that, this_time, that_time, atol):
    from pyphare.pharesee.hierarchy.patchdata import ParticleData

    errors = []
    levels = nbr_levels(this, this_time)
    if levels != nbr_levels(that, that_time):
        raise AssertionError(
            f"levels differ: {levels} vs {nbr_levels(that, that_time)}"
        )
    for ilvl in range(levels):
        these = _level_quantities(this, this_time, ilvl)
        those = _level_quantities(that, that_time, ilvl)
        if set(these) != set(those):
            raise AssertionError(f"level {ilvl}: quantities {set(these) ^ set(those)}")
        for name, patch_datas in these.items():
            if isinstance(patch_datas[0], ParticleData):
                unique = "Ghost" in name
                a = _sorted_rows([_particle_rows(pd) for pd in patch_datas], unique)
                b = _sorted_rows([_particle_rows(pd) for pd in those[name]], unique)
                if a.shape != b.shape:
                    errors.append(f"level {ilvl} {name}: {a.shape} vs {b.shape}")
                elif not _same(a, b, atol):
                    errors.append(
                        f"level {ilvl} {name}: max diff {np.max(np.abs(a - b), axis=0)}"
                    )
                continue
            a, b = {}, {}
            for pd in patch_datas:
                a.update(_field_values(pd))
            for pd in those[name]:
                b.update(_field_values(pd))
            if a.keys() != b.keys():
                errors.append(f"level {ilvl} {name}: points differ")
                continue
            keys = sorted(a)
            va = np.array([a[k] for k in keys])
            vb = np.array([b[k] for k in keys])
            if not _same(va, vb, atol):
                errors.append(
                    f"level {ilvl} {name}: max diff {np.nanmax(np.abs(va - vb))}"
                )
    if errors:
        raise AssertionError("\n".join(errors))
