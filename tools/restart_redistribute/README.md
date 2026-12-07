# Restarting on a different MPI rank count with SAMRAI's restart-redistribute

Experiment of 2026-12-07 on upstream master 070b24481. These scripts convert a PHARE restart
written on N ranks into one for M ranks with SAMRAI's offline `tools/restart` utility, and
compare the restarted run with an uninterrupted one.

The tool does not work on PHARE restarts as-is:

1. it aborts on `/phare/patch/ids` ("The key ids is invalid or not associated with a supported
   datatype"), which has no SAMRAI type attribute;
2. it silently drops the L1 `levelGhostParticles*` / `levelGhostParticlesOld*` arrays of hybrid
   runs: `HDFDatabase::getAllKeys()` on a nested group returns the keys of the first group in
   the file with the same name (an L0 `<pop>##default`). This happens even for N=4 -> M=4.

`redistribute.py` works around both (strip `/phare` in a staging copy, run the tool, copy
`/phare` back, restore the dropped datasets and check every patch against the input).

## Files

- `env.sh`: environment (PHARE env, OpenMPI on PATH, PYTHONPATH on the worktree)
- `redistribute.py IN_TIME_DIR OUT_TIME_DIR M [--np K] [--tool PATH] [--keep-staging]`
- `compare.py REF_DIR CMP_DIR [--levels 0 1] [--verbose]`: decomposition-independent diag diff
- `inspect_restart.py TIME_DIR...`: patches / cells / owners per proc file and level
- `h5treediff.py A B [--max N]`: object-by-object HDF5 diff
- `run.py`: 2D test case (hybrid or MHD, refinement boxes or tagging)

## Build the tool against the installed SAMRAI

```bash
source tools/restart_redistribute/env.sh
S=../SAMRAI/tools/restart
mpicxx -std=c++17 -O2 -g -I$SAMRAI_ROOT/include -I/usr/include/openmpi-x86_64 -I$S \
  $S/main.C $S/RedistributedRestartUtility.C -o /tmp/claude-redistribute/tool/restart-redistribute \
  -L$SAMRAI_ROOT/lib -Wl,-rpath,$SAMRAI_ROOT/lib -lSAMRAI_hier -lSAMRAI_tbox \
  -L/usr/lib64/openmpi/lib -lhdf5
```

## Example

```bash
source tools/restart_redistribute/env.sh
D=tools/restart_redistribute
mpirun -np 4 python $D/run.py --model hybrid --diag runs/ref_n4 --wt $WT
mpirun -np 4 python $D/run.py --model hybrid --diag runs/rst_n4 --save-restart runs/restart_n4 --wt $WT
python $D/redistribute.py runs/restart_n4/00000.01000 runs/restart_m3/00000.01000 3
mpirun -np 3 python $D/run.py --model hybrid --diag runs/rst_m3 --load-restart runs/restart_m3 --wt $WT
python $D/compare.py runs/ref_n4 runs/rst_m3
```

## Results

- hybrid, refinement boxes, M=2/3/6: bitwise at the restart dump, then <= 1.1e-15
  (two uninterrupted N=4 runs already differ by 4.4e-16, M vs N runs by up to 2.4e-15)
- hybrid, tagging, M=2/3/6: <= 2.4e-15, including an L1 regrid after the restart
- MHD, M=2/3/6: bitwise
- patches move as whole files (M=3 -> 8/4/4); with tagging the LoadBalancer rebalances
  L0 at the first step and L1 at its next regrid, with refinement boxes never
