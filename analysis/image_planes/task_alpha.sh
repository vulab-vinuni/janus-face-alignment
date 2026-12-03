#!/bin/bash
# One monolayer (run inside ALPHA/<name>): SCF at +E and -E -> valence density -> planar average. Keeps only avg_*.dat and outputs.
# Environment: MPIRUN, ROOT. Pseudopotentials: $ROOT/pseudo_xamq or $ROOT/pseudo_gen, as written in pseudo.txt
set -o pipefail
PSEUDO=$ROOT/pseudo_$(cat pseudo.txt)
for t in p m; do
  sed -i "s#pseudo_dir = .*#pseudo_dir = '$PSEUDO'#" scf_$t.in
  grep -q "JOB DONE" scf_$t.out 2>/dev/null || $MPIRUN pw.x -nk ${NK:-2} -inp scf_$t.in > scf_$t.out 2> scf_$t.err || exit 1
  grep -q "convergence has been achieved" scf_$t.out || exit 2
  [ -s avg_$t.dat ] || { pp.x < pp_$t.in > pp_$t.out 2>&1 && average.x < avg_$t.in > avg_$t.out 2>&1 && mv avg.dat avg_$t.dat; } || exit 3
done
rm -rf tmp rho_*.dat
touch DONE
