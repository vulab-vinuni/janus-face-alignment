#!/bin/bash
# One heterostructure (run inside calc/<id>): monolayers L1, L2 and the bilayer at PBE -> HSE06, and for ids in soc16.txt also
# PBE+SOC -> HSE06+SOC. Every step is skipped when its OK file exists, so an interrupted job simply restarts.
# A failed HSE06 step is retried once with SIGMA = 0.05, TIME = 0.2, NELM = 300.  Environment: MPIRUN, ROOT, POT
id=$(basename $PWD); SOC=0; grep -qx $id $ROOT/soc16.txt && SOC=1
# lock: one job per heterostructure (several hse48 jobs may run at the same time)
if ! mkdir LOCK 2>/dev/null; then j=$(cat LOCK/job 2>/dev/null)
  if [ "$j" != "$SLURM_JOB_ID" ]; then alive=1; command -v squeue >/dev/null && [ -n "$j" ] && alive=$(squeue -h -j $j 2>/dev/null | wc -l)
    [ "$alive" -gt 0 ] && { echo "locked by job $j"; exit 0; }; fi; fi
echo $SLURM_JOB_ID > LOCK/job; trap "rm -rf $PWD/LOCK" EXIT
potcar() {   # POSCAR in $1 -> POTCAR, nbands.txt
  : > $1/POTCAR; for el in $(sed -n 6p $1/POSCAR); do lab=$(awk -v e=$el '$1==e{print $2}' $ROOT/inp/potcar_map.txt)
    [ -z "$lab" ] && { echo "no POTCAR for $el"; return 1; }; cat $POT/$lab/POTCAR >> $1/POTCAR; done
  nel=$(awk '/ZVAL/{s+=$6} END{print int(s+0.5)}' $1/POTCAR); echo $nel $(( (nel + 1) / 2 + 24 )) > $1/nbands.txt; }
step() {     # $1 system dir, $2 step, $3 template, $4 binary, $5 WAVECAR source step, $6 nbands factor, $7 retry flag
  local s=$1 st=$2 nb=$(( $(awk '{print $2}' $1/nbands.txt) * $6 )) nat=$(sed -n 7p $1/POSCAR | awk '{for(i=1;i<=NF;i++)n+=$i; print n}')
  [ -f $s/$st/OK ] && return 0; mkdir -p $s/$st; cp $s/POSCAR $s/POTCAR $ROOT/inp/KPOINTS $s/$st/
  local sig=0.01 tim=0.4 nel=150; [ -n "$7" ] && { sig=0.05; tim=0.2; nel=300; }
  sed -e "s/__NB__/$nb/" -e "s/__MAG__/$((3 * nat))*0/" -e "s/__SIG__/$sig/" -e "s/__TIME__/$tim/" -e "s/__NELM__/$nel/" $ROOT/inp/$3 > $s/$st/INCAR
  [ -n "$5" ] && cp $s/$5/WAVECAR $s/$st/ 2>/dev/null
  ( cd $s/$st; t0=$(date +%s); $MPIRUN $4 > stdout.txt 2>&1
    ne=$(grep -c ':' OSZICAR); nl=$(grep -o 'NELM *= *[0-9]*' INCAR | grep -o '[0-9]*$')
    grep -q "F=" OSZICAR && [ $ne -lt $nl ] && { touch OK; r=OK; } || r=FAIL
    echo "$id $s $st $r $(( $(date +%s) - t0 ))s nscf=$ne" >> $ROOT/hse48_time.txt; rm -f CHG CHGCAR; [ $r = OK ] )
}
level() {    # $1 system dir: PBE->HSE06 (+SOC)
  local s=$1
  step $s 1_pbe INCAR.pbe vasp_std "" 1 || return 1
  step $s 2_hse INCAR.hse vasp_std 1_pbe 1 || { rm -rf $s/2_hse; step $s 2_hse INCAR.hse vasp_std 1_pbe 1 retry; } || return 2
  [ $SOC = 1 ] || return 0
  step $s 3_pbesoc INCAR.pbesoc vasp_ncl "" 2 || return 3
  step $s 4_hsesoc INCAR.hsesoc vasp_ncl 3_pbesoc 2 || { rm -rf $s/4_hsesoc; step $s 4_hsesoc INCAR.hsesoc vasp_ncl 3_pbesoc 2 retry; } || return 4
}
for s in L1 L2 .; do potcar $s || exit 9; done
rc=0; for s in L1 L2 .; do level $s || rc=$?; done
[ $rc = 0 ] && { find . -name WAVECAR -delete; touch DONE; }
exit $rc
