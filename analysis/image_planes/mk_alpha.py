#!/usr/bin/env python3
"""Item 1 (Taiwania): clamped-ion out-of-plane polarizability and face-resolved image planes of the Janus monolayers.
Two SCF runs per monolayer in a uniform field +/-E along z (sawtooth + dipole correction), same pseudopotentials, cutoff and k mesh
as the main data set; the 2D Coulomb cutoff is switched off because it cannot be combined with the sawtooth field.
  python3 mk_alpha.py REPO_DIR  ->  ALPHA/<name>/{scf_p,scf_m}.in pp_*.in avg_*.in meta.txt ; list108.txt list116.txt"""
import sys, os, gzip, numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "janus-face-alignment"
EAMP = 0.001          # Ha a.u. (0.0514 V/A); +/-EAMP -> symmetric difference removes the intrinsic Janus dipole
MASS = dict(S=32.06, Se=78.971, Te=127.6, Al=26.9815, Ga=69.723, In=114.818, Si=28.0855, Ge=72.63, Sn=118.71, Pb=207.2, P=30.97376,
            As=74.9216, Sb=121.76, Bi=208.98, Cl=35.45, I=126.904, O=15.999, Tl=204.38, Hf=178.49, Mo=95.95, W=183.84, Zr=91.224,
            Pd=106.42, Pt=195.08, N=14.007, H=1.008)
def frames(fn):
    L = (gzip.open(fn, "rt") if fn.endswith(".gz") else open(fn)).read().split("\n"); i = 0
    while i < len(L) and L[i].strip():
        n = int(L[i]); h = L[i + 1]; at = L[i + 2:i + 2 + n]; i += 2 + n
        name = h.split("name=")[1].split()[0]; lat = np.array(h.split('Lattice="')[1].split('"')[0].split(), float).reshape(3, 3)
        sym = [a.split()[0] for a in at]; pos = np.array([[float(x) for x in a.split()[1:4]] for a in at]); yield name, lat, sym, pos
def write(d, tag, eamp, sym, pos, cell, pseudo):
    sp = list(dict.fromkeys(sym))
    s = f"""&CONTROL
    calculation = 'scf'
    prefix = '{tag}'
    outdir = './tmp'
    pseudo_dir = '{pseudo}'
    tefield = .true.
    dipfield = .true.
/
&SYSTEM
    ibrav = 0
    nat = {len(sym)}
    ntyp = {len(sp)}
    ecutwfc = 80.0
    occupations = 'smearing'
    smearing = 'gauss'
    degauss = 0.005
    edir = 3
    emaxpos = 0.90
    eopreg = 0.05
    eamp = {eamp:+.6f}
/
&ELECTRONS
    conv_thr = 1.0d-10
    mixing_beta = 0.3
    mixing_mode = 'local-TF'
/
ATOMIC_SPECIES
""" + "\n".join(f"{e} {MASS[e]} {e}.upf" for e in sp) + "\nCELL_PARAMETERS angstrom\n" + \
        "\n".join("  %.10f %.10f %.10f" % tuple(v) for v in cell) + "\nATOMIC_POSITIONS angstrom\n" + \
        "\n".join("%s %.10f %.10f %.10f" % (e, *p) for e, p in zip(sym, pos)) + "\nK_POINTS automatic\n12 12 1 0 0 0\n"
    open(f"{d}/scf_{tag}.in", "w").write(s)
    open(f"{d}/pp_{tag}.in", "w").write(f"&INPUTPP\n  prefix='{tag}'\n  outdir='./tmp'\n  filplot='rho_{tag}.dat'\n  plot_num=0\n/\n")
    open(f"{d}/avg_{tag}.in", "w").write(f"1\nrho_{tag}.dat\n1.D0\n3000\n3\n1.0\n")
def make(name, lat, sym, pos, pseudo, lst):
    c = 30.0; cell = lat.copy(); assert abs(cell[2, 2] - c) < 1e-3, name
    pos = pos.copy(); pos[:, 2] += c / 2 - (pos[:, 2].min() + pos[:, 2].max()) / 2        # slab centred at z = 15 A, sawtooth at 27-28.5 A
    d = f"ALPHA/{name}"; os.makedirs(d, exist_ok=True)
    for tag, e in (("p", EAMP), ("m", -EAMP)): write(d, tag, e, sym, pos, cell, pseudo)
    top, bot = sym[int(np.argmax(pos[:, 2]))], sym[int(np.argmin(pos[:, 2]))]
    open(f"{d}/meta.txt", "w").write(f"name {name}\neamp {EAMP}\narea {abs(np.linalg.det(cell[:2, :2])):.6f}\nc {c}\n"
                                      f"ztop {pos[:, 2].max():.6f}\nzbot {pos[:, 2].min():.6f}\ntop {top}\nbot {bot}\n")
    open(f"{d}/pseudo.txt", "w").write("xamq\n" if pseudo == "PSEUDO_XAMQ" else "gen\n"); lst.append(d)
l108, l116 = [], []
for name, lat, sym, pos in frames(f"{R}/data/monolayers/monolayers108_relaxed.extxyz"): make(name, lat, sym, pos, "PSEUDO_XAMQ", l108)
U = set(pd.read_csv(f"{R}/data/janus1328/Supplementary_Data_2_Janus1328.csv").query("used_in_transfer_test == 1").name)
for name, lat, sym, pos in frames(f"{R}/data/janus1328/janus1328_relaxed_structures.extxyz.gz"):
    if name in U: make(name, lat, sym, pos, "PSEUDO_GEN", l116)
open("list108.txt", "w").write("\n".join(l108) + "\n"); open("list116.txt", "w").write("\n".join(l116) + "\n")
open("list_all.txt", "w").write("\n".join(l108 + l116) + "\n")
print(len(l108), "XAMQ +", len(l116), "transfer-test monolayers")
