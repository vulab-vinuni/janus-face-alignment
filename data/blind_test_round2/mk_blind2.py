#!/usr/bin/env python3
"""Blind test round 2: build the 40 pre-registered interfaces exactly as round 1 (het108.py / het108_rot.py conventions):
1x1 cell at the common lattice constant a, layer 1 below with face f1 up, layer 2 above with face f2 down, six stackings
(AA, AB, BA and the 60-degree rotated AAr, ABr, BAr), rigid scan of the plane gap with MACE-MP-0 + D3(BJ), lowest-energy
stacking written as a QE relax.in (PBE+D3(BJ), 2D cutoff, 80 Ry, 12x12) at the MACE gap.
  python3 mk_blind2.py REPO [--check]   (--check: rescan round-1 interfaces and compare with bl_mace.csv)"""
import sys, os, re, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from ase import Atoms
from mace.calculators import mace_mp
R = sys.argv[1]; CHECK = "--check" in sys.argv
C = 35.0; G = np.round(np.arange(1.6, 4.41, 0.2), 2); DCOL = 2.0          # gap grid (A); minima below 2.0 A are collapsed -> discarded
STACK = {"AA": (0, 0, 1), "AB": (1/3, 2/3, 1), "BA": (2/3, 1/3, 1), "AAr": (0, 0, -1), "ABr": (1/3, 2/3, -1), "BAr": (2/3, 1/3, -1)}
MASS = dict(Al=26.9815, Ga=69.723, In=114.818, O=15.999, S=32.06, Se=78.971, Te=127.60, Si=28.0855, Ge=72.630, Sn=118.710, Pb=207.2,
            P=30.97376, As=74.9216, Sb=121.760)
MONO = {}
L = open(f"{R}/data/monolayers/monolayers108_relaxed.extxyz").read().splitlines(); i = 0
while i < len(L) and L[i].strip():
    n = int(L[i]); h = L[i + 1]; name = h.split("name=")[1].split()[0]
    cell = np.array(h.split('Lattice="')[1].split('"')[0].split(), float).reshape(3, 3)
    sym = [l.split()[0] for l in L[i + 2:i + 2 + n]]; pos = np.array([l.split()[1:4] for l in L[i + 2:i + 2 + n]], float)
    frac = np.linalg.solve(cell.T, pos.T).T[:, :2] % 1; MONO[name] = (sym, frac, pos[:, 2]); i += n + 2
el = lambda s: re.findall(r"[A-Z][a-z]?", s)
def layer(name, up):
    """symbols, fractional xy, z (min 0) with face `up` (X or Q) on top; X = first element of the name, Q = last"""
    sym, fr, z = MONO[name]; X, Q = el(name)[0], el(name)[3]; z = z - z.min()
    zX, zQ = z[sym.index(X)], z[sym.index(Q)]
    if (up == "X") != (zX > zQ): z = z.max() - z
    return list(sym), fr.copy(), z
K = mace_mp(model="medium", dispersion=True, damping="bj", dispersion_xc="pbe", default_dtype="float64", device="cpu")
def build(r, st, gap):
    a = r.a; cell = np.array([[a, 0, 0], [-a / 2, a * 3 ** 0.5 / 2, 0], [0, 0, C]])
    s1, f1, z1 = layer(r.L1, r.f1); s2, f2, z2 = layer(r.L2, "Q" if r.f2 == "X" else "X")
    dx, dy, rot = STACK[st]; z0 = 0.5 * C - (z1.max() + gap + z2.max()) / 2
    fr = np.vstack([f1, (rot * f2 + [dx, dy]) % 1]); zz = np.concatenate([z1 + z0, z2 + z0 + z1.max() + gap])
    at = Atoms(s1 + s2, cell=cell, pbc=True); at.set_scaled_positions(np.c_[fr, np.zeros(len(fr))]); at.positions[:, 2] = zz
    return at
def scan(r):
    rows = []
    for st in STACK:
        E = []
        for g in G: at = build(r, st, g); at.calc = K; E.append(at.get_potential_energy())
        E = np.array(E); ok = G >= DCOL - 1e-9; j = int(np.where(ok)[0][np.argmin(E[ok])]); i = int(np.clip(j, 1, len(E) - 2))
        c = np.polyfit(G[i-1:i+2], E[i-1:i+2], 2); g0, e0 = G[j], E[j]
        if c[0] > 0 and G[i-1] <= -c[1] / (2 * c[0]) <= G[i+1] and -c[1] / (2 * c[0]) >= DCOL: g0 = -c[1] / (2 * c[0]); e0 = np.polyval(c, g0)
        rows.append(dict(id=r.id, stack=st, d_mace=g0, E_mace=e0, edge=j in (int(np.where(ok)[0][0]), len(E) - 1)))
    return pd.DataFrame(rows)
def relax_in(fn, at):
    sym = at.get_chemical_symbols(); spec = list(dict.fromkeys(sym))
    open(fn, "w").write(f"""&CONTROL
    calculation = 'relax'
    prefix = 'H'
    outdir = './tmp'
    pseudo_dir = 'PSEUDO_DIR'
    tprnfor = .true.
    forc_conv_thr = 5.0d-4
    etot_conv_thr = 1.0d-5
/
&SYSTEM
    ibrav = 0
    nat = {len(sym)}
    ntyp = {len(spec)}
    ecutwfc = 80.0
    occupations = 'smearing'
    smearing = 'gauss'
    degauss = 0.005
    assume_isolated = '2D'
    vdw_corr = 'dft-d3'
    dftd3_version = 4
/
&ELECTRONS
    conv_thr = 1.0d-8
    mixing_beta = 0.3
    mixing_mode = 'local-TF'
/
&IONS
/
ATOMIC_SPECIES
""" + "\n".join("%s %s %s.upf" % (e, MASS[e], e) for e in spec) + "\nCELL_PARAMETERS angstrom\n"
        + "\n".join("  %.10f %.10f %.10f" % tuple(v) for v in at.cell) + "\nATOMIC_POSITIONS angstrom\n"
        + "\n".join("%s %.10f %.10f %.10f" % (e, *p) for e, p in zip(sym, at.positions)) + "\nK_POINTS automatic\n12 12 1 0 0 0\n")
if CHECK:
    T = pd.read_csv(f"{R}/../blind2src/het_blind/interfaces.csv") if False else None
    ref = pd.read_csv(sys.argv[3]); ifc = pd.read_csv(sys.argv[4]).set_index("id")
    out = []
    for hid in ref.id.unique()[:int(sys.argv[5])]:
        r = ifc.loc[hid]; r = pd.Series(dict(r, id=hid)); S = scan(r); b = S.loc[S.E_mace.idxmin()]
        rr = ref[ref.id == hid]; rb = rr.loc[rr.E_mace.idxmin()]
        out.append(dict(id=hid, stack_ref=rb.stack, d_ref=round(rb.d_mace, 3), stack_new=b.stack, d_new=round(b.d_mace, 3)))
        print(out[-1], flush=True)
    sys.exit()
P = pd.read_csv(f"{R}/data/blind_test_round2/blind2_predictions_FROZEN.csv")
os.makedirs("het_blind2/qe", exist_ok=True); allscan = []; lst = []
for r in P.itertuples():
    S = scan(r); allscan.append(S); b = S.loc[S.E_mace.idxmin()]
    d = f"het_blind2/qe/{r.id}__{b.stack}"; os.makedirs(d, exist_ok=True); relax_in(f"{d}/relax.in", build(r, b.stack, b.d_mace)); lst.append(d)
    print(r.id, r.contact, b.stack, f"{b.d_mace:.2f}", "EDGE" if b.edge else "", flush=True)
pd.concat(allscan).to_csv("het_blind2/bl2_mace.csv", index=False)
P[["L1", "L2", "f1", "f2", "mismatch", "a", "id"]].to_csv("het_blind2/interfaces.csv", index=False)
open("relax_list.txt", "w").write("\n".join(lst) + "\n"); print(len(lst), "interfaces")
