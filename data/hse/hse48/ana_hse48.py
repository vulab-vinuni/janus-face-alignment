#!/usr/bin/env python3
"""Item 2 analysis (run in the hse48 directory on Rudra after run_hse_rudra.sh):  python3 ana_hse48.py
For every heterostructure and level (PBE, HSE06; PBE+SOC, HSE06+SOC for soc16) from the bilayer and its two monolayers cut
from the same geometry:
  layer band edges in the bilayer (PROCAR cumulative-weight rule, as in the QE workflow), alignment type and margin;
  face-resolved midgaps of the monolayers (contact side), dE_m = Em2 - Em1; dipole eVh_B = (dEvac_L1 + dEvac_L2) - dPhi_bi.
Outputs hse48_results.csv and hse48_summary.txt: VASP-PBE vs the QE values of the paper (check), type changes PBE->HSE06(+SOC),
the recorded monolayer-propagated prediction, and the screening factor S per contact class at each level (pair bootstrap CI)."""
import numpy as np, pandas as pd, re, os
def zvals(pot): return [float(x) for x in re.findall(r"ZVAL\s*=\s*([\d.]+)", open(pot).read())]
def procar(fn, nion):
    E, W1, k = [], [], -1
    with open(fn) as f: lines = f.readlines()
    i = 0
    while i < len(lines):
        l = lines[i]
        if l.lstrip().startswith("k-point") and "weight" in l: E.append([]); W1.append([]); k += 1
        elif l.lstrip().startswith("band") and "energy" in l:
            e = float(re.search(r"energy\s+(-?[\d.]+)", l).group(1)); j = i + 1
            while not lines[j].lstrip().startswith("ion"): j += 1
            tot = np.array([float(lines[j + 1 + a].split()[-1]) for a in range(nion)])
            E[k].append(e); W1[k].append(tot[:4].sum() / tot.sum() if tot.sum() > 0 else 0.5); i = j + nion
        i += 1
    return np.array(E), np.array(W1)
def vac(fn):
    with open(fn) as f: L = f.readlines()
    sc = float(L[1]); cell = np.array([[float(x) for x in L[k].split()] for k in (2, 3, 4)]) * sc
    nat = sum(int(x) for x in L[6].split()); z = np.array([float(L[8 + a].split()[2]) for a in range(nat)])
    cart = L[7].strip()[0] in "cCkK"; z = z if cart else z * cell[2, 2]
    i = 8 + nat + 1; nx, ny, nz = [int(x) for x in L[i].split()]; vals = []
    for l in L[i + 1:]:
        vals += [float(x) for x in l.split()]
        if len(vals) >= nx * ny * nz: break
    v = np.array(vals[:nx * ny * nz]).reshape(nz, ny, nx).mean(axis=(1, 2)); zg = np.arange(nz) / nz * cell[2, 2]
    bot = (zg > z.min() - 7) & (zg < z.min() - 4); top = (zg > z.max() + 4) & (zg < z.max() + 7)
    return np.median(v[bot]), np.median(v[top])
def edges(d, nion, nv, spin):
    E, W1 = procar(f"{d}/PROCAR", nion); vb, vt = vac(f"{d}/LOCPOT"); ref = (vb + vt) / 2; r = {}
    for L, W in ((1, W1), (2, 1 - W1)):
        V, C = -1e9, 1e9
        for k in range(len(E)):
            o = np.argsort(E[k]); cw = np.cumsum(W[k][o]) * spin; e = E[k][o]   # cumulative electrons of layer L (spin = electrons per band)
            V = max(V, e[np.argmax(cw >= nv[L - 1] - spin / 2)]); C = min(C, e[np.argmax(cw >= nv[L - 1] + spin / 2)])
        r[f"VBM{L}"], r[f"CBM{L}"] = V - ref, C - ref
    r["dPhi_bi"] = vt - vb; return r
def typ(v1, c1, v2, c2):
    t = "III" if min(c1, c2) < max(v1, v2) else ("I" if (v2 >= v1 and c2 <= c1) or (v1 >= v2 and c1 <= c2) else "II")
    return t, min(abs(v1 - v2), abs(c1 - c2), abs(min(c1, c2) - max(v1, v2)))

def mono(d, spin):
    """monolayer VBM, CBM (EIGENVAL, NELECT from OUTCAR) and the two vacuum levels (LOCPOT)"""
    nel = float(re.search(r"NELECT\s*=\s*([\d.]+)", open(f"{d}/OUTCAR").read()).group(1)); nocc = int(round(nel / spin))
    L = open(f"{d}/EIGENVAL").read().split("\n"); nk, nb = int(L[5].split()[1]), int(L[5].split()[2]); E = []; i = 7
    for k in range(nk):
        E.append([float(L[i + 1 + b].split()[1]) for b in range(nb)]); i += nb + 2
    E = np.array(E); vb, vt = vac(f"{d}/LOCPOT")
    return E[:, nocc - 1].max(), E[:, nocc].min(), vb, vt
LV = {"pbe": ("1_pbe", 2.0), "hse": ("2_hse", 2.0), "pbesoc": ("3_pbesoc", 1.0), "hsesoc": ("4_hsesoc", 1.0)}
sel = pd.read_csv("selection_hse48.csv").set_index("id"); rows = []
for hid in sel.index:
    d = f"calc/{hid}"; l1, l2, f1, f2 = open(f"{d}/layers.txt").read().split(); z = zvals(f"{d}/POTCAR"); nv = [sum(z[:4]), sum(z[4:])]
    r = dict(id=hid, contact=sel.loc[hid, "contact"], why=sel.loc[hid, "why"])
    for lv, (st, spin) in LV.items():
        if not all(os.path.exists(f"{s}/{st}/OK") for s in (d, f"{d}/L1", f"{d}/L2")): continue
        B = edges(f"{d}/{st}", 8, nv, spin)
        v1, c1, b1, t1 = mono(f"{d}/L1/{st}", spin); v2, c2, b2, t2 = mono(f"{d}/L2/{st}", spin)
        Em1 = (v1 + c1) / 2 - t1; Em2 = (v2 + c2) / 2 - b2                 # contact faces: top of layer 1, bottom of layer 2
        r[f"dE_{lv}"] = Em2 - Em1; r[f"eVh_{lv}"] = (t1 - b1) + (t2 - b2) - B["dPhi_bi"]
        r[f"Eg1_{lv}"], r[f"Eg2_{lv}"] = c1 - v1, c2 - v2
        r[f"type_{lv}"], r[f"m_{lv}"] = typ(B["VBM1"], B["CBM1"], B["VBM2"], B["CBM2"])
    rows.append(r)
X = pd.DataFrame(rows).set_index("id"); X.to_csv("hse48_results.csv")
out = []; P = lambda s: out.append(s)
if "dE_pbe" in X:
    g = X.dE_pbe.notna(); P(f"VASP-PBE vs QE (paper): dE r={np.corrcoef(X.dE_pbe[g], sel.dE[g.index[g]])[0,1]:.3f} "
      f"MAE {np.abs(X.dE_pbe[g] - sel.dE[g.index[g]]).mean():.3f} eV; eVh r={np.corrcoef(X.eVh_pbe[g], sel.eVh_B[g.index[g]])[0,1]:.3f} "
      f"MAE {np.abs(X.eVh_pbe[g] - sel.eVh_B[g.index[g]]).mean():.3f} eV; type agrees {(X.type_pbe[g] == sel.type_dft[g.index[g]]).sum()}/{g.sum()}")
for a, b in (("pbe", "hse"), ("pbesoc", "hsesoc"), ("pbe", "hsesoc")):
    if f"type_{b}" in X:
        g = X[f"type_{a}"].notna() & X[f"type_{b}"].notna(); same = (X[f"type_{a}"][g] == X[f"type_{b}"][g])
        conf = g & (X[f"m_{a}"] > 0.1); P(f"type {a} -> {b}: unchanged {same.sum()}/{g.sum()}; for PBE margin > 0.1 eV "
          f"{(X[f'type_{a}'][conf] == X[f'type_{b}'][conf]).sum()}/{conf.sum()}")
if "type_hse" in X:
    g = X.type_hse.notna(); P(f"monolayer-propagated HSE06 prediction (recorded before the runs) correct: "
      f"{(sel.type_hse_mono_pred[g.index[g]] == X.type_hse[g]).sum()}/{g.sum()}")
# face switching at HSE06: Fig. 2a pair
f2 = X[X.why == "Fig2a"]; P("Fig. 2a contacts: " + "; ".join(f"{i} {r.contact} " + " ".join(f"{lv}:{r.get('type_' + lv)}" for lv in LV) for i, r in f2.iterrows()))
rng = np.random.default_rng(0); pair = sel.L1.where(sel.L1 < sel.L2, sel.L2) + "|" + sel.L1.where(sel.L1 >= sel.L2, sel.L2)
P("\nscreening factor S = 1 - sum(dE*eVh)/sum(dE^2) per contact class (95% CI, pair bootstrap):")
for lv in LV:
    if f"dE_{lv}" not in X: continue
    s = f"  {lv:7s}"
    for c in ("XX", "QX", "QQ"):
        G = X[(X.contact == c) & X[f"dE_{lv}"].notna()]
        if len(G) < 3: s += f"  {c}: n={len(G)}"; continue
        S0 = 1 - (G[f"dE_{lv}"] @ G[f"eVh_{lv}"]) / (G[f"dE_{lv}"] @ G[f"dE_{lv}"]); bs = []; pp = pair[G.index].values; up = np.unique(pp)
        for _ in range(2000):
            idx = np.concatenate([np.where(pp == q)[0] for q in rng.choice(up, len(up))]); H = G.iloc[idx]
            bs.append(1 - (H[f"dE_{lv}"] @ H[f"eVh_{lv}"]) / (H[f"dE_{lv}"] @ H[f"dE_{lv}"]))
        s += f"  {c}: {S0:.2f} ({np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}) n={len(G)}"
    P(s)
open("hse48_summary.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
