#!/usr/bin/env python3
"""Item 1 analysis. Run where ALPHA/ (with avg_p.dat, avg_m.dat) and the repo are:  python3 ana_alpha.py REPO_DIR
 -> alpha_monolayers.csv : alpha_zz (A^3, clamped ion), alpha/A (A), image-plane position of each face (A, + = outside the outer atom plane)
 -> screening_model.txt  : does a monolayer-only descriptor reproduce the contact-class screening of the 599 interfaces?"""
import sys, os, glob, numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold
R = sys.argv[1] if len(sys.argv) > 1 else "janus-face-alignment"
B = 0.529177210903
rows = []
for d in sorted(glob.glob("ALPHA/*")):
    if not os.path.exists(f"{d}/DONE"): continue
    m = dict(l.split() for l in open(f"{d}/meta.txt")); A = float(m["area"]); E = float(m["eamp"])
    zp, rp = np.loadtxt(f"{d}/avg_p.dat", usecols=(0, 1)).T; zm, rm = np.loadtxt(f"{d}/avg_m.dat", usecols=(0, 1)).T
    z = zp * B; dn = (rp - rm) / 2                                  # e/bohr^3, induced by +E (half of the +E/-E difference)
    zt, zb = float(m["ztop"]), float(m["zbot"]); mid = (zt + zb) / 2; w = (z > zb - 8) & (z < zt + 8)
    dz = (z[1] - z[0]) / B                                          # bohr
    p = -(A / B**2) * np.sum((z[w] / B) * dn[w]) * dz                # e*bohr (electrons carry -e)
    alpha = abs(p / E) * B**3                                        # A^3
    q = np.sum(dn[w]) * dz * A / B**2                                # charge neutrality check
    up, lo = w & (z > mid), w & (z <= mid)
    zi_t = np.sum(z[up] * dn[up]) / np.sum(dn[up]) - zt; zi_b = zb - np.sum(z[lo] * dn[lo]) / np.sum(dn[lo])
    gap = None
    for t in ("p", "m"):
        o = open(f"{d}/scf_{t}.out").read()
        if "highest occupied, lowest unoccupied" in o:
            h, l = map(float, o.split("highest occupied, lowest unoccupied level (ev):")[-1].split()[:2]); gap = l - h
    rows.append(dict(name=m["name"], top=m["top"], bot=m["bot"], area=A, alpha_A3=alpha, alpha_per_area_A=alpha / A,
                     zim_top=zi_t, zim_bot=zi_b, charge_check=q, sign=np.sign(p / E)))
M = pd.DataFrame(rows); M.to_csv("alpha_monolayers.csv", index=False)
print(f"{len(M)} monolayers; |charge check| max {M.charge_check.abs().max():.1e} e; sign of p/E: {M.sign.value_counts().to_dict()}")
print(M.describe().round(3).to_string())

# face-resolved image plane of the 108 X-A-M-Q layers: X = first element of the name (chalcogen), Q = last (pnictogen)
import re
X = M[M.name.isin(pd.read_csv(f"{R}/data/heterostructures/het599_training_set.csv").L1.tolist() +
                  pd.read_csv(f"{R}/data/heterostructures/het599_training_set.csv").L2.tolist())].copy()
el = {n: re.findall(r"[A-Z][a-z]?", n) for n in X.name}
X["zim_X"] = [r.zim_top if r.top == el[r.name][0] else r.zim_bot for r in X.itertuples()]
X["zim_Q"] = [r.zim_top if r.top == el[r.name][3] else r.zim_bot for r in X.itertuples()]
X = X.set_index("name")
print("\nimage plane (A) by face:", X[["zim_X", "zim_Q"]].describe().round(3).to_string())

D = pd.read_csv(f"{R}/data/heterostructures/het599_training_set.csv"); D = D[D.dE.abs() > 0.05].copy()
D = D[D.L1.isin(X.index) & D.L2.isin(X.index)]
D["a1"], D["a2"] = X.loc[D.L1, "alpha_per_area_A"].values, X.loc[D.L2, "alpha_per_area_A"].values
D["z1"] = np.where(D.f1 == "X", X.loc[D.L1, "zim_X"].values, X.loc[D.L1, "zim_Q"].values)
D["z2"] = np.where(D.f2 == "X", X.loc[D.L2, "zim_X"].values, X.loc[D.L2, "zim_Q"].values)
D["deff"] = D.d_int - D.z1 - D.z2; D["zsum"] = D.z1 + D.z2; D["chi"] = (D.a1 + D.a2) / D.deff
D["nQ"] = (D.f1 == "Q").astype(int) + (D.f2 == "Q").astype(int)
y, dE = D.eVh_B.values, D.dE.values
def r2(f): return 1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum()
out = []
def lin(cols, label):
    Xm = np.column_stack([np.ones(len(D))] + [D[c].values for c in cols]) * dE[:, None]; f = np.zeros(len(D))
    for tr, te in GroupKFold(5).split(D, groups=D.pair): f[te] = Xm[te] @ np.linalg.lstsq(Xm[tr], y[tr], rcond=None)[0]
    out.append(f"{label:45s} out-of-fold r2 {r2(f):.3f}")
lin([], "constant S (one value)"); lin(["nQ"], "contact class (number of Q faces)")
lin(["zsum"], "face image planes only (monolayer)"); lin(["a1", "a2"], "alpha/A only (monolayer)")
lin(["zsum", "a1", "a2"], "image planes + alpha/A (monolayer)")
lin(["nQ", "zsum"], "contact class + image planes")
# capacitor model with monolayer-only inputs: 1 - S = 1 / (1 + beta * chi'), chi' with d_int replaced by its class mean
D["dcls"] = D.groupby("contact").d_int.transform("mean"); D["chi_m"] = (D.a1 + D.a2) / (D.dcls - D.z1 - D.z2)
for col, lab in (("chi", "capacitor model (d_int from DFT)"), ("chi_m", "capacitor model (monolayer only)")):
    xx = D[col].values; f = np.zeros(len(D))
    pred = lambda b, i: dE[i] / (1 + np.exp(b[0]) * xx[i])
    for tr, te in GroupKFold(5).split(D, groups=D.pair): f[te] = pred(least_squares(lambda b: pred(b, tr) - y[tr], [0.0]).x, te)
    b = least_squares(lambda b: pred(b, np.arange(len(D))) - y, [0.0]).x
    out.append(f"{lab:45s} out-of-fold r2 {r2(f):.3f}  beta={np.exp(b[0]):.3f}")
    for c in ("XX", "QX", "QQ"):
        g = D.contact == c; S = 1 - (y[g] @ dE[g]) / (dE[g] @ dE[g]); Sm = 1 - (pred(b, np.where(g)[0]) @ dE[g]) / (dE[g] @ dE[g])
        out.append(f"    {c}: S DFT {S:.2f}  model {Sm:.2f}")
open("screening_model.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
D[["id", "contact", "dE", "eVh_B", "d_int", "z1", "z2", "deff", "a1", "a2", "chi"]].to_csv("interfaces_with_alpha.csv", index=False)
