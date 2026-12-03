#!/usr/bin/env python3
"""Item 2 (PARAM Rudra): direct PBE / HSE06 (48 heterostructures) and PBE+SOC / HSE06+SOC (16 of them), each with its two
monolayers cut from the same relaxed bilayer (same strain, same cell), so that dE_m, the dipole eVh and S follow at every level
without monolayer interpolation.  python3 mk_hse48.py REPO_DIR  -> calc/<id>/{POSCAR,L1/POSCAR,L2/POSCAR,layers.txt}, list48.txt,
soc16.txt, selection_hse48.csv (+ monolayer-propagated HSE06 types recorded before the runs) and its SHA-256."""
import sys, os, re, hashlib, numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "janus-face-alignment"; rng = np.random.default_rng(20261203)
D = pd.read_csv(f"{R}/data/heterostructures/het599_training_set.csv")
D["margin"] = np.minimum.reduce([(D.VBM2 - D.VBM1).abs(), (D.CBM2 - D.CBM1).abs(),
                                 (np.minimum(D.CBM1, D.CBM2) - np.maximum(D.VBM1, D.VBM2)).abs()])
D["mbin"] = pd.cut(D.margin, [-1, 0.1, 0.3, 99], labels=["<=0.1", "0.1-0.3", ">0.3"]); D["regime"] = np.where(D.p_local >= .3, "loc", "hyb")
FIX = {"H15456": "Fig2a", "H15457": "Fig2a", "H15458": "Fig2a", "H15459": "Fig2a",
       "H03752": "het6", "H10072": "het6", "H00877": "het6", "H03913": "het6", "H00855": "het6", "H23023": "het6"}
sel = list(FIX); used = set(D[D.id.isin(sel)].pair)
for (c, mb, rg), G in D[~D.id.isin(sel)].groupby(["contact", "mbin", "regime"], observed=True):   # 18 strata, 2 each
    G = G[~G.pair.isin(used)].sample(frac=1, random_state=int(rng.integers(1e9)))
    G = G.iloc[np.argsort(-G.dE.abs().values, kind="stable")[:max(4, len(G) // 2)]].sample(frac=1, random_state=1)  # favour leverage in dE
    for hid, p in zip(G.id[:2], G.pair[:2]): sel.append(hid); used.add(p)
for c in ("XX", "QX", "QQ"):                                     # top up each contact class to 16 (QQ strata are thinner)
    G = D[(D.contact == c) & ~D.id.isin(sel) & ~D.pair.isin(used)].sample(frac=1, random_state=int(rng.integers(1e9)))
    G = G.iloc[np.argsort(-G.dE.abs().values, kind="stable")]
    for hid, p in zip(G.id, G.pair):
        if sum(D.set_index("id").loc[sel].contact == c) >= 16: break
        if p not in used: sel.append(hid); used.add(p)
S = D.set_index("id").loc[sel].reset_index(); S["why"] = [FIX.get(h, "stratum") for h in S.id]
soc = ["H15456", "H15457", "H15458", "H15459", "H10072", "H00877", "H23023"]
for c in ("XX", "QX", "QQ"):
    G = S[(S.why == "stratum") & (S.contact == c)]; soc += G.sample(3, random_state=7).id.tolist()
# monolayer-propagated HSE06 prediction, written down before any calculation
H = pd.read_csv(f"{R}/data/hse/hse108_vasp.csv").set_index("name")
def typ(v1, c1, v2, c2):
    t = "III" if min(c1, c2) < max(v1, v2) else ("I" if (v2 >= v1 and c2 <= c1) or (v1 >= v2 and c1 <= c2) else "II")
    return t, min(abs(v1 - v2), abs(c1 - c2), abs(min(c1, c2) - max(v1, v2)))
pt = [typ(r.VBM1 + H.loc[r.L1, "dVBM_hse"], r.CBM1 + H.loc[r.L1, "dCBM_hse"], r.VBM2 + H.loc[r.L2, "dVBM_hse"], r.CBM2 + H.loc[r.L2, "dCBM_hse"]) for r in S.itertuples()]
S["type_hse_mono_pred"] = [t for t, m in pt]; S["margin_hse_mono_pred"] = [round(m, 3) for t, m in pt]; S["soc"] = S.id.isin(soc)
cols = ["id", "why", "L1", "f1", "L2", "f2", "contact", "regime", "mbin", "margin", "dE", "eVh_B", "type_dft", "type_hse_mono_pred", "margin_hse_mono_pred", "soc"]
S[cols].to_csv("selection_hse48.csv", index=False, float_format="%.4f")
open("selection_hse48.sha256", "w").write(hashlib.sha256(open("selection_hse48.csv", "rb").read()).hexdigest() + "  selection_hse48.csv\n")
print(S.groupby(["contact", "why"]).size().to_string(), "\nSOC:", len(soc), "\ntypes:", S.type_dft.value_counts().to_dict(),
      "\npredicted HSE06 type differs from PBE in", (S.type_hse_mono_pred != S.type_dft).sum(), "of", len(S))
# structures
src = open(f"{R}/data/heterostructures/het832_relaxed.extxyz").read().split("\n"); i = 0; found = {}
while i < len(src) and src[i].strip():
    n = int(src[i]); h = src[i + 1]; at = src[i + 2:i + 2 + n]; i += 2 + n
    kv = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', h))
    if kv["id"] in sel and kv.get("lowest_stack") == "T": found[kv["id"]] = (kv, at)
assert set(found) == set(sel), set(sel) - set(found)
def poscar(fn, title, L, sp, r):
    with open(fn, "w") as f:
        f.write(title + "\n1.0\n" + "".join(" ".join(f"{x:14.8f}" for x in v) + "\n" for v in L))
        f.write(" ".join(sp) + "\n" + " ".join(["1"] * len(sp)) + "\nCartesian\n" + "".join(" ".join(f"{x:14.8f}" for x in p) + "\n" for p in r))
for hid in sel:
    kv, at = found[hid]; L = np.array(kv["Lattice"].strip('"').split(), float).reshape(3, 3)
    sp = [a.split()[0] for a in at]; r = np.array([[float(x) for x in a.split()[1:4]] for a in at]); o = np.argsort(r[:, 2]); sp = [sp[j] for j in o]; r = r[o]
    r[:, 2] += L[2, 2] / 2 - (r[:, 2].min() + r[:, 2].max()) / 2; d = f"calc/{hid}"
    for sub in ("L1", "L2"): os.makedirs(f"{d}/{sub}", exist_ok=True)
    poscar(f"{d}/POSCAR", f"{hid} {kv['L1']}({kv['f1']})/{kv['L2']}({kv['f2']}) {kv['contact']}", L, sp, r)
    for sub, idx, nm in (("L1", slice(0, 4), kv["L1"]), ("L2", slice(4, 8), kv["L2"])):
        rr = r[idx].copy(); rr[:, 2] += L[2, 2] / 2 - (rr[:, 2].min() + rr[:, 2].max()) / 2; poscar(f"{d}/{sub}/POSCAR", f"{hid} {sub} {nm}", L, sp[idx], rr)
    open(f"{d}/layers.txt", "w").write(f"{kv['L1']} {kv['L2']} {kv['f1']} {kv['f2']}\n")
open("list48.txt", "w").write("\n".join(f"calc/{h}" for h in sel) + "\n"); open("soc16.txt", "w").write("\n".join(soc) + "\n")
print(len(sel), "heterostructures written;", len(soc), "with SOC")
