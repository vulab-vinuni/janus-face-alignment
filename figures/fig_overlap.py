# run with: NATURE_PT=11 PYTHONPATH=analysis/nature_style python3 figures/fig_overlap.py .
import pandas as pd, numpy as np, gzip, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; R = sys.argv[1] if len(sys.argv) > 1 else "."
M = pd.read_csv(f"{R}/data/image_planes/alpha_monolayers_faces.csv").set_index("name"); xb = {}
for fn in [f"{R}/data/janus1328/janus1328_relaxed_structures.extxyz.gz", f"{R}/data/monolayers/monolayers108_relaxed.extxyz"]:
    L = (gzip.open(fn, "rt") if fn.endswith("gz") else open(fn)).read().splitlines(); i = 0
    while i < len(L) and L[i].strip():
        n = int(L[i]); nm = L[i + 1].split("name=")[1].split()[0]; z = [float(l.split()[3]) for l in L[i + 2:i + 2 + n]]; xb[nm] = z[0] < z[-1]; i += n + 2
M["zX"] = [r.zim_bot if xb[n] else r.zim_top for n, r in M.iterrows()]; M["zQ"] = [r.zim_top if xb[n] else r.zim_bot for n, r in M.iterrows()]
D = pd.read_csv(f"{R}/data/heterostructures/het599_training_set.csv"); D = D[(D.dE.abs() > 0.05) & D.L1.isin(M.index) & D.L2.isin(M.index)]
z = lambda L, f: np.where(f == "X", M.loc[L, "zX"], M.loc[L, "zQ"])
D["ov"] = z(D.L1, D.f1) + z(D.L2, D.f2) - D.d_int
a, b = np.linalg.lstsq(np.c_[D.dE, D.dE * D.ov], D.eVh_B, rcond=None)[0]
G = pd.read_csv(f"{R}/data/transfer_test/gen_table.csv"); G["ov"] = z(G.L1, G.f1) + z(G.L2, G.f2) - G.d_int
F = pd.read_csv(f"{R}/data/transfer_test/gen_S_final.csv"); F = F[F.set == "semiconducting"].set_index("cls")
rng = np.random.default_rng(0)
def Sci(g, x="dE", y="eVh_B"):
    S = lambda h: 1 - (h[x] @ h[y]) / (h[x] @ h[x]); pp = g.pair.values; up = np.unique(pp)
    bs = [S(g.iloc[np.concatenate([np.where(pp == q)[0] for q in rng.choice(up, len(up))])]) for _ in range(2000)]
    return S(g), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9})
fig, ax = plt.subplots(1, 2, figsize=(164 / 25.4, 98 / 25.4), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.75))
# a: image plane by face element
el = lambda n, k: __import__("re").findall(r"[A-Z][a-z]?", n)[k]
X108 = M.loc[[n for n in M.index if "_" not in n]]
for k, (grp, col, lab) in enumerate([(["S", "Se", "Te"], "#1F4E9C", "chalcogen face (X)"), (["P", "As", "Sb"], "#A61B1B", "pnictogen face (Q)")]):
    for j, e in enumerate(grp):
        v = X108[[el(n, 0 if k == 0 else 3) == e for n in X108.index]]["zX" if k == 0 else "zQ"]
        x = j + 0.18 * (1 if k else -1)
        ax[0].errorbar(x, v.mean(), yerr=v.std(), fmt="o", ms=5.5, color=col, capsize=2, lw=0.8, label=lab if j == 0 else None)
        ax[0].text(x, v.mean() + v.std() + 0.03, e, ha="center", va="bottom", fontsize=9, color=col)
ax[0].set_xticks([0, 1, 2]); ax[0].set_xticklabels(["row 3", "row 4", "row 5"]); ax[0].set_ylabel(r"image plane $z_\mathrm{im}$ (Å)")
ax[0].set_ylim(0.75, 1.92); ax[0].set_xlim(-0.5, 2.5); ax[0].legend(frameon=False, fontsize=9, loc="lower right", handletextpad=0.2, borderaxespad=0.2)
# b: S model vs DFT
pts = []
for c, lab in (("XX", "XX"), ("QX", "XQ"), ("QQ", "QQ")):
    g = D[D.contact == c]; S, lo, hi = Sci(g); Sm = 1 - (g.dE @ (g.dE * (a + b * g.ov))) / (g.dE @ g.dE); pts.append((lab, S, lo, hi, Sm, "108", (g.dE ** 2 @ g.ov) / (g.dE @ g.dE)))
for c in F.index:
    g = G[G.cls == c]; Sm = 1 - (g.dE_dft @ (g.dE_dft * (a + b * g.ov))) / (g.dE_dft @ g.dE_dft)
    pts.append((c.replace("/", " "), F.loc[c, "S"], F.loc[c, "lo"], F.loc[c, "hi"], Sm, "transfer", (g.dE_dft ** 2 @ g.ov) / (g.dE_dft @ g.dE_dft)))
P = pd.DataFrame(pts, columns=["lab", "S", "lo", "hi", "Sm", "set", "ov"]); P.to_csv("overlap_model_points.csv", index=False)
order = [("XX", "X–A–M–Q"), ("XQ", "X–A–M–Q"), ("QQ", "X–A–M–Q"), ("BiTeI Ch-Ch", "BiTeI"), ("BiTeI Ch-Ha", "BiTeI"), ("BiTeI Ha-Ha", "BiTeI"),
         ("L4 Ch-Ch", "L4"), ("L4 Ch-Pn", "L4"), ("L4 Pn-Pn", "L4"), ("MXY Ch-Ch", "MXY")]
P = P.set_index("lab"); ypos = []; y = 0; prev = None
for lab, fam in order:
    if prev is not None and fam != prev: y += 0.7
    ypos.append(y); prev = fam; y += 1
ypos = np.array(ypos); XL = (0.40, 1.02)
FC = {"X–A–M–Q": ("#1F4E9C", "#E6EDF8"), "BiTeI": ("#7B3FA0", "#F1E9F7"), "L4": ("#B8650F", "#FBEFE1"), "MXY": ("#2A8C6E", "#E4F3EC")}
for k, (lab, fam) in enumerate(order):
    r = P.loc[lab]; yy = ypos[k]; col = FC[fam][0]
    lo, hi = max(r.lo, XL[0]), min(r.hi, XL[1])
    ax[1].plot([lo, hi], [yy, yy], c=col, lw=1.0, solid_capstyle="butt")
    if r.hi > XL[1]: ax[1].plot(XL[1], yy, marker=">", ms=3, c=col)
    ax[1].plot(r.S, yy, "o", ms=6, c=col, zorder=3)
    ax[1].plot(r.Sm, yy, "D", ms=5.5, mfc="white", mec="#C0392B", mew=1.0, zorder=4)
    ax[1].text(1.03, yy, f"{r.ov:+.2f}", va="center", ha="left", fontsize=9, transform=ax[1].get_yaxis_transform())
ax[1].text(1.03, -1.05, r"$\overline{\mathrm{ov}}$ (Å)", va="center", ha="left", fontsize=9, transform=ax[1].get_yaxis_transform())
labs = [l.split(" ", 1)[1] if " " in l else l for l, f in order]
ax[1].set_yticks(ypos); ax[1].set_yticklabels(labs); ax[1].invert_yaxis(); ax[1].set_xlim(*XL); ax[1].set_xticks([0.4, 0.6, 0.8, 1.0]); ax[1].set_ylim(ypos[-1] + 0.6, -0.6)
ax[1].tick_params(axis="y", length=0)
for fam in ("X–A–M–Q", "BiTeI", "L4", "MXY"):
    ys = ypos[[f == fam for l, f in order]]
    ax[1].text(-0.36, ys.mean(), fam, transform=ax[1].get_yaxis_transform(), rotation=90, va="center", ha="center", fontsize=9,
               color=FC[fam][0])
    ax[1].axhspan(ys.min() - 0.45, ys.max() + 0.45, color=FC[fam][1], lw=0, zorder=0)
ax[1].set_xlabel(r"screening factor $S$")
ax[1].plot([], [], "o", c="0.3", ms=6, label="DFT (95% CI)"); ax[1].plot([], [], "D", mfc="white", mec="#C0392B", ms=5.5, label=r"model $S=0.66-0.21\,$ov")
ax[1].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2, handletextpad=0.3, columnspacing=1.0)
for k, a_ in enumerate(ax): a_.text(-0.22, 1.02, "ab"[k], transform=a_.transAxes, fontweight="bold", fontsize=11)
fig.savefig("fig_overlap.pdf", bbox_inches="tight"); fig.savefig("fig_overlap.png", dpi=250, bbox_inches="tight")
print(P.round(2).to_string(index=False)); print("a=%.3f b=%.3f"%(a,b))
