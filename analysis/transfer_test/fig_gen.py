import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "ytick.minor.visible": True, "savefig.dpi": 300, "legend.frameon": False,
    "axes.labelsize": 10, "axes.labelweight": "bold", "mathtext.fontset": "cm", "mathtext.default": "it"})
R = pd.read_csv("gen_S_final.csv"); D = pd.read_csv("gen_table.csv"); D["metal"] = D[["Eg1m", "Eg2m"]].min(axis=1) <= 0
order = ["BiTeI/Ch-Ch", "BiTeI/Ch-Ha", "BiTeI/Ha-Ha", "MXY/Ch-Ch", "L4/Ch-Ch", "L4/Ch-Pn", "L4/Pn-Pn"]
lab = ["BiTeI Ch–Ch", "BiTeI Ch–Ha", "BiTeI Ha–Ha", "MXY Ch–Ch", "L4 Ch–Ch", "L4 Ch–Pn", "L4 Pn–Pn"]
cno, cpn = "#1f5fa8", "#c8302a"
fig = plt.figure(figsize=(7.2, 4.0)); ax = [fig.add_axes([0.085, 0.25, 0.53, 0.58]), fig.add_axes([0.715, 0.25, 0.27, 0.58])]
a = ax[0]; a.axhspan(0.72, 1.15, xmax=6.95 / 9.2, color=cno, alpha=0.07, lw=0); a.axhspan(0, 0.65, xmax=6.95 / 9.2, color=cpn, alpha=0.07, lw=0)
a.axhline(0.72, xmax=6.95 / 9.2, color=cno, lw=0.8, ls="--"); a.axhline(0.65, xmax=6.95 / 9.2, color=cpn, lw=0.8, ls="--")
for i, c in enumerate(order):
    for dx, st, mf in [(-0.13, "all", True), (0.13, "semiconducting", False)]:
        r = R[(R.set == st) & (R.cls == c)].iloc[0]; col = cpn if "Pn" in c else cno
        a.errorbar(i + dx, r.S, yerr=[[r.S - r.lo], [min(r.hi, 1.12) - r.S]], fmt="o" if mf else "s", ms=5.5, color=col,
                   mfc=col if mf else "white", mew=1.2, capsize=2.5, lw=1.1)
    a.text(i, 0.03, f"n={int(R[(R.set=='all')&(R.cls==c)].n.iloc[0])}", ha="center", fontsize=7.5, color="0.3")
for y, t in [(0.784, "XX"), (0.683, "XQ"), (0.530, "QQ")]:
    a.plot([6.6, 6.95], [y, y], color="0.25", lw=1.8); a.text(7.05, y, f"{t} {y:.2f}", fontsize=7.5, va="center", color="0.25")
a.text(7.6, 1.12, "108 set", fontsize=7.5, ha="center", va="top", color="0.25")
a.axvline(6.45, color="0.6", lw=0.6)
a.set_xticks(range(7)); a.set_xticklabels(lab, fontsize=8, rotation=40, ha="right", rotation_mode="anchor"); a.tick_params(axis="x", which="minor", bottom=False, top=False)
a.set_xlim(-0.5, 8.7); a.set_ylim(0, 1.15); a.set_ylabel("Screening factor $S$")
a.plot([], [], "o", color="0.3", label="all interfaces (pre-registered)"); a.plot([], [], ls="--", color=cno, lw=0.8, label="criterion $S \\geq 0.72$ (no Pn face)")
a.plot([], [], "s", mfc="white", color="0.3", label="semiconducting layers only"); a.plot([], [], ls="--", color=cpn, lw=0.8, label="criterion $S \\leq 0.65$ (Pn–Pn)")
fig.legend(*a.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5, handletextpad=0.3, columnspacing=1.2, handlelength=1.6)
a.text(-0.12, 1.02, "a", transform=a.transAxes, fontweight="bold", fontsize=12, va="bottom")
b = ax[1]; x = np.linspace(-1.4, 1.4, 10)
for k, col, nm in [(False, cno, "no Pn face"), (True, cpn, "Pn face")]:
    g = D[(D.has_Pn_face == k) & ~D.metal & D.eVh_B.notna()]; S = 1 - (g.dE_dft * g.eVh_B).sum() / (g.dE_dft ** 2).sum()
    b.scatter(g.dE_dft, g.eVh_B, s=30, color=col, alpha=0.75, lw=0, label=f"{nm}, $S$ = {S:.2f}"); b.plot(x, (1 - S) * x, color=col, lw=1.2)
g = D[D.metal & D.eVh_B.notna()]
b.scatter(g.dE_dft.clip(-1.4, 1.4), g.eVh_B.clip(-1.4, 1.4), marker="x", s=22, color="0.35", lw=1.0, label="metallic (clipped)")
b.axhline(0, color="#2a8c6e", lw=0.8, ls="--"); b.axvline(0, color="#2a8c6e", lw=0.8, ls="--")
b.set_xlim(-1.5, 1.5); b.set_ylim(-1.5, 1.5); b.set_xlabel(r"$\Delta E_\mathrm{m}$ (eV)"); b.set_ylabel(r"$eV_\mathrm{h}$ (eV)")
b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=0.2, fontsize=7.3, handletextpad=0.1, borderaxespad=0.15, labelspacing=0.25, handlelength=1.0)
b.text(-0.3, 1.02, "b", transform=b.transAxes, fontweight="bold", fontsize=12, va="bottom")
plt.savefig("fig_transfer.pdf", bbox_inches="tight", pad_inches=0.03); plt.savefig("fig_transfer.png", dpi=200)
