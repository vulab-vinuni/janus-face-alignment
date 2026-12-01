"""Supplementary figure: flow of the data sets (replaces the former data-flow table)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 6.5, "pdf.fonttype": 42})
INK = "#222222"; GREY = "#6B7280"
C_SCR, C_DFT, C_BL, C_REP = "#2F6DB5", "#3F3F46", "#C2571A", "#6B7280"
FILL = {C_SCR: "#EAF1FA", C_DFT: "#F1F1F3", C_BL: "#FBEDE4", C_REP: "#F5F5F5"}

fig = plt.figure(figsize=(7.2, 3.2))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(8.6, 51.6); ax.axis("off")


def box(x, y, w, h, num, text, col, numsize=9.5, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=FILL[col], ec=col, lw=0.8))
    ax.text(x + 1.4, y + h / 2, num, ha="left", va="center", fontsize=numsize,
            fontweight="bold" if bold else "normal", color=col)
    ax.text(x + 1.4 + 0.95 * len(num.replace(" ", "")) * numsize / 9.5 + 1.6, y + h / 2, text,
            ha="left", va="center", fontsize=6.3, color=INK, linespacing=1.15)
    return (x, y, w, h)


def arrow(p, q, col=GREY, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.7, color=col,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def header(x, text, col):
    ax.text(x, 50.2, text, ha="left", va="center", fontsize=7, fontweight="bold", color=col)

# ---- column A: screening of all interfaces --------------------------------
header(1.5, "All face-resolved interfaces", C_SCR)
W, H, GAP = 27, 5.6, 2.6
ys = [42.5 - i * (H + GAP) for i in range(5)]
A = [box(1.5, ys[0], W, H, "23 112", "interfaces between\nthe 108 monolayers", C_SCR),
     box(1.5, ys[1], W, H, "7 796", "lattice-matched\n(mismatch ≤ 3%)", C_SCR),
     box(1.5, ys[2], W, H, "6 212", "both layers gapped\n(PBE)", C_SCR),
     box(1.5, ys[3], W, H, "1 610", "predicted localized\nband edges", C_SCR),
     box(1.5, ys[4], W, H, "1 105", "confident: also type\nmargin > 0.1 eV", C_SCR)]
for a, b in zip(A[:-1], A[1:]):
    arrow((a[0] + 6, a[1]), (b[0] + 6, b[1] + H))

# ---- column B: DFT set ------------------------------------------------------
BX, BW = 37, 32
header(BX, "Explicit DFT heterostructures", C_DFT)
B1 = box(BX, ys[1], BW, H, "832", "relaxed with DFT: 40 pilot (six stackings)\n+ 792 stratified (MACE-MP-0 stacking)", C_DFT)
B2 = box(BX, ys[2], BW, H, "599", "fitting set: both layers gapped\n161 type I \u00b7 369 type II \u00b7 69 type III", C_DFT)
B3 = box(BX, ys[3], BW, H, "543", "of these, both monolayers\nremain gapped with SOC", C_DFT)
arrow((BX + 6, B1[1]), (BX + 6, B2[1] + H)); arrow((BX + 6, B2[1]), (BX + 6, B3[1] + H))
ax.text(BX, ys[4] + H - 0.4, "Material pairs: 608 (all 832) / 440 (fitting set)\n"
        "90 fitting-set pairs computed in \u2265 2 contacts", ha="left", va="top", fontsize=6.0,
        color=GREY, linespacing=1.35)

# ---- column C: blind test ---------------------------------------------------
CX, CW = 74.5, 24
header(CX, "Blind test", C_BL)
C1 = box(CX, ys[1], CW, H, "60", "interfaces selected,\npredictions recorded", C_BL)
C2 = box(CX, ys[2], CW, H, "59", "completed with DFT", C_BL)
arrow((CX + 6, C1[1]), (CX + 6, C2[1] + H))
ax.text(CX, ys[3] + H - 0.4, "43 material pairs,\nnone shared with the 832", ha="left", va="top",
        fontsize=6.0, color=GREY, linespacing=1.35)

# ---- links between columns --------------------------------------------------
yl = ys[1] + H / 2
arrow((1.5 + W, yl), (BX, yl), C_SCR)
ax.text((1.5 + W + BX) / 2, yl + 0.8, "selected", ha="center", va="bottom", fontsize=5.6, color=C_SCR)
# 7 796 -> blind, routed through the empty top row
yt = ys[0] + H / 2
xs = 1.5 + W - 4
ax.plot([xs, xs], [ys[1] + H, yt], color=C_BL, lw=0.7, ls=(0, (3, 1.5)))
ax.plot([xs, CX + 6], [yt, yt], color=C_BL, lw=0.7, ls=(0, (3, 1.5)))
arrow((CX + 6, yt), (CX + 6, C1[1] + H), C_BL)
ax.text((BX + CX) / 2 + 4, yt + 0.8, "unseen material pairs", ha="center", va="bottom", fontsize=5.6, color=C_BL)
# frozen models: fitting set -> map and -> blind
arrow((BX, ys[2] + 1.2), (1.5 + W, ys[3] + H / 2), C_DFT, ls=(0, (3, 1.5)))
ax.text((1.5 + W + BX) / 2 - 0.4, ys[2] - 0.6, "frozen\nmodels", ha="center", va="bottom",
        fontsize=5.6, color=C_DFT, linespacing=1.1)
yb = ys[2] + H / 2
arrow((BX + BW, yb), (CX, yb), C_DFT, ls=(0, (3, 1.5)))
ax.text((BX + BW + CX) / 2, yb + 0.8, "frozen\nmodels", ha="center", va="bottom", fontsize=5.6,
        color=C_DFT, linespacing=1.1)

# ---- repository ----------------------------------------------------------------
RY, RH = ys[4], H + 0.2 + (ys[3] + H - ys[4] - H) * 0.0
ax.add_patch(FancyBboxPatch((CX, ys[4]), CW, ys[3] - ys[4] + 0.5, boxstyle="round,pad=0,rounding_size=0.9",
                            fc=FILL[C_REP], ec=C_REP, lw=0.6, ls=(0, (2, 1.2))))
ax.text(CX + 1.4, ys[3] - 0.4, "1\u2009099", ha="left", va="top", fontsize=9.5, fontweight="bold", color=C_REP)
ax.text(CX + 9.6, ys[3] - 0.4 - 1.65, "relaxed configurations\nin the repository", ha="left", va="center",
        fontsize=6.0, color=INK, linespacing=1.15)
ax.text(CX + 1.4, ys[4] + 0.9, "832 + 200 extra pilot stackings\n+ 60 blind + 7 not analysed",
        ha="left", va="bottom", fontsize=5.8, color=GREY, linespacing=1.3)

fig.savefig("figS_dataflow.pdf")
