"""Supplementary figure: flow of the data sets (replaces the former data-flow table).

Three lanes in the card style of Fig. 1: (1) screening of all face-resolved interfaces,
(2) explicit DFT heterostructures, (3) blind validation. Thin bars inside the cards show
each count as a fraction of its reference set (linear scale).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "font.size": 6.5})

INK, SUB, LINE = "#1F2937", "#4B5563", "#7A8494"
C1, C2, C3 = "#1F4E9C", "#374151", "#C2571A"          # lanes: screening, DFT, blind
T1, T2, T3 = "#EEF3FB", "#F3F4F6", "#FDF1E8"           # lane tints
TY = {"I": "#7B3FA0", "II": "#12938F", "III": "#A61B1B"}
REP = ["#374151", "#9CA3AF", "#C2571A", "#D1D5DB"]      # repository breakdown

W_FIG, H_FIG = 183.0, 94.0                              # mm
fig = plt.figure(figsize=(W_FIG / 25.4, H_FIG / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_FIG); ax.set_ylim(0, H_FIG); ax.axis("off")

# ---------------- geometry ----------------
LX = [2.0, 64.0, 126.0]; LW = 55.0                       # lane x and width
TOP, BOT = 92.0, 2.0
HDR = 6.2                                                # header strip height
CH = 13.0                                                # card height
ROW = [TOP - HDR - 3.0 - CH - i * (CH + 3.6) for i in range(5)]
BOT = ROW[4] - 2.6   # card bottoms, rows 0-4
PAD = 2.2                                                # card inset inside lane


def lane(i, title, col, tint):
    x = LX[i]
    ax.add_patch(FancyBboxPatch((x, BOT), LW, TOP - BOT, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=tint, ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((x, TOP - HDR), LW, HDR, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=col, ec=col, lw=0.8, zorder=1))
    ax.add_patch(Rectangle((x, TOP - HDR), LW, HDR / 2, fc=col, ec=col, lw=0.8, zorder=1))
    ax.add_patch(Circle((x + 4.2, TOP - HDR / 2), 2.15, fc="white", ec="none", zorder=2))
    ax.text(x + 4.2, TOP - HDR / 2 - 0.05, str(i + 1), ha="center", va="center", fontsize=7,
            fontweight="bold", color=col, zorder=3)
    ax.text(x + 8.0, TOP - HDR / 2, title, ha="left", va="center", fontsize=7, fontweight="bold",
            color="white", zorder=3)


def card(i, r, num, label, col, bar=None, note=None, h=CH, y=None):
    """bar: list of (fraction, colour); drawn as a thin stacked bar under the label."""
    x = LX[i] + PAD; w = LW - 2 * PAD; y = ROW[r] if y is None else y
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="white", ec=col, lw=0.75, zorder=3))
    ty = y + h - 3.9 if bar is not None or note else y + h / 2
    ax.text(x + 2.4, ty, num, ha="left", va="center", fontsize=9.6, fontweight="bold", color=col, zorder=4)
    ax.text(x + 17.0, ty, label, ha="left", va="center", fontsize=6.4, color=INK, linespacing=1.12, zorder=4)
    if bar is not None:
        bx, by, bw, bh = x + 2.4, y + 1.9, w - 4.8, 1.5
        ax.add_patch(Rectangle((bx, by), bw, bh, fc="#E5E7EB", ec="none", zorder=4))
        s = 0.0
        for f, c in bar:
            ax.add_patch(Rectangle((bx + s * bw, by), f * bw, bh, fc=c, ec="none", zorder=5)); s += f
    if note:
        ax.text(x + w - 2.4, y + 4.9, note, ha="right", va="center", fontsize=5.8, color=SUB, zorder=5)
    return x, y, w, h


def vlink(c_from, c_to, col=LINE):
    x = c_from[0] + 8.0
    ax.annotate("", xy=(x, c_to[1] + c_to[3]), xytext=(x, c_from[1]),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.75, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=2)


def hlink(c_from, c_to, label, col, dashed=False, dy=0.0, above=True):
    y = c_from[1] + c_from[3] / 2 + dy
    x0, x1 = c_from[0] + c_from[2], c_to[0]
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=6.5, shrinkA=0, shrinkB=0,
                                linestyle=(0, (3, 1.6)) if dashed else "-"), zorder=6)
    ax.text((x0 + x1) / 2, y + (1.0 if above else -1.0), label, ha="center", va="bottom" if above else "top",
            fontsize=5.7, color=col, fontweight="bold", zorder=6)


# ---------------- lane 1: all interfaces ----------------
lane(0, "All face-resolved interfaces", C1, T1)
N0 = 23112
a0 = card(0, 0, "23 112", "interfaces between\nthe 108 monolayers", C1, bar=[(1.0, C1)], note="100%")
a1 = card(0, 1, "7 796", "lattice-matched\n(mismatch ≤ 3%)", C1, bar=[(7796 / N0, C1)], note="34%")
a2 = card(0, 2, "6 212", "both layers gapped\n(PBE)", C1, bar=[(6212 / N0, C1)], note="27%")
a3 = card(0, 3, "1 610", "predicted localized\nband edges", C1, bar=[(1610 / N0, C1)], note="7.0%")
a4 = card(0, 4, "1 105", "confident: type\nmargin > 0.1 eV", C1, bar=[(1105 / N0, C1)], note="4.8%")
for p, q in [(a0, a1), (a1, a2), (a2, a3), (a3, a4)]:
    vlink(p, q, C1)

# ---------------- lane 2: DFT ----------------
lane(1, "Explicit DFT heterostructures", C2, T2)
b1 = card(1, 1, "832", "relaxed with PBE+D3(BJ)\nin the lowest-energy stacking", C2,
          bar=[(40 / 832, "#9CA3AF"), (792 / 832, C2)], note="40 pilot (6 stackings) + 792 stratified")
b2 = card(1, 2, "599", "fitting set:\nboth layers gapped", C2,
          bar=[(161 / 599, TY["I"]), (369 / 599, TY["II"]), (69 / 599, TY["III"])], note=None)
# type legend under the 599 bar
bx = b2[0] + 2.4; by = b2[1] + 4.9
for lab, n, x in [("I", 161, 0.0), ("II", 369, 15.5), ("III", 69, 32.0)]:
    ax.add_patch(Rectangle((bx + x, by - 0.55), 1.6, 1.1, fc=TY[lab], ec="none", zorder=5))
    ax.text(bx + x + 2.3, by, f"type {lab}: {n}", ha="left", va="center", fontsize=5.8, color=SUB, zorder=5)
b3 = card(1, 3, "543", "both monolayers still\ngapped with SOC", C2, bar=[(543 / 599, C2)], note="91% of 599")
vlink(b1, b2, C2); vlink(b2, b3, C2)
ax.text(LX[1] + PAD + 0.5, ROW[0] + CH - 1.0,
        "stacking pre-selected with MACE-MP-0;\nevery quantity analysed is a DFT result",
        ha="left", va="top", fontsize=5.9, color=SUB, linespacing=1.3, zorder=4)
# material-pair card (row 4)
b4 = card(1, 4, "440", "material pairs in the\nfitting set (608 in all 832)", C2,
          bar=[(90 / 440, C2)], note="90 computed in ≥ 2 contacts")

# ---------------- lane 3: blind ----------------
lane(2, "Blind validation", C3, T3)
c1 = card(2, 2, "60", "interfaces of unseen pairs,\npredictions recorded first", C3)
c2 = card(2, 3, "59", "completed with DFT\n(43 material pairs)", C3)
vlink(c1, c2, C3)
ax.text(LX[2] + PAD + 0.5, ROW[0] + CH - 1.0,
        "predictions and pass criteria fixed\nbefore any DFT calculation",
        ha="left", va="top", fontsize=5.9, color=SUB, linespacing=1.3, zorder=4)
ax.text(LX[2] + PAD + 0.5, ROW[1] + CH - 1.0,
        "drawn from the 7 796 lattice-matched\ninterfaces; no interface and no\nmaterial pair shared with the 832",
        ha="left", va="top", fontsize=5.9, color=SUB, linespacing=1.3, zorder=4)

# repository card with stacked bar
rx, ry, rw, rh = LX[2] + PAD, ROW[4], LW - 2 * PAD, CH
ax.add_patch(FancyBboxPatch((rx, ry), rw, rh, boxstyle="round,pad=0,rounding_size=1.0",
                            fc="white", ec=LINE, lw=0.7, ls=(0, (2.5, 1.4)), zorder=3))
ax.text(rx + 2.4, ry + rh - 3.9, "1 099", ha="left", va="center", fontsize=9.6, fontweight="bold", color=SUB, zorder=4)
ax.text(rx + 17.0, ry + rh - 3.9, "relaxed configurations\nin the repository", ha="left", va="center",
        fontsize=6.4, color=INK, linespacing=1.12, zorder=4)
parts = [(832, "832"), (200, "200"), (60, "60"), (7, "7")]
bx, by, bw, bh = rx + 2.4, ry + 1.9, rw - 4.8, 1.5
s = 0.0
for (n, lab), c in zip(parts, REP):
    ax.add_patch(Rectangle((bx + s * bw, by), n / 1099 * bw, bh, fc=c, ec="white", lw=0.3, zorder=5)); s += n / 1099
for (n, lab), c, name, off in zip(parts, REP, ["main", "pilot", "blind", "other"], [0.0, 12.5, 25.5, 36.5]):
    ax.add_patch(Rectangle((bx + off, ry + 4.35), 1.6, 1.1, fc=c, ec="none", zorder=5))
    ax.text(bx + off + 2.2, ry + 4.9, f"{lab} {name}", ha="left", va="center", fontsize=5.6, color=SUB, zorder=5)

# ---------------- cross-lane links ----------------
hlink(a1, b1, "selected", C1)
hlink(b2, c1, "frozen\nmodels", C2, dashed=True)
# frozen models -> confidence map (lane 2 -> lane 1, row 2 -> row 3)
xm = (LX[0] + LW + LX[1]) / 2
y_from = b2[1] + 2.4; y_to = a3[1] + a3[3] / 2
ax.plot([b2[0], xm], [y_from, y_from], color=C2, lw=0.8, ls=(0, (3, 1.6)), zorder=6)
ax.plot([xm, xm], [y_from, y_to], color=C2, lw=0.8, ls=(0, (3, 1.6)), zorder=6)
ax.annotate("", xy=(a3[0] + a3[2], y_to), xytext=(xm, y_to),
            arrowprops=dict(arrowstyle="-|>", color=C2, lw=0.8, mutation_scale=6.5, shrinkA=0, shrinkB=0,
                            linestyle=(0, (3, 1.6))), zorder=6)
ax.text(xm, (y_from + y_to) / 2, "frozen\nmodels", ha="center", va="center", fontsize=5.7, color=C2,
        fontweight="bold", linespacing=1.1, zorder=7, bbox=dict(fc="white", ec="none", pad=0.8))

fig.savefig("figS_dataflow.pdf")

