# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""The central figure: the model against the accretion null.

Panel A pairs the three dimensionless collective-level statistics. Panel B shows
the parent-offspring size relation that the heredity estimate comes from, for both
arms at once, so a reader can see that the two clouds carry the same slope.

In the model a newborn is placed beside its parent, so a collective grows from its
own members and a daughter is made of material that belonged to the parent. In the
accretion null a newborn is placed beside a randomly chosen agent, so a collective
grows in proportion to its size out of the population at large and no material
passes from parent to daughter. Growth and fragmentation are identical in the two
arms. Only inheritance differs.

Writes paper/figures/fig_accretion.pdf and .png.
"""
import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "paper", "figures")

INK = "#1a1a1a"
MODEL_FACE = "#4a4a4a"
NULL_FACE = "#bdbdbd"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def load(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as fh:
        return json.load(fh)


def centred_pairs(census, child_trait="fission_size"):
    by_cid = {(r["seed"], r["cid"]): r for r in census}
    rows = collections.defaultdict(list)
    for r in census:
        p = by_cid.get((r["seed"], r["parent"]))
        if p is None or p.get("fission_size") is None or r.get(child_trait) is None:
            continue
        rows[r["seed"]].append((p["fission_size"], r[child_trait]))
    xs, ys = [], []
    for prs in rows.values():
        if len(prs) < 3:
            continue
        a = np.asarray(prs, float)
        xs.append(a[:, 0] - a[:, 0].mean())
        ys.append(a[:, 1] - a[:, 1].mean())
    return np.concatenate(xs), np.concatenate(ys)


def main():
    tab = load("accretion_table.json")
    model_census = load("selection_census.json")
    null_census = load("accretion_census.json")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.4, 3.2))

    # ---------------- Panel A: the three statistics, paired -----------------
    labels = ["Heredity\n$r$", "Selection\ndifferential $S'$", "Compounding\n$r$"]
    m_vals = [tab["model"]["heredity_own_fission"]["r"],
              tab["model"]["S_birth_size"]["mean"],
              tab["model"]["compounding_r"]]
    n_vals = [tab["accretion"]["heredity_own_fission"]["r"],
              tab["accretion"]["S_birth_size"]["mean"],
              tab["accretion"]["compounding_r"]]

    x = np.arange(len(labels))
    w = 0.36
    axA.bar(x - w / 2, m_vals, w, label="Model (daughters made of parent)",
            color=MODEL_FACE, edgecolor=INK, linewidth=0.6)
    axA.bar(x + w / 2, n_vals, w, label="Accretion null (no material passed)",
            color=NULL_FACE, edgecolor=INK, linewidth=0.6)
    for xi, v in zip(x - w / 2, m_vals):
        axA.text(xi, v + 0.015, f"{v:+.2f}", ha="center", va="bottom", fontsize=7.5)
    for xi, v in zip(x + w / 2, n_vals):
        axA.text(xi, v + 0.015, f"{v:+.2f}", ha="center", va="bottom", fontsize=7.5)

    axA.axhline(0, color=INK, linewidth=0.8)
    axA.set_xticks(x)
    axA.set_xticklabels(labels, fontsize=8)
    axA.set_ylabel("Statistic (dimensionless)")
    axA.set_ylim(0, max(m_vals + n_vals) * 1.32)
    axA.legend(fontsize=7, frameon=False, loc="upper right")
    axA.set_title("A   Every collective-level statistic survives\n"
                  "removing material inheritance", fontsize=8.5, loc="left")

    # ---------------- Panel B: the parent-offspring cloud -------------------
    mx, my = centred_pairs(model_census)
    nx, ny = centred_pairs(null_census)

    axB.scatter(nx, ny, s=5, color=NULL_FACE, edgecolors="none", alpha=0.75,
                label=f"Accretion null ($n$ = {len(nx)})", zorder=2)
    axB.scatter(mx, my, s=5, color=MODEL_FACE, edgecolors="none", alpha=0.75,
                label=f"Model ($n$ = {len(mx)})", zorder=3)

    grid = np.linspace(min(mx.min(), nx.min()), max(mx.max(), nx.max()), 50)
    bm = np.polyfit(mx, my, 1)
    bn = np.polyfit(nx, ny, 1)
    axB.plot(grid, np.polyval(bm, grid), color=INK, linewidth=1.6, zorder=5,
             label=f"Model fit, slope {bm[0]:+.2f}")
    axB.plot(grid, np.polyval(bn, grid), color=INK, linewidth=1.6, linestyle=(0, (4, 2)),
             zorder=5, label=f"Null fit, slope {bn[0]:+.2f}")

    axB.axhline(0, color=INK, linewidth=0.5, alpha=0.4)
    axB.axvline(0, color=INK, linewidth=0.5, alpha=0.4)
    axB.set_xlabel("Parent size at its fission,\ncentred within run (agents)")
    axB.set_ylabel("Offspring size at its own fission,\ncentred within run (agents)")
    axB.legend(fontsize=6.5, frameon=False, loc="upper left")
    axB.set_title("B   Measured after a full growth phase,\n"
                  "the null matches the model", fontsize=8.5, loc="left")

    fig.text(0.005, -0.045,
             "Read: heredity is the parent-offspring correlation in size, $S'$ the standardised selection differential on size at birth, and\n"
             "compounding the relation between a parent's size and its offspring's reproductive success. Heredity is measured on the offspring\n"
             "at its own fission, after a full growth phase, which is the measure chosen to avoid a daughter resembling its parent merely by\n"
             "being made of it. The null matches the model on all three. Growth and fragmentation are identical across arms; only whether a\n"
             "newborn joins its parent differs, so these statistics are not reporting inheritance.",
             fontsize=6.6, va="top", ha="left")

    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_accretion.{ext}"),
                    bbox_inches="tight", pad_inches=0.06)
    print("wrote", os.path.join(OUT, "fig_accretion.pdf"))
    print("     ", os.path.join(OUT, "fig_accretion.png"))


if __name__ == "__main__":
    main()
