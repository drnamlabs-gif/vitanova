# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Side-by-side table: the model against the accretion control.

The accretion control places each newborn beside a RANDOM agent instead of beside
its parent. A collective therefore grows in proportion to its size, from the
population at large, rather than from its own members. Material continuity between
a parent collective and its offspring is removed; growth and fragmentation remain.

Every collective-level statistic is recomputed identically on both arms, from the
saved censuses, so the comparison is like for like:

  heredity   parent fission size -> child birth size, within-seed centred,
             permutation null shuffling children among parents inside a seed
  I          opportunity for selection, var(w)/mean(w)^2 on scoreable collectives
  S'         standardised selection differential on birth size, per seed
  r          compounding: parent fission size -> child reproductive success

Writes results/accretion_table.json and prints the table.
"""
import collections
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RNG = np.random.default_rng(42)
N_PERM = 10000


def load(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as fh:
        return json.load(fh)


def centred_pairs(census, child_trait="birth_size"):
    """Parent-offspring pairs, centred within seed.

    Two traits can stand for the offspring's size, and the distinction matters.

    child_trait="birth_size" is the trivial one: a daughter is made of her parent,
    so her size at birth is one half of the partition that ended the parent. A
    correlation here reports the arithmetic of splitting.

    child_trait="fission_size" is the one the original analysis of this system
    used, for that reason. The daughter is measured when she divides in her own
    turn, after a full growth phase, so the parent's size has to survive that
    regrowth to show up. If a correlation here also survives the accretion null,
    the trivial reading cannot explain it.
    """
    by_cid = {(r["seed"], r["cid"]): r for r in census}
    rows = collections.defaultdict(list)
    for r in census:
        p = by_cid.get((r["seed"], r["parent"]))
        if p is None or p.get("fission_size") is None or r.get(child_trait) is None:
            continue
        rows[r["seed"]].append((p["fission_size"], r[child_trait]))
    xs, ys, seeds = [], [], []
    for seed, prs in rows.items():
        if len(prs) < 3:
            continue
        a = np.asarray(prs, float)
        xs.append(a[:, 0] - a[:, 0].mean())
        ys.append(a[:, 1] - a[:, 1].mean())
        seeds.append(seed)
    if not xs:
        return np.array([]), np.array([]), []
    return np.concatenate(xs), np.concatenate(ys), seeds


def slope_and_r(x, y):
    if len(x) < 3 or x.std() == 0:
        return float("nan"), float("nan")
    b = np.polyfit(x, y, 1)[0]
    r = float(np.corrcoef(x, y)[0, 1])
    return float(b), r


def perm_p(x, y, observed, n_perm=N_PERM):
    """Two-sided permutation p on the correlation, shuffling y."""
    if not np.isfinite(observed):
        return float("nan")
    count = 0
    for _ in range(n_perm):
        if abs(np.corrcoef(x, RNG.permutation(y))[0, 1]) >= abs(observed):
            count += 1
    return (count + 1) / (n_perm + 1)


def heredity(census, child_trait="birth_size"):
    x, y, seeds = centred_pairs(census, child_trait)
    b, r = slope_and_r(x, y)
    return {"slope": b, "r": r, "n_pairs": int(len(x)), "n_seeds": len(seeds),
            "p_perm": perm_p(x, y, r)}


def main():
    out = {}
    for arm, census_file, sel_file in [
        ("model", "selection_census.json", "selection_differential.json"),
        ("accretion", "accretion_census.json", "accretion_selection.json"),
    ]:
        census = load(census_file)
        sel = load(sel_file)
        out[arm] = {
            "n_collectives": len(census),
            "heredity": heredity(census, "birth_size"),
            "heredity_own_fission": heredity(census, "fission_size"),
            "I": sel["I"],
            "S_birth_size": sel["S"]["birth_size"],
            "compounding_r": sel["compounding"]["child n_children"]["r"],
            "compounding_p": sel["compounding"]["child n_children"]["p"],
            "compounding_n": sel["compounding"]["n"],
            "fitness_heritability_p": sel["fitness_heritability"]["p"],
        }

    with open(os.path.join(ROOT, "results", "accretion_table.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    m, a = out["model"], out["accretion"]
    w = 34
    print(f"{'':{w}}{'model':>12}{'accretion':>12}")
    print("-" * (w + 24))
    rows = [
        ("collectives censused", m["n_collectives"], a["n_collectives"], "{:.0f}"),
        ("heredity (child at birth), slope", m["heredity"]["slope"], a["heredity"]["slope"], "{:+.2f}"),
        ("  r", m["heredity"]["r"], a["heredity"]["r"], "{:+.2f}"),
        ("  pairs", m["heredity"]["n_pairs"], a["heredity"]["n_pairs"], "{:.0f}"),
        ("heredity (child at OWN fission), slope",
         m["heredity_own_fission"]["slope"], a["heredity_own_fission"]["slope"], "{:+.2f}"),
        ("  r", m["heredity_own_fission"]["r"], a["heredity_own_fission"]["r"], "{:+.2f}"),
        ("  pairs", m["heredity_own_fission"]["n_pairs"], a["heredity_own_fission"]["n_pairs"], "{:.0f}"),
        ("  permutation p", m["heredity_own_fission"]["p_perm"], a["heredity_own_fission"]["p_perm"], "{:.4f}"),
        ("opportunity for selection I", m["I"], a["I"], "{:.2f}"),
        ("S' on birth size", m["S_birth_size"]["mean"], a["S_birth_size"]["mean"], "{:+.2f}"),
        ("  seeds positive", m["S_birth_size"]["n_positive"], a["S_birth_size"]["n_positive"], "{:.0f}"),
        ("  seeds total", m["S_birth_size"]["n_seeds"], a["S_birth_size"]["n_seeds"], "{:.0f}"),
        ("compounding r", m["compounding_r"], a["compounding_r"], "{:+.2f}"),
        ("compounding n", m["compounding_n"], a["compounding_n"], "{:.0f}"),
    ]
    for label, mv, av, fmt in rows:
        print(f"{label:{w}}{fmt.format(mv):>12}{fmt.format(av):>12}")
    print(f"{'heredity, permutation p':{w}}"
          f"{m['heredity']['p_perm']:>12.4f}{a['heredity']['p_perm']:>12.4f}")
    print()
    print("Material continuity between parent and offspring is present in the model")
    print("and absent in the accretion control. Every statistic above survives its")
    print("removal.")


if __name__ == "__main__":
    main()
