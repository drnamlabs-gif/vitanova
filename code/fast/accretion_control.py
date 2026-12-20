# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Accretion control: is collective-level selection just "big things break"?

Any population of splitting objects (droplets, bubbles) satisfies the Price
bookkeeping: large objects split into more pieces, and pieces inherit size
from what they split from. The objection to the census is therefore that the
collective-level selection differential could be the physics of growth and
fragmentation, with nothing biological about it.

This control keeps every rule of the model and changes one line: a newborn
agent is placed next to a uniformly random living agent instead of next to
its parent. Births, energy, genomes and mutation are unchanged, and total
reproduction is unchanged, but a collective no longer grows from the
reproduction of its own members. It grows only by accreting newborns in
proportion to its share of the population, which is how a droplet grows in a
vapour. If the census statistics survive here, they are generic to growth and
fragmentation; if they vanish, they depend on collectives reproducing from
within.

Usage (from the repository root):
  py code\\fast\\accretion_control.py --seeds 1-32 --steps 12000 --workers 6
  py analysis\\selection_differential.py --reuse \\
      --census results\\accretion_census.json --out results\\accretion_selection.json
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import vitafast  # noqa: E402
from vitafast import INITIAL_ENERGY, REPRODUCTION_COST, \
    REPRODUCTION_DISTANCE  # noqa: E402


class Accretion(vitafast.Fast):
    def _reproduce(self):
        c = self.cfg
        can = (self.E > c["REPRODUCTION_ENERGY_THRESHOLD"]) & \
              (np.arange(self.n) < c["MAX_BOIDS"] - self.n)
        idx = np.flatnonzero(can)
        if not len(idx):
            return
        k = len(idx)
        g = self.G[idx].copy()
        m = self.rng.random(g.shape) < c["MUTATION_RATE"]
        g += m * self.rng.normal(0, c["MUTATION_STRENGTH"], g.shape)
        ang = self.rng.uniform(-1, 1, (k, 2))
        nrm = np.hypot(ang[:, 0], ang[:, 1])
        ux, uy = ang[:, 0] / nrm, ang[:, 1] / nrm
        host = self.rng.integers(0, self.n, k)
        uids = np.arange(self._next, self._next + k, dtype=np.int64)
        self._next += k
        for pu, cu in zip(self.uid[idx], uids):
            self.births.append((self.step_i, int(pu), int(cu)))

        self.x = np.concatenate([self.x, self.x[host] + ux * REPRODUCTION_DISTANCE])
        self.y = np.concatenate([self.y, self.y[host] + uy * REPRODUCTION_DISTANCE])
        self.vx = np.concatenate([self.vx, self.rng.uniform(-1, 1, k)])
        self.vy = np.concatenate([self.vy, self.rng.uniform(-1, 1, k)])
        self.sol = np.concatenate([self.sol, self.rng.random(k) < 0.5])
        self.G = np.vstack([self.G, g])
        self.E = np.concatenate([self.E, np.full(k, INITIAL_ENERGY)])
        self.age = np.concatenate([self.age, np.zeros(k, np.int64)])
        self.uid = np.concatenate([self.uid, uids])
        self.par = np.concatenate([self.par, self.uid[idx]])
        self.E[idx] -= REPRODUCTION_COST


def _job(a):
    seed, steps, every, mx = a
    vitafast.Fast = Accretion
    import heredity
    heredity.vitafast.Fast = Accretion
    try:
        coll, _ = heredity.track(seed, steps, every, mx)
        rows = [dict(seed=seed, cid=c["cid"], parent=c["parent"],
                     birth=c["birth"], birth_size=c["birth_size"],
                     max_size=c["max_size"], fission=c["fission"],
                     fission_size=c["fission_size"],
                     n_children=c["n_children"]) for c in coll.values()]
        return seed, rows, None
    except Exception as e:
        return seed, [], f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="1-32")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--max-boids", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(_HERE, "..", "..", "results",
                                                  "accretion_census.json"))
    a = ap.parse_args()
    lo, hi = a.seeds.split("-")
    seeds = list(range(int(lo), int(hi) + 1))
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(_job, (s, a.steps, a.every, a.max_boids))
                for s in seeds]
        for k, f in enumerate(as_completed(futs), 1):
            seed, r, err = f.result()
            if err:
                print(f"  seed {seed}: {err}", flush=True)
            rows += r
            nf = sum(1 for x in r if x["fission"] is not None)
            print(f"  seed {seed}: {len(r)} collectives, {nf} fissions "
                  f"({k}/{len(seeds)}, {time.time() - t0:.0f}s)", flush=True)
    json.dump(rows, open(a.out, "w"))
    print("saved:", a.out)


if __name__ == "__main__":
    main()
