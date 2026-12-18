#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Meringkas keluaran analisis_lanjutan.py (lanjutan_fold.csv) menjadi:
  biaya_per_rasio.csv   rata-rata biaya per sampel (skenario x rasio x varian)
  uji_lanjutan.csv      uji t berpasangan terkoreksi Nadeau-Bengio antar varian
  uji_skenario.csv      perbandingan skenario fitur (E1 vs E0, E2 vs E1) pada varian G1

Pemakaian: python ringkas_lanjutan.py --dir hasil_lanjutan
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy import stats

PAIRS = [("G1", "W1"), ("G1", "W0"), ("P1", "G1"), ("BAY", "G1"), ("G0", "W0")]
FOLDS = 5  # CV luar 5-fold; rasio uji/latih = 1/(FOLDS-1)


def nadeau_bengio(d, folds=FOLDS):
    k = len(d)
    var = d.var(ddof=1)
    if k < 2 or var <= 0:
        return np.nan
    t = d.mean() / np.sqrt((1 / k + 1 / (folds - 1)) * var)
    return float(2 * stats.t.sf(abs(t), k - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hasil_lanjutan")
    ap.add_argument("--ratio", type=float, default=3.0, help="rasio untuk uji antar skenario")
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.dir, "lanjutan_fold.csv"))

    m = d.pivot_table(index=["scenario", "ratio"], columns="variant", values="cost", aggfunc="mean")
    m.round(4).to_csv(os.path.join(a.dir, "biaya_per_rasio.csv"))

    rows = []
    for (sc, r), g in d.groupby(["scenario", "ratio"]):
        p = g.pivot(index="fold_id", columns="variant", values="cost")
        for A, B in PAIRS:
            diff = (p[A] - p[B]).to_numpy()
            rows.append(dict(scen=sc, ratio=r, A=A, B=B, **{"diff(A-B)": round(diff.mean(), 4)},
                             p_NB=round(nadeau_bengio(diff), 4), A_lebih_murah_di=int((diff < 0).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(a.dir, "uji_lanjutan.csv"), index=False)

    g1 = d[(d.variant == "G1") & (d.ratio == a.ratio)].pivot(index="fold_id", columns="scenario", values="cost")
    rows = []
    for A, B in [("E1", "E0"), ("E2", "E1")]:
        diff = (g1[A] - g1[B]).to_numpy()
        rows.append(dict(ratio=a.ratio, A=A, B=B, mean_cost_A=g1[A].mean(), mean_cost_B=g1[B].mean(),
                         diff=diff.mean(), p_NB=nadeau_bengio(diff)))
    pd.DataFrame(rows).round(4).to_csv(os.path.join(a.dir, "uji_skenario.csv"), index=False)
    print("selesai:", a.dir)


if __name__ == "__main__":
    main()
