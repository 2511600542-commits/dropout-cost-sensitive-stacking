#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analisis lanjutan: (1) sensitivitas rasio biaya FN:FP, (2) skenario fitur dini.

Skenario fitur
  E0  hanya fitur saat pendaftaran/demografi/ekonomi makro (tanpa 'Curricular units')
  E1  E0 + Curricular units 1st sem
  E2  semua fitur (E1 + 2nd sem)  = konfigurasi eksperimen utama

Untuk tiap skenario dan tiap fold luar (RepeatedStratifiedKFold) dilatih stacking
tanpa bobot (r=1) dan dengan bobot balanced. Untuk tiap rasio biaya c dipilih
ambang dari prediksi OOF data latih (tidak pernah dari data uji):
  W0   tanpa bobot, ambang 0,5
  W1   balanced,    ambang 0,5
  BAY  balanced,    ambang teoretis 1/(1+c)          (hanya sahih jika skor terkalibrasi)
  G0   tanpa bobot, ambang grid (OOF)
  G1   balanced,    ambang grid (OOF)
  P1   balanced,    ambang PSO  (OOF)
Biaya = (c*FN + FP)/n_uji.

Pemakaian: python analisis_lanjutan.py --data data.csv --out hasil_lanjutan [--quick]
"""
import argparse, os, time, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict

import eksperimen_dropout as E

warnings.filterwarnings("ignore")
RATIOS = [1, 2, 3, 5, 10]
SCEN = {"E0": 0, "E1": 1, "E2": 2}


def cols_for(X, level):
    cu = [c for c in X.columns if "Curricular units" in c]
    s1 = [c for c in cu if "1st sem" in c]
    s2 = [c for c in cu if "2nd sem" in c]
    base = [c for c in X.columns if c not in cu]
    return base + (s1 if level >= 1 else []) + (s2 if level >= 2 else [])


def run(task_id, scen, fid, tr, te, Xall, y, cfg):
    t0 = time.time()
    X = Xall[cols_for(Xall, SCEN[scen])]
    seed = cfg.seed + fid
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
    bal = float((ytr == 0).sum() / (ytr == 1).sum())
    sc = {}
    for key, r in [("0", 1.0), ("1", bal)]:
        pipe = E.make_stack_pipe(X, r, cfg, seed)
        oof = cross_val_predict(pipe, Xtr, ytr, method="predict_proba",
                                cv=StratifiedKFold(cfg.inner_cv, shuffle=True, random_state=seed))[:, 1]
        ste = clone(pipe).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        sc[key] = (oof, ste)
    rows = []
    for c in RATIOS:
        obj = E.obj_cost(float(c))
        def rec(name, key, theta):
            s = sc[key][1]
            m = E.metrics(yte, (s >= theta).astype(int), s, (float(c),))
            rows.append(dict(scenario=scen, fold_id=fid, ratio=c, variant=name, theta=theta,
                             cost=m[f"cost_c{c:g}"], FN=m["FN"], FP=m["FP"], sens=m["sens"],
                             spec=m["spec"], gmean=m["gmean"], f1=m["f1"], auc=m["auc"]))
        rec("W0", "0", 0.5)
        rec("W1", "1", 0.5)
        rec("BAY", "1", 1.0 / (1.0 + c))
        rec("G0", "0", E.grid_theta(ytr, sc["0"][0], obj)[0])
        rec("G1", "1", E.grid_theta(ytr, sc["1"][0], obj)[0])
        g, _, _ = E.pso(lambda p: float(obj(*E.counts_at(ytr, sc["1"][0], p[0]))[0]),
                        [0.01], [0.99], cfg.swarm, cfg.iters, seed + c)
        rec("P1", "1", float(g[0]))
    print(f"[{scen} fold {fid:02d}] {time.time() - t0:.0f} dtk", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.csv")
    ap.add_argument("--out", default="hasil_lanjutan")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    cfg = E.Config()
    if a.quick:
        cfg.folds, cfg.repeats, cfg.stack_cv, cfg.n_trees, cfg.swarm, cfg.iters = 3, 1, 3, 50, 6, 6
    os.makedirs(a.out, exist_ok=True)
    X, y = E.load_data(a.data)
    splits = list(RepeatedStratifiedKFold(n_splits=cfg.folds, n_repeats=cfg.repeats,
                                          random_state=cfg.seed).split(X, y))
    print({s: len(cols_for(X, l)) for s, l in SCEN.items()}, "fitur per skenario")
    jobs = [(s, i, tr, te) for s in SCEN for i, (tr, te) in enumerate(splits)]
    out = Parallel(n_jobs=a.n_jobs)(delayed(run)(k, s, i, tr, te, X, y, cfg)
                                    for k, (s, i, tr, te) in enumerate(jobs))
    res = pd.DataFrame([r for rows in out for r in rows])
    res.to_csv(os.path.join(a.out, "lanjutan_fold.csv"), index=False)
    print("Selesai:", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
