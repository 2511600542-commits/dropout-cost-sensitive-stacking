#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Eksperimen prediksi dropout mahasiswa (UCI 697) dengan Cost-Sensitive Stacking
Ensemble + Particle Swarm Optimization (PSO).

Yang dikerjakan skrip ini
-------------------------
1. Protokol evaluasi: CV bersarang (nested) berulang.
   - Loop luar : RepeatedStratifiedKFold -> data uji luar TIDAK pernah dipakai
                 untuk memilih bobot kelas atau ambang keputusan.
   - Loop dalam: prediksi out-of-fold (OOF) pada data latih luar, dipakai oleh
                 grid / PSO untuk memilih ambang (theta) dan bobot kelas (r).
   - Prapemrosesan (one-hot untuk fitur nominal, z-score untuk sisanya) berada
     di dalam pipeline, jadi di-fit ulang di setiap fold (tanpa kebocoran).
2. Ablasi (kode varian di kolom `variant`):
     B1  Random Forest tunggal (bobot balanced, ambang 0,5)
     B2  SVM-RBF tunggal       (bobot balanced, ambang 0)
     B3  Logistic Regression   (bobot balanced, ambang 0,5)
     S0  Stacking tanpa bobot,            ambang 0,5
     S1  Stacking bobot balanced,         ambang 0,5   (= Skenario 2 draf)
     S2  Stacking tanpa bobot,            ambang dari grid (OOF)
     S3  Stacking bobot balanced,         ambang dari grid (OOF)
     S4  Stacking bobot balanced,         ambang dari PSO  (OOF) (= Skenario 3, tanpa kebocoran)
     S5  Stacking + PSO bersama untuk bobot kelas r DAN ambang theta (usulan pengembangan)
     S6  Stacking + SMOTE (di dalam fold, implementasi sendiri), ambang 0,5
     L   Stacking bobot balanced, ambang dipilih pada DATA UJI (BOCOR; hanya
         diagnostik untuk menunjukkan seberapa optimistik cara itu)
3. PSO (numpy murni): w=0,7, c1=c2=1,5, posisi di-clip. Riwayat gbest per iterasi
   disimpan (iterasi 0 = setelah inisialisasi) supaya Anda bisa memeriksa apakah
   PSO benar-benar "berkonvergensi" atau sudah optimal sejak awal.
4. Uji statistik berpasangan antar varian (Wilcoxon dan uji-t terkoreksi
   Nadeau-Bengio untuk CV berulang).

Catatan desain yang perlu Anda ketahui
--------------------------------------
* Bobot kelas ditulis sebagai r = bobot kelas Dropout (bobot Graduate = 1).
  "balanced" setara r = n_graduate / n_dropout (~1,56 pada data ini).
* PSO pada S5 mencari log2(r) dan theta. Agar murah, r dibulatkan ke kelipatan
  `--r-step` pada skala log2 (hasil latih per nilai r di-cache). Jadi dimensi r
  efektif diskret.
* SVM memakai decision_function sebagai fitur meta (probability=False, jauh
  lebih cepat daripada Platt scaling). Ini berbeda sedikit dari draf.
* Bobot kelas pada meta-learner Logistic Regression hampir setara dengan
  menggeser intersep, yaitu hampir setara dengan menggeser ambang. Untuk itu
  bobot juga dipakai di base learner (RF, SVM), tempat ia benar-benar mengubah
  model yang dipelajari.
* Fungsi tujuan bisa `gmean` (seperti draf) atau `cost` (biaya harapan dengan
  rasio biaya FN:FP = `--cost-ratio`). G-Mean memperlakukan FN dan FP simetris,
  jadi untuk klaim "asimetri biaya" gunakan `--objective cost`. Semua metrik
  tetap dilaporkan apa pun tujuannya.
* Target dibuat biner: baris "Enrolled" dibuang (3.630 baris), Dropout = 1.

Contoh
------
  python eksperimen_dropout.py --data data.csv --quick            # uji cepat
  python eksperimen_dropout.py --data data.csv                    # penuh (5-fold x 3 ulangan)
  python eksperimen_dropout.py --data data.csv --objective cost --cost-ratio 3

Keluaran (folder --out): fold_results.csv, summary.csv, tests.csv,
pso_history.csv, pso_vs_grid.csv, summary.md, convergence.png, comparison.png,
config.json
"""
import argparse
import json
import os
import time
import warnings
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.metaestimators import available_if

warnings.filterwarnings("ignore")

TARGET = "Target"
# Fitur nominal berkode angka: tidak boleh diperlakukan sebagai numerik.
NOMINAL = ["Marital status", "Application mode", "Course", "Previous qualification",
           "Nacionality", "Mother's qualification", "Father's qualification",
           "Mother's occupation", "Father's occupation"]
THETAS = np.arange(0.01, 0.99 + 1e-9, 0.005)

VARIANTS = ["B1", "B2", "B3", "S0", "S1", "S2", "S3", "S4", "S5", "S6", "L"]
DESC = {
    "B1": "Random Forest (balanced, 0,5)",
    "B2": "SVM-RBF (balanced)",
    "B3": "Logistic Regression (balanced, 0,5)",
    "S0": "Stacking tanpa bobot, 0,5",
    "S1": "Stacking balanced, 0,5 (Skenario 2)",
    "S2": "Stacking tanpa bobot + ambang grid",
    "S3": "Stacking balanced + ambang grid",
    "S4": "Stacking balanced + ambang PSO (Skenario 3)",
    "S5": "Stacking + PSO bobot kelas & ambang (usulan)",
    "S6": "Stacking + SMOTE, 0,5",
    "L": "Stacking balanced + ambang di data uji (BOCOR)",
}


# --------------------------------------------------------------------------
# Konfigurasi
# --------------------------------------------------------------------------
@dataclass
class Config:
    folds: int = 5
    repeats: int = 3
    inner_cv: int = 3
    stack_cv: int = 5
    n_trees: int = 200
    swarm: int = 12
    iters: int = 20
    objective: str = "gmean"      # gmean | cost
    cost_ratio: float = 3.0       # biaya FN : biaya FP
    log2r_min: float = 0.0        # r in [2^min, 2^max]
    log2r_max: float = 2.0
    r_step: float = 0.5           # kuantisasi log2(r)
    seed: int = 42

    @property
    def cost_ratios(self):
        return tuple(sorted({1.0, 2.0, 3.0, 5.0, float(self.cost_ratio)}))


# --------------------------------------------------------------------------
# Data dan prapemrosesan
# --------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",")
    df.columns = [c.strip() for c in df.columns]   # kolom "Daytime/evening attendance\t"
    df = df[df[TARGET] != "Enrolled"].reset_index(drop=True)
    y = (df[TARGET] == "Dropout").astype(int).to_numpy()
    X = df.drop(columns=TARGET)
    return X, y


def make_prep(X):
    nominal = [c for c in NOMINAL if c in X.columns]
    numeric = [c for c in X.columns if c not in nominal]
    return ColumnTransformer([
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal),
        ("num", StandardScaler(), numeric)])


# --------------------------------------------------------------------------
# SMOTE minimal (imbalanced-learn tidak wajib) + pembungkus sklearn
# --------------------------------------------------------------------------
def smote(X, y, k=5, seed=0):
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    minority = classes[np.argmin(counts)]
    n_new = int(counts.max() - counts.min())
    if n_new == 0:
        return X, y
    Xm = X[y == minority]
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(Xm))).fit(Xm)
    idx = nn.kneighbors(Xm, return_distance=False)[:, 1:]
    base = rng.integers(0, len(Xm), n_new)
    neigh = idx[base, rng.integers(0, idx.shape[1], n_new)]
    lam = rng.random((n_new, 1))
    Xn = Xm[base] + lam * (Xm[neigh] - Xm[base])
    return np.vstack([X, Xn]), np.concatenate([y, np.full(n_new, minority)])


def _has(name):
    def check(self):
        return hasattr(self.estimator, name)
    return check


class SMOTEWrapper(ClassifierMixin, BaseEstimator):
    """Resampling SMOTE hanya saat fit, sehingga terjadi di dalam tiap fold CV."""

    def __init__(self, estimator, k=5, random_state=0):
        self.estimator = estimator
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):
        Xr, yr = smote(np.asarray(X, float), np.asarray(y), self.k, self.random_state)
        self.estimator_ = clone(self.estimator).fit(Xr, yr)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    @available_if(_has("predict_proba"))
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @available_if(_has("decision_function"))
    def decision_function(self, X):
        return self.estimator_.decision_function(X)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def make_stack_pipe(X, r, cfg, seed, use_smote=False):
    cw = {0: 1.0, 1: float(r)}
    wrap = (lambda m: SMOTEWrapper(m, random_state=seed)) if use_smote else (lambda m: m)
    rf = RandomForestClassifier(n_estimators=cfg.n_trees, class_weight=cw,
                                random_state=seed, n_jobs=1)
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=cw)
    meta = LogisticRegression(class_weight=cw, max_iter=2000)
    stack = StackingClassifier([("rf", wrap(rf)), ("svm", wrap(svm))],
                               final_estimator=meta, cv=cfg.stack_cv,
                               stack_method="auto", n_jobs=1)
    return Pipeline([("prep", make_prep(X)), ("clf", stack)])


def make_single_pipe(X, kind, cfg, seed):
    if kind == "rf":
        m = RandomForestClassifier(n_estimators=cfg.n_trees, class_weight="balanced",
                                   random_state=seed, n_jobs=1)
    elif kind == "svm":
        m = SVC(kernel="rbf", class_weight="balanced")
    else:
        m = LogisticRegression(class_weight="balanced", max_iter=2000)
    return Pipeline([("prep", make_prep(X)), ("clf", m)])


# --------------------------------------------------------------------------
# Metrik dan fungsi tujuan (vektorisasi terhadap banyak ambang)
# --------------------------------------------------------------------------
def counts_at(y, s, thetas):
    thetas = np.atleast_1d(thetas)
    pred = s[:, None] >= thetas[None, :]
    pos = (y == 1)[:, None]
    tp = (pred & pos).sum(0)
    fp = (pred & ~pos).sum(0)
    P = int(pos.sum())
    N = len(y) - P
    return tp, P - tp, N - fp, fp          # tp, fn, tn, fp


def obj_gmean(tp, fn, tn, fp):
    return np.sqrt(tp / np.maximum(tp + fn, 1) * tn / np.maximum(tn + fp, 1))


def obj_cost(ratio):
    def f(tp, fn, tn, fp):
        return -(ratio * fn + fp) / (tp + fn + tn + fp)
    return f


def get_objective(cfg):
    return obj_gmean if cfg.objective == "gmean" else obj_cost(cfg.cost_ratio)


def metrics(y, pred, score, cost_ratios):
    tp = int(((y == 1) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    out = dict(gmean=float(np.sqrt(sens * spec)), sens=sens, spec=spec, prec=prec,
               f1=f1, bacc=(sens + spec) / 2, acc=(tp + tn) / len(y),
               auc=float(roc_auc_score(y, score)), TP=tp, FN=fn, TN=tn, FP=fp)
    for c in cost_ratios:
        out[f"cost_c{c:g}"] = (c * fn + fp) / len(y)
    return out


def grid_theta(y, oof, obj):
    v = obj(*counts_at(y, oof, THETAS))
    cand = THETAS[v >= v.max() - 1e-12]
    theta = cand[np.argmin(np.abs(cand - cand.mean()))]   # tengah plateau
    return float(theta), float(v.max())


# --------------------------------------------------------------------------
# PSO (maksimisasi)
# --------------------------------------------------------------------------
def pso(fitness, lo, hi, n_particles, iters, seed, w=0.7, c1=1.5, c2=1.5):
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    d = len(lo)
    x = rng.uniform(lo, hi, (n_particles, d))
    vmax = 0.5 * (hi - lo)
    v = rng.uniform(-vmax, vmax, (n_particles, d)) * 0.2
    fx = np.array([fitness(p) for p in x])
    pbest, pf = x.copy(), fx.copy()
    g = int(np.argmax(pf))
    gbest, gf = pbest[g].copy(), float(pf[g])
    hist = [gf]
    for _ in range(iters):
        r1, r2 = rng.random((2, n_particles, d))
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        v = np.clip(v, -vmax, vmax)
        x = np.clip(x + v, lo, hi)
        fx = np.array([fitness(p) for p in x])
        imp = fx > pf
        pbest[imp], pf[imp] = x[imp], fx[imp]
        g = int(np.argmax(pf))
        if pf[g] > gf:
            gf, gbest = float(pf[g]), pbest[g].copy()
        hist.append(gf)
    return gbest, gf, hist


# --------------------------------------------------------------------------
# Satu fold luar
# --------------------------------------------------------------------------
def run_fold(fid, tr, te, X, y, cfg):
    t0 = time.time()
    seed = cfg.seed + fid
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
    obj = get_objective(cfg)
    bal = float((ytr == 0).sum() / (ytr == 1).sum())
    rows, hists, diag = [], [], []
    cache = {}

    def oof_and_test(r):
        key = round(float(r), 6)
        if key not in cache:
            pipe = make_stack_pipe(X, key, cfg, seed)
            oof = cross_val_predict(
                pipe, Xtr, ytr, method="predict_proba",
                cv=StratifiedKFold(cfg.inner_cv, shuffle=True, random_state=seed))[:, 1]
            ste = clone(pipe).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            cache[key] = (oof, ste)
        return cache[key]

    def add(name, theta, r, score, pred=None):
        pred = (score >= theta).astype(int) if pred is None else pred
        rows.append(dict(variant=name, fold_id=fid, rep=fid // cfg.folds,
                         fold=fid % cfg.folds, theta=theta, r=r,
                         **metrics(yte, pred, score, cfg.cost_ratios)))

    def quant(lr):
        return float(2 ** (np.round(lr / cfg.r_step) * cfg.r_step))

    # --- baseline tunggal ---
    for name, kind in [("B1", "rf"), ("B2", "svm"), ("B3", "lr")]:
        m = make_single_pipe(X, kind, cfg, seed).fit(Xtr, ytr)
        if kind == "svm":
            s = m.decision_function(Xte)
            add(name, 0.0, bal, s, pred=(s > 0).astype(int))
        else:
            add(name, 0.5, bal, m.predict_proba(Xte)[:, 1])

    # --- stacking tanpa bobot / balanced ---
    oof0, ste0 = oof_and_test(1.0)
    oofb, steb = oof_and_test(bal)
    add("S0", 0.5, 1.0, ste0)
    add("S1", 0.5, bal, steb)
    th, _ = grid_theta(ytr, oof0, obj)
    add("S2", th, 1.0, ste0)
    th_grid, f_grid = grid_theta(ytr, oofb, obj)
    add("S3", th_grid, bal, steb)

    # --- S4: PSO 1-D untuk ambang ---
    fit4 = lambda p: float(obj(*counts_at(ytr, oofb, p[0]))[0])
    g4, f4, h4 = pso(fit4, [0.01], [0.99], cfg.swarm, cfg.iters, seed)
    add("S4", float(g4[0]), bal, steb)
    hists.append(dict(fold_id=fid, variant="S4", hist=h4))
    diag.append(dict(fold_id=fid, grid_theta=th_grid, grid_fit=f_grid,
                     pso_theta=float(g4[0]), pso_fit=f4,
                     pso_iter0_fit=h4[0], pso_gap=f_grid - f4))

    # --- S5: PSO bersama untuk (log2 r, theta) ---
    def fit5(p):
        oof, _ = oof_and_test(quant(p[0]))
        return float(obj(*counts_at(ytr, oof, p[1]))[0])
    g5, f5, h5 = pso(fit5, [cfg.log2r_min, 0.01], [cfg.log2r_max, 0.99],
                     cfg.swarm, cfg.iters, seed + 1000)
    r5 = quant(g5[0])
    add("S5", float(g5[1]), r5, oof_and_test(r5)[1])
    hists.append(dict(fold_id=fid, variant="S5", hist=h5))

    # --- S6: SMOTE di dalam fold ---
    pipe6 = make_stack_pipe(X, 1.0, cfg, seed, use_smote=True).fit(Xtr, ytr)
    add("S6", 0.5, 1.0, pipe6.predict_proba(Xte)[:, 1])

    # --- L: ambang dipilih di data uji (BOCOR, hanya diagnostik) ---
    th_leak, _ = grid_theta(yte, steb, obj)
    add("L", th_leak, bal, steb)

    print(f"[fold {fid:02d}] selesai {time.time() - t0:.0f} dtk | "
          f"S4 theta={g4[0]:.3f} | S5 r={r5:.2f} theta={g5[1]:.3f}", flush=True)
    return rows, hists, diag


# --------------------------------------------------------------------------
# Ringkasan, uji statistik, grafik
# --------------------------------------------------------------------------
PAIRS = [("S1", "S0"), ("S3", "S1"), ("S4", "S1"), ("S4", "S3"), ("S5", "S4"),
         ("S5", "S1"), ("S5", "S6"), ("S5", "B1"), ("L", "S4")]


def paired_tests(res, cfg):
    out = []
    n_te_over_tr = 1.0 / (cfg.folds - 1)
    for metric in ["gmean", f"cost_c{cfg.cost_ratio:g}", "f1", "auc"]:
        piv = res.pivot(index="fold_id", columns="variant", values=metric)
        for a, b in PAIRS:
            if a not in piv or b not in piv:
                continue
            d = (piv[a] - piv[b]).to_numpy()
            k = len(d)
            var = d.var(ddof=1) if k > 1 else np.nan
            if k > 1 and var > 0:
                t = d.mean() / np.sqrt((1 / k + n_te_over_tr) * var)
                p_nb = float(2 * stats.t.sf(abs(t), k - 1))
            else:
                p_nb = np.nan
            try:
                p_w = float(stats.wilcoxon(d).pvalue) if k >= 6 else np.nan
            except ValueError:
                p_w = np.nan
            out.append(dict(metric=metric, A=a, B=b, mean_diff_AminusB=d.mean(),
                            sd_diff=np.std(d, ddof=1) if k > 1 else np.nan,
                            wins_A=int((d > 0).sum()), n=k,
                            p_wilcoxon=p_w, p_nadeau_bengio=p_nb))
    return pd.DataFrame(out)


def make_summary(res, cfg):
    cols = ["gmean", "sens", "spec", "f1", "auc"] + \
           [f"cost_c{c:g}" for c in cfg.cost_ratios] + ["FN", "FP", "theta", "r"]
    g = res.groupby("variant")[cols]
    mean, sd = g.mean(), g.std(ddof=1)
    s = mean.copy()
    for c in cols:
        s[c + "_sd"] = sd[c]
    s = s.reindex([v for v in VARIANTS if v in s.index])
    s.insert(0, "deskripsi", [DESC[v] for v in s.index])
    return s


def to_markdown(df, floatfmt="{:.4f}"):
    cols = [df.index.name or "variant"] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [floatfmt.format(v) if isinstance(v, (float, np.floating))
                              else str(v) for v in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_plots(res, hist_df, cfg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) Konvergensi PSO
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    names = {"S4": "S4: PSO untuk ambang (1-D)", "S5": "S5: PSO untuk bobot kelas + ambang (2-D)"}
    label = "G-Mean" if cfg.objective == "gmean" else "-biaya per sampel"
    for ax, v in zip(axes, ["S4", "S5"]):
        sub = hist_df[hist_df.variant == v]
        mat = np.array(sub["hist"].tolist())
        for h in mat:
            ax.plot(range(len(h)), h, color="#9aa5b1", lw=0.8, alpha=0.7)
        ax.plot(range(mat.shape[1]), mat.mean(0), color="#1f4e79", lw=2.2, label="rata-rata antar fold")
        ax.set_title(names[v], fontsize=10)
        ax.set_xlabel("Iterasi (0 = setelah inisialisasi)")
        ax.set_ylabel(f"Fitness gbest pada OOF latih ({label})")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "convergence.png"), dpi=150)
    plt.close(fig)

    # 2) Perbandingan varian (rata-rata +- sd antar fold luar)
    order = [v for v in VARIANTS if v in set(res.variant)]
    cost_col = f"cost_c{cfg.cost_ratio:g}"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, ttl in [(axes[0], "gmean", "G-Mean (lebih tinggi lebih baik)"),
                         (axes[1], cost_col, f"Biaya per sampel, FN:FP = {cfg.cost_ratio:g}:1 (lebih rendah lebih baik)")]:
        m = res.groupby("variant")[col].mean().reindex(order)
        s = res.groupby("variant")[col].std(ddof=1).reindex(order)
        colors = ["#c0504d" if v == "L" else "#1f4e79" for v in order]
        ax.barh(order[::-1], m.values[::-1], xerr=s.values[::-1], color=colors[::-1],
                alpha=0.9, error_kw=dict(ecolor="#444", lw=1, capsize=2))
        lo = max(0, (m - s).min() - 0.01) if col == "gmean" else 0
        ax.set_xlim(left=lo)
        ax.set_title(ttl, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Merah = ambang dipilih di data uji (bocor, hanya diagnostik). "
                 "Batang galat = sd antar fold luar.", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "comparison.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data.csv")
    ap.add_argument("--out", default="hasil_eksperimen")
    ap.add_argument("--quick", action="store_true", help="3-fold x 1 ulangan, model kecil")
    ap.add_argument("--folds", type=int)
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--inner-cv", type=int)
    ap.add_argument("--n-trees", type=int)
    ap.add_argument("--swarm", type=int)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--objective", choices=["gmean", "cost"], default="gmean")
    ap.add_argument("--cost-ratio", type=float, default=3.0)
    ap.add_argument("--log2r-min", type=float, default=0.0)
    ap.add_argument("--log2r-max", type=float, default=2.0)
    ap.add_argument("--r-step", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=-1, help="paralel antar fold luar")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subsample", type=int, default=0,
                    help="ambil N baris berstrata (hanya untuk uji asap)")
    a = ap.parse_args()

    cfg = Config(objective=a.objective, cost_ratio=a.cost_ratio, log2r_min=a.log2r_min,
                 log2r_max=a.log2r_max, r_step=a.r_step, seed=a.seed)
    if a.quick:
        cfg.folds, cfg.repeats, cfg.stack_cv, cfg.n_trees, cfg.swarm, cfg.iters = 3, 1, 3, 50, 6, 6
    for k_cli, k_cfg in [("folds", "folds"), ("repeats", "repeats"), ("inner_cv", "inner_cv"),
                         ("n_trees", "n_trees"), ("swarm", "swarm"), ("iters", "iters")]:
        if getattr(a, k_cli) is not None:
            setattr(cfg, k_cfg, getattr(a, k_cli))

    os.makedirs(a.out, exist_ok=True)
    X, y = load_data(a.data)
    if a.subsample and a.subsample < len(y):
        X, _, y, _ = train_test_split(X, y, train_size=a.subsample, stratify=y,
                                      random_state=cfg.seed)
        X = X.reset_index(drop=True)
    print(f"Data: {X.shape[0]} baris, {X.shape[1]} fitur, Dropout={y.mean():.4f} "
          f"(rasio {(1 - y.mean()) / y.mean():.2f}:1)")
    print("Konfigurasi:", asdict(cfg), flush=True)

    cv = RepeatedStratifiedKFold(n_splits=cfg.folds, n_repeats=cfg.repeats,
                                 random_state=cfg.seed)
    splits = list(cv.split(X, y))
    results = Parallel(n_jobs=a.n_jobs)(
        delayed(run_fold)(i, tr, te, X, y, cfg) for i, (tr, te) in enumerate(splits))

    res = pd.DataFrame([r for rows, _, _ in results for r in rows])
    hist = pd.DataFrame([h for _, hs, _ in results for h in hs])
    diag = pd.DataFrame([d for _, _, ds in results for d in ds])

    res.to_csv(os.path.join(a.out, "fold_results.csv"), index=False)
    diag.to_csv(os.path.join(a.out, "pso_vs_grid.csv"), index=False)
    pd.DataFrame([dict(fold_id=h.fold_id, variant=h.variant, iter=i, gbest=v)
                  for h in hist.itertuples() for i, v in enumerate(h.hist)]
                 ).to_csv(os.path.join(a.out, "pso_history.csv"), index=False)

    summ = make_summary(res, cfg)
    summ.to_csv(os.path.join(a.out, "summary.csv"))
    tests = paired_tests(res, cfg)
    tests.to_csv(os.path.join(a.out, "tests.csv"), index=False)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    make_plots(res, hist, cfg, a.out)

    show = ["deskripsi", "gmean", "gmean_sd", "sens", "spec", "f1", "auc",
            f"cost_c{cfg.cost_ratio:g}", "FN", "FP"]
    md = ["# Ringkasan eksperimen", "",
          f"Fold luar: {cfg.folds} x {cfg.repeats} ulangan = {len(splits)} fold. "
          f"Tujuan optimasi: {cfg.objective}"
          + (f" (FN:FP = {cfg.cost_ratio:g}:1)" if cfg.objective == "cost" else "") + ".", "",
          "## Rata-rata antar fold luar", "", to_markdown(summ[show]), "",
          "## PSO vs grid pada ambang (S4 vs S3)", "",
          f"Selisih fitness grid - PSO, rata-rata: {diag.pso_gap.mean():.5f}; "
          f"fitness PSO sudah optimal pada iterasi 0 di {(diag.pso_iter0_fit >= diag.pso_fit - 1e-12).sum()} "
          f"dari {len(diag)} fold.", "",
          "## Uji berpasangan", "", to_markdown(tests, "{:.4g}"), "",
          "Catatan: varian L memakai data uji untuk memilih ambang sehingga optimistik; "
          "jangan dilaporkan sebagai hasil model."]
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    pd.set_option("display.width", 200)
    print("\n" + summ[show].round(4).to_string())
    print("\nPSO vs grid (rata-rata): gap =", round(diag.pso_gap.mean(), 5))
    print(f"\nSemua keluaran ada di: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
