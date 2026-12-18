# Optimasi ambang keputusan berbasis biaya pada stacking ensemble untuk prediksi dini dropout mahasiswa

Kode dan keluaran eksperimen untuk naskah: *[judul final dan tautan paper diisi setelah terbit]*.

Eksperimen ini membandingkan stacking ensemble (Random Forest + SVM-RBF, meta-learner regresi logistik) dengan bobot kelas dan pemilihan ambang keputusan berbasis biaya kesalahan klasifikasi (FN lebih mahal daripada FP). Ambang dipilih dengan grid atau Particle Swarm Optimization (PSO) dari prediksi *out-of-fold* data latih, tidak pernah dari data uji. Evaluasi memakai CV berulang 5-fold x 3 ulangan (15 fold luar) dan uji t berpasangan terkoreksi Nadeau-Bengio.

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `eksperimen_dropout.py` | Eksperimen utama: varian B1-B3 (model tunggal), S0-S6 (stacking, bobot, grid, PSO, SMOTE), dan L (diagnostik kebocoran, ambang dipilih di data uji) |
| `analisis_lanjutan.py` | Sensitivitas rasio biaya FN:FP (1, 2, 3, 5, 10) dan skenario fitur dini E0, E1, E2 |
| `ringkas_lanjutan.py` | Meringkas keluaran `analisis_lanjutan.py` menjadi tabel biaya dan uji berpasangan |
| `hasil/utama/` | Keluaran eksperimen utama (biaya 3:1): `fold_results.csv`, `summary.csv`, `tests.csv`, `pso_history.csv`, `pso_vs_grid.csv`, `config.json`, `summary.md`, `comparison.png`, `convergence.png` |
| `hasil/lanjutan/` | Keluaran analisis lanjutan: `lanjutan_fold.csv`, `biaya_per_rasio.csv`, `uji_lanjutan.csv`, `uji_skenario.csv` |
| `requirements.txt` | Versi pustaka yang dipakai |

## Data

Data **tidak disertakan**. Unduh dari UCI Machine Learning Repository:
*Predict Students' Dropout and Academic Success* (ID 697), https://archive.ics.uci.edu/dataset/697, DOI [10.24432/C5MC89](https://doi.org/10.24432/C5MC89), lisensi CC BY 4.0.

Simpan sebagai `data.csv` (pemisah titik koma, 4.424 baris, kolom target `Target`) di folder yang sama dengan skrip. Kelas `Enrolled` dibuang, sehingga tersisa 3.630 baris (Graduate 2.209, Dropout 1.421) untuk klasifikasi biner.

Sumber data: Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting student dropout and academic success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146

## Instalasi

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Diuji dengan Python 3.13. Implementasi SMOTE ada di dalam skrip, jadi `imbalanced-learn` tidak diperlukan.

## Menjalankan

Uji cepat (3 fold, model kecil, sekitar satu menit pada 2 CPU; hasilnya hanya untuk memastikan skrip jalan):

```
python eksperimen_dropout.py --data data.csv --out hasil_eksperimen --quick
```

Eksperimen utama seperti di paper (rasio biaya 3:1, 5-fold x 3 ulangan, 200 pohon, swarm 12, 20 iterasi):

```
python eksperimen_dropout.py --data data.csv --out hasil_cost --objective cost --cost-ratio 3 --n-jobs 2
```

Analisis lanjutan lalu ringkasannya:

```
python analisis_lanjutan.py --data data.csv --out hasil_lanjutan --n-jobs 2
python ringkas_lanjutan.py --dir hasil_lanjutan
```

Perkiraan waktu pada 2 CPU: eksperimen utama 20-30 menit, analisis lanjutan 15-20 menit. Gunakan `--n-jobs` sesuai jumlah CPU Anda.

## Hasil ringkas (biaya per sampel, FN:FP = 3:1, fitur lengkap, rata-rata 15 fold)

| Varian | Biaya |
|---|---|
| S0 stacking, tanpa bobot, ambang 0,5 | 0,2073 |
| S1 stacking, bobot balanced, ambang 0,5 | 0,1912 |
| S3 bobot balanced + ambang grid | 0,1870 |
| S4 bobot balanced + ambang PSO | 0,1867 |
| S5 PSO untuk bobot dan ambang | 0,1871 |
| S6 SMOTE | 0,2006 |
| L (bocor, ambang dari data uji; hanya diagnostik) | 0,1759 |

PSO setara dengan pencarian grid (S4 vs S3: selisih -0,0003, p = 0,833). Manfaat berasal dari pergeseran ambang, bukan dari PSO. Rincian lengkap ada di `hasil/utama/summary.md` dan `tests.csv`.

## Catatan reproduksibilitas

- Seed 42 (`--seed`); konfigurasi tercatat di `hasil/utama/config.json`.
- Hasil dapat berbeda sampai sekitar 0,002 antar-eksekusi karena urutan kolom dan versi pustaka.
- Nilai bobot kelas pada S5 dibulatkan ke kelipatan 0,5 pada skala log2 (`--r-step`) agar pelatihan bisa di-*cache*.
- Rasio biaya 1:1 sampai 10:1 adalah rentang asumsi, belum diturunkan dari data kebijakan institusi.
- Fitur skenario E0 masih memuat `Tuition fees up to date`, `Debtor`, dan `Scholarship holder`, yang nilainya bisa berubah setelah pendaftaran.

## Cara mengutip

*[Isi setelah paper terbit.]* Penulis: Indra Nurman, Edo Yudhistira, Gandung Triyono. Jika memakai data, kutip juga Realinho dkk. (2022) di atas.

## Lisensi

Kode: MIT (lihat `LICENSE`). Data: CC BY 4.0 dari pemilik data asli.
