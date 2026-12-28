# Project UAS Pembelajaran Mesin — Prediksi Harga Sewa Kos / Hunian

Kelanjutan dari proyek UTS oleh **Kadek Aldi Pranata** (NIM: `2413231026`, S1 Informatika, UHN I Gusti Bagus Sugriwa Denpasar). Pipeline regresi harga sewa dengan anti-data leakage, 5-fold cross-validation, evaluasi multi-metrik, dan penyimpanan artefak.

- Repositori GitHub: https://github.com/aldiprnt/uas-pm-sewa-kos
- Presentasi (5 slide): `presentation/`
- Laporan PDF (2-3 halaman isi): `report/2413231026_Kadek Aldi Pranata_ProjectUAS_PM.pdf`

## Dataset
- Sumber: [House Rent Prediction Dataset (Kaggle)](https://www.kaggle.com/search?q=House+Rent+Prediction+Dataset)
- File mentah: `data/House_Rent_Dataset.csv`
- Keterbatasan: dataset tidak memiliki kolom jarak kampus langsung; fitur mengikuti `config.yaml` (`BHK`, `Size`, `Bathroom`, `Furnishing Status`, `City`).

## Reproducibility (`seed=42`)
- Seed `42` dipakai di `config.yaml` untuk `train_test_split` (80/20) dan 5-fold `KFold`.
- `SimpleImputer`, `StandardScaler`, dan `OneHotEncoder` (`sparse_output=False`) berada di `Pipeline` & `ColumnTransformer` (di-`fit` hanya pada data `train`).

## Cara Menjalankan
1. Masuk ke folder `uas-pm-sewa-kos`.
2. Instal dependensi: `pip install -r requirements.txt`
3. Jalankan training & evaluasi: `python src/train_eval.py`
4. Cek artefak di `artifacts/`: `model_pipeline.joblib`, `metrics.json`, `sample_predictions.csv`.

## Hasil Evaluasi (`seed=42`)
| Model | CV MAE (5-Fold) | Test MAE | Test RMSE | Test R2 |
| :--- | :---: | :---: | :---: | :---: |
| LinearRegression (baseline) | 23,203.37 | 22,228.29 | 43,706.62 | 0.5207 |
| HistGradientBoosting (terbaik) | 15,000.83 | 14,174.86 | 40,878.11 | 0.5807 |

Model terbaik yang disimpan ke `artifacts/model_pipeline.joblib`: **HistGradientBoosting** (berdasarkan `test_mae` terendah).

## Struktur Folder
`src/train_eval.py`, `config.yaml`, `requirements.txt`, `data/`, `artifacts/`, `presentation/`, `report/`.

## Sumber & Penggunaan AI
Pustaka: Python, pandas, NumPy, scikit-learn, joblib, PyYAML. AI membantu penyusunan kerangka kode, draf dokumentasi, dan perapian format; seluruh kode, metrik, dan keterbatasan sudah diperiksa serta dipahami mandiri.
