# Klasifikasi Jenis Anggur dari Analisis Kimia (Kasus 1)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1PeQg1Q4fVrduZo-bpgR5MkPuB5PrxNEW)

Proyek *machine learning* untuk mengklasifikasikan kultivar anggur (**Kultivar A**, **Kultivar B**, dan **Kultivar C**) berdasarkan 13 parameter analisis kimia menggunakan `scikit-learn` *pipeline*, artefak `joblib`, aplikasi interaktif `Streamlit`, dan notebook `Google Colab`.

## Penentuan Kasus & Dataset (NIM Modulo 10)

Pemilihan kasus/dataset **Wine** (`data/wine.csv`) ditentukan berdasarkan perhitungan jumlah digit NIM (`23552011318`) di-modulo 10:

* **Jumlah digit NIM:** 2 + 3 + 5 + 5 + 2 + 0 + 1 + 1 + 3 + 1 + 8 = 31
* **Hasil modulo 10:** 31 mod 10 = 1

Berdasarkan perhitungan tersebut, proyek ini menggunakan dataset **Wine** (`data/wine.csv`).

## Struktur Proyek

```text
.
├── data/
│   └── wine.csv                      # Dataset analisis kimia anggur (178 baris × 14 kolom)
├── models/
│   └── wine_cultivar_model.joblib    # Pipeline model terbaik beserta metadata (dibuat saat latih.py dijalankan)
├── app.py                            # Aplikasi web Streamlit (prediksi + probabilitas + metrik evaluasi)
├── cloudflared                       # Binary tunnel untuk menjalankan Streamlit di Google Colab
├── fitur.py                          # Modul feature engineering (fungsi fe_wine)
├── latih.py                          # Skrip split train/test, CV, evaluasi test, & simpan model
└── README.md
```

## Ringkasan Metodologi & Aturan

* **Audit & Feature Engineering (`fitur.py`)**
  * Dataset `data/wine.csv` terdiri dari 178 sampel tanpa *missing value* maupun baris duplikat, dengan 13 fitur kimia kontinu (`float64`) dan target `kultivar` (`object`).
  * Pembagian data `train` (80%, 142 sampel) dan `test` (20%, 36 sampel) secara terstratifikasi dilakukan **terlebih dahulu** sebelum *feature engineering*, imputasi, dan *scaling* untuk mencegah *data leakage*.
  * Dibentuk 3 fitur rasio dari pasangan fitur kimia yang saling terkait (`rasio_flavanoid_fenol`, `rasio_od280_flavanoid`, dan `rasio_proline_alkohol`), sementara seluruh 13 fitur asli tetap dipertahankan karena tidak terdapat kolom ID, redundansi identik, maupun kebocoran data.
* **Pelatihan & Evaluasi (`latih.py`)**
  * Membandingkan **Logistic Regression** dan **Random Forest** di dalam `Pipeline` (`SimpleImputer` + `StandardScaler` + classifier) menggunakan **5-Fold Stratified Cross-Validation** pada data `train`.
  * *Scaling* dihitung dari statistik data `train` saja di dalam *pipeline* karena rentang skala fitur sangat bervariasi.
  * Evaluasi pada data `test` dilakukan **satu kali** menggunakan metrik *multiclass* (**Accuracy**, **Macro-Precision**, **Macro-Recall**, **Macro-F1**, dan *confusion matrix*).
* **Deployment (`models/*.joblib` & `app.py`)**
  * Pipeline terpilih beserta metadata (`model_name`, `classes`, `feature_columns`, `train_medians`, dan ringkasan evaluasi) disimpan ke `models/wine_cultivar_model.joblib`.
  * Aplikasi Streamlit (`app.py`) menerima input 13 parameter kimia mentah, menghitung fitur rasio, serta menampilkan hasil prediksi, probabilitas tiap kultivar, dan metrik evaluasi.

## Ringkasan Hasil Evaluasi

| Model | CV Accuracy Mean | CV Macro-F1 Mean | Test Accuracy | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.9788 | 0.9786 | — | — |
| **Random Forest** | **0.9791** | **0.9789** | **1.0000** | **1.0000** |

## Cara Menjalankan

### 1. Instalasi Dependensi

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

### 2. Pelatihan Model & Pembuatan Artefak `.joblib`

```bash
python latih.py
```

### 3. Menjalankan Aplikasi Streamlit

```bash
streamlit run app.py
```

## Catatan Penggunaan di Google Colab

* Gunakan notebook Google Colab untuk menjalankan proses eksplorasi, pelatihan model (`latih.py`), dan meluncurkan `app.py` melalui `cloudflared` tunnel.
* Pastikan seluruh *path* bersifat relatif (`data/wine.csv`, `models/wine_cultivar_model.joblib`) dan tidak menyimpan kredensial maupun *token* rahasia di dalam kode.
