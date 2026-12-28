
# 🎓 Student Dropout & Academic Success Prediction

**Klasifikasi status akademik mahasiswa menggunakan Machine Learning dan Deep Learning dengan aplikasi prediksi berbasis Streamlit.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://student-dropout-predictid-nqyywrqrhptytyapjvqspi.streamlit.app/)

## 🌐 Live Demo

**[🚀 Buka Aplikasi Student Dropout Prediction](https://student-dropout-predictid-nqyywrqrhptytyapjvqspi.streamlit.app/)**

Aplikasi mendukung prediksi satu mahasiswa (*single prediction*) dan prediksi banyak mahasiswa melalui unggahan CSV (*batch prediction*). Aplikasi saat ini menggunakan model dari `models/best_model.pkl`. Model ANN merupakan eksperimen terpisah dan **belum diintegrasikan ke aplikasi Streamlit**.

## 📖 Deskripsi Proyek

Proyek ini mengembangkan sistem klasifikasi untuk memperkirakan status akademik mahasiswa berdasarkan informasi demografis, sosial ekonomi, riwayat pendaftaran, dan capaian akademik. Terdapat tiga kategori prediksi, yaitu **Dropout**, **Enrolled**, dan **Graduate**.

Eksperimen membandingkan dua algoritma Machine Learning konvensional, **Logistic Regression** dan **Random Forest**, dengan satu pendekatan Deep Learning, **Artificial Neural Network (ANN)**. Model dievaluasi dengan pembagian data terstratifikasi serta *Stratified 5-Fold Cross Validation*. Aplikasi Streamlit disediakan sebagai demonstrasi pemanfaatan model terlatih.

## 🎯 Tujuan

- Mengolah dataset pendidikan berbentuk tabular untuk klasifikasi multikelas.
- Menerapkan preprocessing sesuai karakteristik fitur.
- Melatih dan membandingkan Logistic Regression, Random Forest, serta ANN.
- Mengevaluasi model menggunakan Accuracy, F1 Macro, F1 Weighted, Classification Report, dan Confusion Matrix.
- Menyediakan antarmuka prediksi melalui Streamlit.

## 📊 Dataset

Dataset yang digunakan adalah **[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)** dari UCI Machine Learning Repository.

| Informasi | Keterangan |
|---|---|
| Domain | Education |
| Jenis data | Tabular |
| Jumlah observasi | 4.424 mahasiswa |
| Jumlah fitur awal | 36 |
| Target | 3 kelas |
| Training | 3.539 observasi (80%) |
| Testing | 885 observasi (20%) |
| Pembagian | Stratified, `random_state=42` |

### Kelas Target

| Kelas | Deskripsi |
|---|---|
| `Dropout` | Mahasiswa yang tidak melanjutkan studi hingga lulus |
| `Enrolled` | Mahasiswa yang masih terdaftar |
| `Graduate` | Mahasiswa yang telah menyelesaikan studi |

Dataset memuat informasi akademik semester pertama dan kedua. Karena itu, prediksi tidak dapat dianggap sebagai deteksi sejak hari pertama mahasiswa masuk perguruan tinggi.

## 🔄 Metodologi

```mermaid
flowchart TD
    A[Dataset UCI] --> B[Exploratory Data Analysis]
    B --> C[Identifikasi 36 Fitur]
    C --> D[Stratified Train-Test Split 80:20]
    D --> E[Preprocessing]
    E --> F[Logistic Regression]
    E --> G[Random Forest]
    E --> H[ANN Deep Learning]
    F --> I[Stratified 5-Fold Cross Validation]
    G --> I
    H --> I
    I --> J[Perbandingan dan Evaluasi]
    J --> K[Model Klasik Tersimpan dalam best_model.pkl]
    K --> L[Streamlit]
```

### Data Preprocessing

Preprocessing disusun menggunakan `ColumnTransformer` dari Scikit-learn.

| Kelompok fitur | Jumlah fitur awal | Teknik |
|---|---:|---|
| Kategorikal nominal | 9 | One-Hot Encoding |
| Biner | 8 | Passthrough |
| Numerik | 19 | StandardScaler |
| **Total** | **36** | |

Jumlah kolom hasil transformasi dapat melebihi 36 karena proses One-Hot Encoding. Pada ANN, hasil transformasi juga dikonversi ke array numerik yang kompatibel dengan Keras.

## 🧠 Model yang Digunakan

### 1. Logistic Regression

Algoritma klasifikasi linear yang memperkirakan probabilitas kelas dari fitur masukan. Implementasi menggunakan `max_iter=2000` dan `class_weight="balanced"`.

### 2. Random Forest

Algoritma *ensemble* berbasis kumpulan Decision Tree. Implementasi menggunakan `n_estimators=300`, `class_weight="balanced"`, dan `random_state=42`.

### 3. Artificial Neural Network (ANN) — Deep Learning

Model jaringan saraf *feedforward* dibangun dengan TensorFlow/Keras. Arsitektur eksperimen:

```text
Input (fitur setelah preprocessing)
  ↓
Dense (128 neuron, ReLU)
  ↓
Dropout (0.30)
  ↓
Dense (64 neuron, ReLU)
  ↓
Dropout (0.20)
  ↓
Dense (32 neuron, ReLU)
  ↓
Dense (3 neuron, Softmax)
```

Konfigurasi pelatihan ANN mencakup optimizer **Adam**, loss **Sparse Categorical Crossentropy**, `batch_size=32`, maksimum 100 epoch saat pemilihan epoch, `EarlyStopping`, dan pembobotan kelas. Eksperimen ANN juga menggunakan 5-fold cross-validation dengan validasi internal terpisah untuk *early stopping*.

## 📈 Hasil Evaluasi

### Perbandingan Tiga Model — Cross Validation

Nilai berikut berasal dari berkas [`models/cross_validation_three_models.csv`](models/cross_validation_three_models.csv), yang mencatat eksperimen perbandingan tiga model terbaru.

| Model | Accuracy CV | F1 Macro CV | F1 Weighted CV |
|---|---:|---:|---:|
| Logistic Regression | 75,13% | **0,7095** | 0,7591 |
| ANN (Deep Learning) | 75,84% | 0,7068 | **0,7607** |
| Random Forest | **77,20%** | 0,6800 | 0,7505 |

**Interpretasi:** Random Forest memperoleh Accuracy CV tertinggi, sedangkan Logistic Regression memperoleh F1 Macro CV tertinggi pada tabel eksperimen tiga model. F1 Macro penting karena memberikan bobot yang sama terhadap seluruh kelas saat distribusi kelas tidak seimbang.

**Catatan konsistensi eksperimen:** Berkas evaluasi lama untuk dua model pernah mencatat F1 Macro CV Random Forest sebesar **0,7204**, berbeda dari **0,6800** pada tabel tiga model. Perbedaan ini belum ditelusuri sepenuhnya sehingga keduanya tidak boleh disajikan sebagai hasil eksperimen yang identik. Nilai pada tabel di atas mengikuti CSV tiga model yang diunggah terakhir.

### Evaluasi Data Testing dari Eksperimen Awal

Pada pengujian Random Forest yang tersimpan dalam notebook awal, diperoleh:

| Metrik | Nilai |
|---|---:|
| Accuracy | 76,16% |
| Precision Macro | 0,7119 |
| Recall Macro | 0,7040 |
| F1 Macro | 0,7064 |
| F1 Weighted | 0,7620 |

Hasil testing ini berasal dari **eksperimen awal model Random Forest**, bukan dari ANN dan bukan pengukuran ulang ketiga model.

![Confusion Matrix Model Awal](models/confusion_matrix.png)

## 🚀 Fitur Aplikasi Streamlit

- **Single Prediction:** mengisi karakteristik mahasiswa dan memperoleh satu prediksi status akademik.
- **Prediction Probability:** melihat estimasi probabilitas untuk tiga kelas.
- **Batch Prediction:** mengunggah data banyak mahasiswa dalam format CSV.
- **Validasi input:** memeriksa kelengkapan kolom dan nilai data.
- **Download Results:** mengunduh hasil batch prediction beserta probabilitas kelas.

**Format batch CSV:** gunakan pemisah titik koma (`;`) dengan 36 kolom fitur yang sesuai dengan dataset. File contoh dapat dibuat berdasarkan header fitur pada `data/student_dropout.csv`, tanpa kolom `Target`.

## 🛠️ Teknologi

| Teknologi | Penggunaan |
|---|---|
| Python | Bahasa pemrograman |
| Pandas dan NumPy | Pengolahan dan komputasi data |
| Scikit-learn | Preprocessing, Logistic Regression, Random Forest, evaluasi |
| TensorFlow / Keras | Model Deep Learning ANN |
| Matplotlib dan Seaborn | Visualisasi |
| Joblib | Penyimpanan model dan preprocessing |
| Jupyter Notebook | Eksperimen dan pelatihan |
| Streamlit | Aplikasi web |
| Git dan GitHub | Version control dan repository |

## 📁 Struktur Repository

```text
Student-Dropout-Predictid/
├── data/
│   └── student_dropout.csv
├── models/
│   ├── best_model.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── ann_model.keras
│   ├── ann_preprocessing.pkl
│   ├── cross_validation_results.csv
│   ├── cross_validation_three_models.csv
│   ├── classification_report.csv
│   └── confusion_matrix.png
├── notebooks/
│   ├── student_dropout.ipynb
│   └── student_dropout_with_ann.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 💻 Cara Menjalankan Aplikasi Secara Lokal

### 1. Clone repository

```bash
git clone https://github.com/reyboy11/Student-Dropout-Predictid.git
cd Student-Dropout-Predictid
```

### 2. Install dependensi aplikasi

```bash
python -m pip install -r requirements.txt
```

### 3. Jalankan Streamlit

```bash
python -m streamlit run app.py
```

Buka alamat `http://localhost:8501` pada browser.

### Menjalankan Eksperimen ANN

Eksperimen ANN tersedia pada [`notebooks/student_dropout_with_ann.ipynb`](notebooks/student_dropout_with_ann.ipynb). Gunakan **virtual environment terpisah dengan Python 3.11** dan install TensorFlow/Keras, Scikit-learn, NumPy, Pandas, Matplotlib, Seaborn, `ucimlrepo`, Joblib, dan Jupyter/ipykernel.

> `requirements.txt` di repository saat ini ditujukan untuk aplikasi Streamlit dan **belum menyertakan TensorFlow**. Jangan menambahkan TensorFlow ke environment deployment hanya untuk menjalankan model ANN yang belum diintegrasikan.

## ⚠️ Keterbatasan

1. Dataset memiliki 4.424 observasi, sehingga **belum memenuhi persyaratan minimal 50.000 baris** apabila persyaratan tersebut diterapkan pada tugas.
2. Proporsi kelas tidak seimbang. Accuracy saja tidak cukup untuk menilai kualitas prediksi setiap kelas.
3. Prediksi memanfaatkan capaian akademik semester pertama dan kedua, sehingga bukan prediksi pada saat awal pendaftaran semata.
4. Perbedaan hasil cross-validation Random Forest pada dua versi eksperimen masih perlu diperiksa.
5. Prediksi model merupakan estimasi statistik dan tidak digunakan sebagai satu-satunya dasar keputusan akademik.

## 📝 Kesimpulan

Proyek ini mengimplementasikan alur klasifikasi tabular mulai dari pengambilan data, eksplorasi, preprocessing, pelatihan, evaluasi, penyimpanan model, hingga demonstrasi aplikasi. Penambahan ANN menunjukkan penerapan Deep Learning dan memungkinkan perbandingan dengan algoritma Machine Learning konvensional. Berdasarkan CSV perbandingan terbaru, belum ada satu model yang unggul pada seluruh metrik.

## 🔗 Referensi

- [UCI Machine Learning Repository — Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Student Dropout & Academic Success Prediction**  
*Machine Learning · Deep Learning · Education · Streamlit*
