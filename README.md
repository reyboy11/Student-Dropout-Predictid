
# 🎓 Student Dropout & Academic Success Prediction

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

## 📖 Deskripsi Proyek

Student Dropout & Academic Success Prediction merupakan proyek Machine Learning dalam domain pendidikan (Education) yang bertujuan untuk memprediksi status akademik mahasiswa berdasarkan karakteristik demografis, kondisi sosial ekonomi, informasi pendaftaran, dan performa akademik.

Proyek ini mengimplementasikan algoritma Logistic Regression dan Random Forest untuk melakukan klasifikasi status akademik mahasiswa. Model diintegrasikan ke dalam aplikasi berbasis web menggunakan Streamlit agar dapat digunakan secara interaktif.

## 🌐 Live Demo

🔗 **https://student-dropout-predictid-nqyywrqrhptytyapjvqspi.streamlit.app/:** Coming Soon

## 🎯 Tujuan Proyek

- Mengidentifikasi status akademik mahasiswa menggunakan Machine Learning.
- Menerapkan preprocessing pada data tabular.
- Membandingkan performa algoritma klasifikasi.
- Mengevaluasi model menggunakan berbagai metrik evaluasi.
- Mengintegrasikan model ke dalam aplikasi berbasis web.

## 📊 Dataset

Dataset yang digunakan adalah **Predict Students' Dropout and Academic Success** yang diperoleh dari UCI Machine Learning Repository.

| Informasi | Keterangan |
|---|---|
| Domain | Education |
| Tipe Data | Tabular |
| Jumlah Data | 4.424 |
| Jumlah Fitur | 36 |
| Jumlah Kelas | 3 |
| Data Training | 3.539 |
| Data Testing | 885 |
| Rasio Pembagian | 80:20 |

### Kelas Target

| Kelas | Deskripsi |
|---|---|
| Dropout | Mahasiswa yang berhenti menempuh pendidikan |
| Enrolled | Mahasiswa yang masih terdaftar aktif |
| Graduate | Mahasiswa yang telah menyelesaikan pendidikan |

🔗 **Sumber Dataset:**

https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

## 🧠 Algoritma Machine Learning

### 1. Logistic Regression

Algoritma klasifikasi yang digunakan untuk memperkirakan probabilitas keanggotaan suatu data terhadap kelas target berdasarkan fitur masukan.

### 2. Random Forest

Algoritma ensemble learning yang menggabungkan sejumlah Decision Tree untuk menghasilkan prediksi klasifikasi.

## ⚙️ Alur Pengembangan

```mermaid
graph TD
    A[Dataset] --> B[Exploratory Data Analysis]
    B --> C[Feature Identification]
    C --> D[Data Splitting]
    D --> E[Data Preprocessing]
    E --> F[Model Training]
    F --> G[Logistic Regression]
    F --> H[Random Forest]
    G --> I[Cross Validation]
    H --> I
    I --> J[Model Evaluation]
    J --> K[Model Integration]
    K --> L[Streamlit Application]
```

## 🔄 Data Preprocessing

Tahapan preprocessing dilakukan menggunakan Scikit-Learn Pipeline untuk menjaga konsistensi transformasi data selama pelatihan dan prediksi.

| Teknik | Jumlah Fitur |
|---|---:|
| One-Hot Encoding | 9 |
| Binary Passthrough | 8 |
| StandardScaler | 19 |
| **Total** | **36** |

## 📈 Hasil Evaluasi Model

Evaluasi dilakukan menggunakan metode **5-Fold Stratified Cross Validation**.

| Model | Accuracy | F1 Macro | F1 Weighted |
|---|---:|---:|---:|
| Logistic Regression | 75,13% | 0,7095 | 0,7591 |
| Random Forest | 77,22% | 0,7204 | 0,7706 |

Berdasarkan hasil cross-validation, Random Forest memperoleh nilai F1 Macro tertinggi sebesar 0,7204.

### Hasil Pengujian Random Forest

| Metrik | Hasil |
|---|---:|
| Accuracy | 76,16% |
| Precision Macro | 71,19% |
| Recall Macro | 70,40% |
| F1 Macro | 70,64% |
| F1 Weighted | 76,20% |

### Classification Report

| Kelas | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Dropout | 82,26% | 71,83% | 76,69% |
| Enrolled | 48,24% | 51,57% | 49,85% |
| Graduate | 83,08% | 87,78% | 85,37% |

### Confusion Matrix

![Confusion Matrix](models/confusion_matrix.png)

## 🚀 Fitur Aplikasi

- **Single Prediction** — Melakukan prediksi status akademik satu mahasiswa.
- **Batch Prediction** — Melakukan prediksi banyak mahasiswa melalui file CSV.
- **Prediction Probability** — Menampilkan estimasi probabilitas setiap kelas.
- **Data Validation** — Memeriksa kesesuaian data masukan.
- **Download Results** — Mengunduh hasil prediksi dalam format CSV.
- **Interactive Interface** — Antarmuka berbasis Streamlit.

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| Pandas | Pengolahan data |
| NumPy | Komputasi numerik |
| Scikit-Learn | Pengembangan model |
| Matplotlib | Visualisasi data |
| Seaborn | Visualisasi statistik |
| Joblib | Penyimpanan model |
| Streamlit | Pengembangan aplikasi web |
| Jupyter Notebook | Eksperimen Machine Learning |
| GitHub | Version control |

## 📁 Struktur Repository

```text
Student_Dropout_Prediction/
│
├── data/
│   └── student_dropout.csv
│
├── models/
│   ├── best_model.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── classification_report.csv
│   ├── cross_validation_results.csv
│   └── confusion_matrix.png
│
├── notebooks/
│   └── student_dropout.ipynb
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 💻 Cara Menjalankan Aplikasi

### 1. Clone Repository

```bash
git clone URL_REPOSITORY
cd Student_Dropout_Prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Jalankan Aplikasi

```bash
python -m streamlit run app.py
```

Aplikasi dapat diakses melalui:

```text
http://localhost:8501
```

## ⚠️ Keterbatasan Proyek

Dataset yang digunakan memiliki 4.424 observasi. Jumlah tersebut masih berada di bawah ketentuan minimal 50.000 observasi apabila persyaratan tersebut diterapkan pada proyek ini.

Model juga menggunakan informasi akademik semester pertama dan kedua sehingga hasil prediksi tidak dapat langsung diinterpretasikan sebagai prediksi dini sejak mahasiswa pertama kali memasuki perguruan tinggi.

Hasil prediksi merupakan estimasi berbasis Machine Learning dan tidak dimaksudkan sebagai satu-satunya dasar pengambilan keputusan akademik.

## 📝 Kesimpulan

Proyek ini mengimplementasikan tahapan pengembangan Machine Learning mulai dari pengolahan dataset, preprocessing, pelatihan model, evaluasi, hingga integrasi model ke dalam aplikasi Streamlit.

Hasil eksperimen menunjukkan bahwa Machine Learning dapat dimanfaatkan untuk mengklasifikasikan status akademik mahasiswa berdasarkan karakteristik dan informasi akademik yang tersedia.

---

<div align="center">

### 🎓 Student Dropout & Academic Success Prediction

**Machine Learning | Education | Predictive Analytics**

Developed for Machine Learning Final Project

</div>
