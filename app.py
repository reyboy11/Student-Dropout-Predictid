
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Prediksi Status Akademik Mahasiswa",
    page_icon="🎓",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

ANN_PATH = ROOT / "models" / "ann_model.keras"
PREP_PATH = ROOT / "models" / "ann_preprocessing.pkl"
DATA_PATH = ROOT / "data" / "student_dropout.csv"


# ==========================================
# 2. LOAD MODEL ANN
# ==========================================

@st.cache_resource
def load_ann():
    model = tf.keras.models.load_model(
        ANN_PATH,
        compile=False
    )

    bundle = joblib.load(PREP_PATH)

    return (
        model,
        bundle["preprocessor"],
        bundle["label_encoder"],
        list(bundle["feature_columns"])
    )


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


try:
    model, preprocessor, label_encoder, feature_columns = load_ann()
    reference_df = load_dataset()

    reference_X = reference_df.drop(
        columns=["Target"],
        errors="ignore"
    )

    reference_X.columns = (
        reference_X.columns.astype(str).str.strip()
    )

    missing = [
        col for col in feature_columns
        if col not in reference_X.columns
    ]

    if missing:
        raise ValueError(f"Fitur tidak ditemukan: {missing}")

    reference_X = reference_X[feature_columns]

except Exception as e:
    st.error(f"Gagal memuat ANN atau dataset: {e}")
    st.stop()


# ==========================================
# 3. FUNGSI PREDIKSI ANN
# ==========================================

def predict_ann(data):

    X = preprocessor.transform(
        data[feature_columns]
    )

    if hasattr(X, "toarray"):
        X = X.toarray()

    X = np.asarray(X, dtype=np.float32)

    probabilities = model.predict(
        X,
        verbose=0
    )

    predictions = label_encoder.inverse_transform(
        np.argmax(probabilities, axis=1)
    )

    return predictions, probabilities


# ==========================================
# 4. KELOMPOK FITUR
# ==========================================

categorical_features = [
    "Marital Status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation"
]

binary_features = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International"
]


# ==========================================
# 5. TERJEMAHAN 36 FITUR
# ==========================================

LABEL_ID = {
    "Marital Status": "Status Pernikahan",
    "Application mode": "Jalur Pendaftaran",
    "Application order": "Urutan Pilihan Program Studi",
    "Course": "Program Studi",
    "Daytime/evening attendance": "Waktu Perkuliahan",
    "Previous qualification": "Pendidikan Sebelumnya",
    "Previous qualification (grade)": "Nilai Pendidikan Sebelumnya (0-200)",
    "Nacionality": "Kewarganegaraan",
    "Mother's qualification": "Pendidikan Terakhir Ibu",
    "Father's qualification": "Pendidikan Terakhir Ayah",
    "Mother's occupation": "Pekerjaan Ibu",
    "Father's occupation": "Pekerjaan Ayah",
    "Admission grade": "Nilai Seleksi Masuk (0-200)",
    "Displaced": "Status Pindah Domisili",
    "Educational special needs": "Kebutuhan Pendidikan Khusus",
    "Debtor": "Memiliki Tunggakan",
    "Tuition fees up to date": "Pembayaran Kuliah Lancar",
    "Gender": "Jenis Kelamin",
    "Scholarship holder": "Penerima Beasiswa",
    "Age at enrollment": "Usia Saat Masuk Kuliah",
    "International": "Mahasiswa Internasional",

    "Curricular units 1st sem (credited)":
        "Semester 1 - Kredit Mata Kuliah Diakui",
    "Curricular units 1st sem (enrolled)":
        "Semester 1 - Mata Kuliah Diambil",
    "Curricular units 1st sem (evaluations)":
        "Semester 1 - Jumlah Evaluasi",
    "Curricular units 1st sem (approved)":
        "Semester 1 - Mata Kuliah Lulus",
    "Curricular units 1st sem (grade)":
        "Semester 1 - Rata-rata Nilai (0-20)",
    "Curricular units 1st sem (without evaluations)":
        "Semester 1 - Tanpa Evaluasi",

    "Curricular units 2nd sem (credited)":
        "Semester 2 - Kredit Mata Kuliah Diakui",
    "Curricular units 2nd sem (enrolled)":
        "Semester 2 - Mata Kuliah Diambil",
    "Curricular units 2nd sem (evaluations)":
        "Semester 2 - Jumlah Evaluasi",
    "Curricular units 2nd sem (approved)":
        "Semester 2 - Mata Kuliah Lulus",
    "Curricular units 2nd sem (grade)":
        "Semester 2 - Rata-rata Nilai (0-20)",
    "Curricular units 2nd sem (without evaluations)":
        "Semester 2 - Tanpa Evaluasi",

    "Unemployment rate": "Tingkat Pengangguran (%)",
    "Inflation rate": "Tingkat Inflasi (%)",
    "GDP": "Indikator PDB"
}


# ==========================================
# 6. ARTI KODE KATEGORI
# ==========================================

pendidikan_ortu = {
    1: "Pendidikan Menengah / SMA",
    2: "Sarjana",
    3: "Gelar Pendidikan Tinggi",
    4: "Magister",
    5: "Doktor",
    6: "Pernah Mengikuti Pendidikan Tinggi",
    9: "Kelas 12 Tidak Selesai",
    10: "Kelas 11 Tidak Selesai",
    11: "Kelas 7 Sistem Lama",
    12: "Pendidikan Kelas 11 Lainnya",
    14: "Kelas 10",
    19: "Pendidikan Dasar Siklus Ketiga",
    22: "Pendidikan Teknik Profesional",
    26: "Kelas 7",
    27: "Pendidikan Menengah Siklus Kedua",
    29: "Kelas 9 Tidak Selesai",
    30: "Kelas 8",
    34: "Tidak Diketahui",
    35: "Tidak Dapat Membaca dan Menulis",
    36: "Dapat Membaca, Pendidikan Dasar Belum Selesai",
    37: "Pendidikan Dasar Siklus Pertama",
    38: "Pendidikan Dasar Siklus Kedua",
    39: "Spesialisasi Teknologi",
    40: "Pendidikan Tinggi Siklus Pertama",
    41: "Studi Tinggi Spesialis",
    42: "Pendidikan Teknik Tinggi Profesional",
    43: "Magister Siklus Kedua",
    44: "Doktor Siklus Ketiga"
}

pekerjaan_ortu = {
    0: "Pelajar / Mahasiswa",
    1: "Pimpinan dan Manajer",
    2: "Tenaga Profesional",
    3: "Teknisi dan Tenaga Menengah",
    4: "Staf Administrasi",
    5: "Pekerja Layanan dan Penjualan",
    6: "Petani dan Pekerja Pertanian Terampil",
    7: "Pekerja Terampil Industri dan Konstruksi",
    8: "Operator Mesin",
    9: "Pekerja Tidak Terampil",
    10: "Anggota Militer",
    90: "Situasi Pekerjaan Lain",
    99: "Tidak Tercatat",
    122: "Tenaga Kesehatan Profesional",
    123: "Guru",
    125: "Tenaga Profesional Teknologi Informasi",
    131: "Teknisi Sains dan Teknik",
    132: "Teknisi Bidang Kesehatan",
    141: "Staf Kantor dan Sekretaris",
    143: "Staf Data dan Keuangan",
    151: "Pekerja Layanan Pribadi",
    152: "Tenaga Penjualan",
    153: "Pekerja Perawatan Pribadi",
    171: "Pekerja Konstruksi Terampil",
    191: "Petugas Kebersihan",
    192: "Pekerja Pertanian Tidak Terampil",
    193: "Pekerja Industri dan Transportasi Tidak Terampil",
    194: "Asisten Penyiapan Makanan"
}

KATEGORI_ID = {
    "Marital Status": {
        1: "Belum Menikah",
        2: "Menikah",
        3: "Duda/Janda",
        4: "Bercerai",
        5: "Hidup Bersama",
        6: "Berpisah Secara Hukum"
    },

    "Application mode": {
        1: "Jalur Umum Tahap Pertama",
        2: "Jalur Peraturan 612/93",
        5: "Jalur Khusus Kepulauan Azores",
        7: "Pemegang Gelar Pendidikan Tinggi Lain",
        15: "Mahasiswa Internasional",
        16: "Jalur Khusus Kepulauan Madeira",
        17: "Jalur Umum Tahap Kedua",
        18: "Jalur Umum Tahap Ketiga",
        39: "Jalur Usia di Atas 23 Tahun",
        42: "Transfer",
        43: "Pindah Program Studi",
        44: "Lulusan Spesialisasi Teknologi",
        51: "Pindah Institusi / Program Studi",
        53: "Pemegang Diploma Program Singkat",
        57: "Pindah Institusi / Program Studi Internasional"
    },

    "Course": {
        33: "Teknologi Produksi Biofuel",
        171: "Desain Animasi dan Multimedia",
        8014: "Pelayanan Sosial - Kelas Malam",
        9003: "Agronomi",
        9070: "Desain Komunikasi",
        9085: "Keperawatan Hewan",
        9119: "Teknik Informatika",
        9130: "Budidaya dan Pengelolaan Kuda",
        9147: "Manajemen",
        9238: "Pelayanan Sosial",
        9254: "Pariwisata",
        9500: "Keperawatan",
        9556: "Kesehatan Gigi dan Mulut",
        9670: "Manajemen Periklanan dan Pemasaran",
        9773: "Jurnalistik dan Komunikasi",
        9853: "Pendidikan Dasar",
        9991: "Manajemen - Kelas Malam"
    },

    "Previous qualification": {
        1: "Pendidikan Menengah / SMA",
        2: "Sarjana",
        3: "Gelar Pendidikan Tinggi",
        4: "Magister",
        5: "Doktor",
        6: "Pernah Mengikuti Pendidikan Tinggi",
        9: "Kelas 12 Tidak Selesai",
        10: "Kelas 11 Tidak Selesai",
        12: "Pendidikan Kelas 11 Lainnya",
        14: "Kelas 10",
        15: "Kelas 10 Tidak Selesai",
        19: "Pendidikan Dasar Siklus Ketiga",
        38: "Pendidikan Dasar Siklus Kedua",
        39: "Spesialisasi Teknologi",
        40: "Pendidikan Tinggi Siklus Pertama",
        42: "Pendidikan Teknik Tinggi Profesional",
        43: "Magister Siklus Kedua"
    },

    "Nacionality": {
        1: "Portugal",
        2: "Jerman",
        6: "Spanyol",
        11: "Italia",
        13: "Belanda",
        14: "Inggris",
        17: "Lituania",
        21: "Angola",
        22: "Tanjung Verde",
        24: "Guinea",
        25: "Mozambik",
        26: "Sao Tome dan Principe",
        32: "Turki",
        41: "Brasil",
        62: "Rumania",
        100: "Moldova",
        101: "Meksiko",
        103: "Ukraina",
        105: "Rusia",
        108: "Kuba",
        109: "Kolombia"
    },

    "Mother's qualification": pendidikan_ortu,
    "Father's qualification": pendidikan_ortu,

    "Mother's occupation": pekerjaan_ortu,
    "Father's occupation": pekerjaan_ortu,

    "Gender": {
        0: "Perempuan",
        1: "Laki-laki"
    },

    "Daytime/evening attendance": {
        0: "Kuliah Malam",
        1: "Kuliah Siang"
    },

    "Scholarship holder": {
        0: "Tidak",
        1: "Ya"
    },

    "Debtor": {
        0: "Tidak",
        1: "Ya"
    },

    "Tuition fees up to date": {
        0: "Tidak",
        1: "Ya"
    },

    "Displaced": {
        0: "Tidak",
        1: "Ya"
    },

    "Educational special needs": {
        0: "Tidak",
        1: "Ya"
    },

    "International": {
        0: "Tidak",
        1: "Ya"
    }
}

STATUS = {
    "Dropout": "Berhenti Kuliah (Dropout)",
    "Enrolled": "Masih Terdaftar (Enrolled)",
    "Graduate": "Lulus (Graduate)"
}


# ==========================================
# 7. FUNGSI BANTUAN
# ==========================================

def format_option(column, value):

    meaning = KATEGORI_ID.get(
        column, {}
    ).get(value)

    if meaning is not None:
        return f"{value} - {meaning}"

    return f"Kode {value}"


def default_profile():

    result = {}

    for column in feature_columns:

        series = reference_X[column]

        if column in categorical_features + binary_features:

            result[column] = series.mode().iloc[0]

        elif pd.api.types.is_integer_dtype(series):

            result[column] = int(
                round(series.median())
            )

        else:

            result[column] = float(
                series.median()
            )

    return result


def show_result(prediction, probabilities):

    status = str(prediction)
    text = STATUS.get(status, status)

    if status == "Dropout":
        st.error(f"🔴 Prediksi: {text}")

    elif status == "Graduate":
        st.success(f"🟢 Prediksi: {text}")

    else:
        st.info(f"🟡 Prediksi: {text}")

    result_df = pd.DataFrame({
        "Status Akademik": [
            STATUS.get(str(c), str(c))
            for c in label_encoder.classes_
        ],
        "Probabilitas (%)": (
            probabilities * 100
        ).round(2)
    })

    st.markdown("### Probabilitas Setiap Kelas")

    st.bar_chart(
        result_df.set_index("Status Akademik")
    )

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 8. HALAMAN UTAMA
# ==========================================

st.title("🎓 Prediksi Status Akademik Mahasiswa")

st.write(
    "Aplikasi Deep Learning untuk memprediksi "
    "status akademik mahasiswa berdasarkan "
    "karakteristik dan performa akademik."
)

st.divider()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Model Aktif",
    "ANN (Deep Learning)"
)

col2.metric(
    "Jumlah Fitur",
    len(feature_columns)
)

col3.metric(
    "Jumlah Kelas",
    len(label_encoder.classes_)
)

st.divider()


# ==========================================
# 9. TAB APLIKASI
# ==========================================

tab1, tab2 = st.tabs([
    "🧑‍🎓 Prediksi Mahasiswa",
    "📂 Prediksi Banyak Mahasiswa"
])


# ==========================================
# 10. PREDIKSI CEPAT
# ==========================================

with tab1:

    st.subheader("⚡ Prediksi Cepat Mahasiswa")

    st.info(
        "Masukkan 4 indikator akademik. "
        "Sebanyak 32 fitur lainnya menggunakan "
        "median atau modus dataset."
    )

    with st.form("form_prediksi_cepat"):

        nama = st.text_input(
            "Nama Mahasiswa",
            value="Mahasiswa 1"
        )

        kiri, kanan = st.columns(2)

        with kiri:

            nilai1 = st.number_input(
                "Nilai Semester 1 (0-20)",
                min_value=0.0,
                max_value=20.0,
                value=12.0,
                step=0.5
            )

            lulus1 = st.number_input(
                "Mata Kuliah Lulus Semester 1",
                min_value=0,
                value=5
            )

        with kanan:

            nilai2 = st.number_input(
                "Nilai Semester 2 (0-20)",
                min_value=0.0,
                max_value=20.0,
                value=10.0,
                step=0.5
            )

            lulus2 = st.number_input(
                "Mata Kuliah Lulus Semester 2",
                min_value=0,
                value=4
            )

        submit_cepat = st.form_submit_button(
            "🔍 Prediksi Status Mahasiswa",
            use_container_width=True
        )

    if submit_cepat:

        data = default_profile()

        data[
            "Curricular units 1st sem (grade)"
        ] = nilai1

        data[
            "Curricular units 1st sem (approved)"
        ] = lulus1

        data[
            "Curricular units 2nd sem (grade)"
        ] = nilai2

        data[
            "Curricular units 2nd sem (approved)"
        ] = lulus2

        input_df = pd.DataFrame(
            [data],
            columns=feature_columns
        )

        try:

            predictions, probabilities = predict_ann(
                input_df
            )

            st.subheader(
                f"Hasil Prediksi: {nama}"
            )

            show_result(
                predictions[0],
                probabilities[0]
            )

            st.caption(
                "Mode simulasi dengan empat input. "
                "Prediksi bukan kepastian status akademik."
            )

        except Exception as e:

            st.error(f"Prediksi gagal: {e}")

    st.divider()

    # ======================================
    # 11. PREDIKSI MANUAL
    # ======================================

    st.subheader(
        "📝 Prediksi Manual (36 Fitur)"
    )

    st.info(
        "Seluruh nama fitur dan sebagian besar "
        "kode kategori sudah diterjemahkan "
        "ke Bahasa Indonesia."
    )

    with st.expander(
        "Buka Form Prediksi Lengkap"
    ):

        with st.form("form_manual"):

            values = {}
            cols = st.columns(2)

            for i, feature in enumerate(feature_columns):

                with cols[i % 2]:

                    series = reference_X[feature]

                    label = LABEL_ID.get(
                        feature,
                        feature
                    )

                    if feature in categorical_features + binary_features:

                        options = sorted(
                            series.dropna().unique().tolist()
                        )

                        default = series.mode().iloc[0]

                        values[feature] = st.selectbox(
                            label,
                            options=options,
                            index=options.index(default),
                            format_func=lambda v, f=feature:
                                format_option(f, v),
                            key=f"cat_{i}"
                        )

                    elif pd.api.types.is_integer_dtype(series):

                        values[feature] = st.number_input(
                            label,
                            min_value=int(series.min()),
                            max_value=int(series.max()),
                            value=int(round(series.median())),
                            step=1,
                            key=f"num_{i}"
                        )

                    else:

                        values[feature] = st.number_input(
                            label,
                            min_value=float(series.min()),
                            max_value=float(series.max()),
                            value=float(series.median()),
                            step=0.1,
                            key=f"num_{i}"
                        )

            submit_manual = st.form_submit_button(
                "🔍 Prediksi Status Akademik"
            )

    if submit_manual:

        input_df = pd.DataFrame(
            [values],
            columns=feature_columns
        )

        try:

            predictions, probabilities = predict_ann(
                input_df
            )

            st.subheader(
                "Hasil Prediksi Manual"
            )

            show_result(
                predictions[0],
                probabilities[0]
            )

        except Exception as e:

            st.error(f"Prediksi gagal: {e}")


# ==========================================
# 12. BATCH PREDICTION
# ==========================================

with tab2:

    st.subheader(
        "📂 Prediksi Banyak Mahasiswa"
    )

    st.write(
        "Upload CSV berisi 36 kolom fitur asli "
        "dengan pemisah titik koma (;)."
    )

    uploaded = st.file_uploader(
        "Pilih File CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            batch_df = pd.read_csv(
                uploaded,
                sep=";",
                skipinitialspace=True
            )

            batch_df.columns = (
                batch_df.columns.astype(str).str.strip()
            )

            st.dataframe(
                batch_df.head(),
                use_container_width=True
            )

            lookup = {
                col.casefold(): col
                for col in batch_df.columns
            }

            missing = [
                col for col in feature_columns
                if col.casefold() not in lookup
            ]

            if missing:

                st.error(
                    f"Kolom tidak ditemukan: {missing}"
                )

            else:

                X_batch = batch_df[
                    [
                        lookup[col.casefold()]
                        for col in feature_columns
                    ]
                ].copy()

                X_batch.columns = feature_columns

                for col in feature_columns:

                    X_batch[col] = pd.to_numeric(
                        X_batch[col],
                        errors="coerce"
                    )

                if X_batch.isna().any().any():

                    st.error(
                        "CSV memiliki nilai kosong "
                        "atau data bukan angka."
                    )

                elif st.button(
                    "🚀 Jalankan Prediksi"
                ):

                    predictions, probabilities = predict_ann(
                        X_batch
                    )

                    results = batch_df.copy()

                    results["Prediksi_Status"] = [
                        STATUS.get(str(p), str(p))
                        for p in predictions
                    ]

                    for i, label in enumerate(
                        label_encoder.classes_
                    ):

                        results[
                            f"Probabilitas_{label}"
                        ] = probabilities[:, i]

                    st.success(
                        f"Prediksi berhasil untuk "
                        f"{len(results)} mahasiswa!"
                    )

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    csv = results.to_csv(
                        index=False,
                        sep=";"
                    ).encode("utf-8")

                    st.download_button(
                        "📥 Unduh Hasil Prediksi",
                        data=csv,
                        file_name="hasil_prediksi_mahasiswa.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(
                f"Gagal memproses CSV: {e}"
            )


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "Student Dropout Prediction | "
    "Model Artificial Neural Network (ANN)"
)
