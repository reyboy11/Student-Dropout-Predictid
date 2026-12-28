
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "best_model.pkl"
DATA_PATH = PROJECT_DIR / "data" / "student_dropout.csv"


# ==========================================
# 2. LOAD MODEL DAN DATASET
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    bundle = load_model()
    reference_df = load_data()

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    target_classes = bundle["target_classes"]

except Exception as e:
    st.error(f"Gagal memuat model atau dataset: {e}")
    st.stop()


reference_X = reference_df.drop(
    columns=["Target"],
    errors="ignore"
)

# Membersihkan nama kolom dataset referensi
reference_X.columns = (
    reference_X.columns.astype(str).str.strip()
)

missing_columns = [
    col for col in feature_columns
    if col not in reference_X.columns
]

if missing_columns:
    st.error(
        f"Kolom dataset tidak lengkap: {missing_columns}"
    )
    st.stop()

reference_X = reference_X[feature_columns]


# ==========================================
# 3. KELOMPOK FITUR
# ==========================================

categorical_features = [
    'Marital Status',
    'Application mode',
    'Course',
    'Previous qualification',
    'Nacionality',
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation"
]

binary_features = [
    'Daytime/evening attendance',
    'Displaced',
    'Educational special needs',
    'Debtor',
    'Tuition fees up to date',
    'Gender',
    'Scholarship holder',
    'International'
]

numeric_features = [
    col for col in feature_columns
    if col not in categorical_features + binary_features
]


# ==========================================
# 4. HEADER APLIKASI
# ==========================================

st.title(
    "🎓 Student Dropout & Academic Success Prediction"
)

st.markdown("""
Aplikasi Machine Learning untuk memprediksi status akademik mahasiswa
berdasarkan karakteristik demografis, informasi pendaftaran,
dan indikator akademik.
""")

st.divider()

# Informasi model
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model", bundle["model_name"])

with col2:
    st.metric("Jumlah Fitur", len(feature_columns))

with col3:
    st.metric("Jumlah Kelas", len(target_classes))

st.divider()


# ==========================================
# 5. TAB APLIKASI
# ==========================================

tab1, tab2 = st.tabs([
    "🧑‍🎓 Single Prediction",
    "📂 Batch Prediction"
])


# ==========================================
# 6. SINGLE PREDICTION
# ==========================================

with tab1:

    st.subheader("Prediksi Status Akademik Mahasiswa")

    st.info(
        "Masukkan informasi mahasiswa pada setiap fitur. "
        "Nilai awal diambil dari median atau kategori yang paling "
        "sering muncul pada dataset referensi."
    )

    with st.form("prediction_form"):

        input_values = {}

        columns = st.columns(2)

        for i, col in enumerate(feature_columns):

            with columns[i % 2]:

                # Fitur kategorikal
                if col in categorical_features:

                    options = sorted(
                        reference_X[col].dropna().unique().tolist()
                    )

                    default_value = reference_X[col].mode().iloc[0]

                    default_index = options.index(default_value)

                    input_values[col] = st.selectbox(
                        col,
                        options=options,
                        index=default_index,
                        key=f"cat_{i}"
                    )

                # Fitur biner
                elif col in binary_features:

                    options = sorted(
                        reference_X[col].dropna().unique().tolist()
                    )

                    default_value = reference_X[col].mode().iloc[0]

                    default_index = options.index(default_value)

                    input_values[col] = st.selectbox(
                        col,
                        options=options,
                        index=default_index,
                        key=f"bin_{i}"
                    )

                # Fitur numerik
                else:

                    series = reference_X[col]

                    if pd.api.types.is_integer_dtype(series):

                        min_value = int(series.min())
                        max_value = int(series.max())
                        default_value = int(round(series.median()))

                        input_values[col] = st.number_input(
                            col,
                            min_value=min_value,
                            max_value=max_value,
                            value=default_value,
                            step=1,
                            key=f"num_{i}"
                        )

                    else:

                        min_value = float(series.min())
                        max_value = float(series.max())
                        default_value = float(series.median())

                        input_values[col] = st.number_input(
                            col,
                            min_value=min_value,
                            max_value=max_value,
                            value=default_value,
                            step=0.1,
                            key=f"num_{i}"
                        )

        submitted = st.form_submit_button(
            "🔍 Prediksi Status Akademik"
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        st.divider()

        st.subheader("Hasil Prediksi")

        if prediction == "Dropout":
            st.error("Prediksi Status: DROPOUT")

        elif prediction == "Graduate":
            st.success("Prediksi Status: GRADUATE")

        else:
            st.info("Prediksi Status: ENROLLED")

        probability_df = pd.DataFrame({
            "Status Akademik": target_classes,
            "Probabilitas (%)": probabilities * 100
        })

        st.markdown("### Probabilitas Setiap Kelas")

        st.bar_chart(
            probability_df.set_index("Status Akademik")
        )

        st.dataframe(
            probability_df.round(2),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# 7. BATCH PREDICTION
# ==========================================

with tab2:

    st.subheader("Prediksi Banyak Mahasiswa")

    st.write("""
    Upload file CSV yang berisi data mahasiswa dengan 36 kolom fitur
    sesuai struktur dataset pelatihan.
    """)

    uploaded_file = st.file_uploader(
        "Upload Dataset CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            # Membaca CSV dengan delimiter titik koma (;)
            batch_df = pd.read_csv(
                uploaded_file,
                sep=';',
                skipinitialspace=True
            )

            # Membersihkan nama kolom
            batch_df.columns = (
                batch_df.columns.astype(str).str.strip()
            )

            st.write("Preview Dataset:")

            st.dataframe(
                batch_df.head(),
                use_container_width=True
            )

            # Memeriksa nama kolom tanpa membedakan
            # huruf besar dan huruf kecil
            column_lookup = {
                col.strip().casefold(): col
                for col in batch_df.columns
            }

            missing = [
                col for col in feature_columns
                if col.strip().casefold() not in column_lookup
            ]

            if missing:

                st.error(
                    f"Kolom berikut tidak ditemukan: {missing}"
                )

            else:

                # Mengambil kolom sesuai urutan fitur model
                X_batch = batch_df[
                    [
                        column_lookup[col.strip().casefold()]
                        for col in feature_columns
                    ]
                ].copy()

                # Menggunakan nama kolom sesuai model
                X_batch.columns = feature_columns

                # Memastikan seluruh fitur dapat dibaca sebagai angka
                for col in feature_columns:

                    X_batch[col] = pd.to_numeric(
                        X_batch[col],
                        errors="coerce"
                    )

                invalid_rows = X_batch.isna().any(axis=1)

                if invalid_rows.any():

                    st.error(
                        f"Ditemukan {invalid_rows.sum()} baris "
                        "yang memiliki nilai kosong atau bukan angka. "
                        "Perbaiki data sebelum prediksi."
                    )

                else:

                    unknown_categories = []

                    for col in categorical_features:

                        known_values = set(
                            reference_X[col].dropna().unique()
                        )

                        new_values = (
                            set(X_batch[col].unique()) - known_values
                        )

                        if new_values:

                            unknown_categories.append(
                                f"{col}: {new_values}"
                            )

                    if unknown_categories:

                        st.warning(
                            "Terdapat kode kategori yang tidak ditemukan "
                            "dalam data training. OneHotEncoder akan "
                            "menangani kategori tersebut sebagai kategori "
                            "yang tidak dikenal."
                        )

                    if st.button("🚀 Jalankan Prediksi"):

                        predictions = model.predict(X_batch)

                        probabilities = model.predict_proba(X_batch)

                        results = batch_df.copy()

                        results["Predicted_Status"] = predictions

                        for i, class_name in enumerate(target_classes):

                            results[
                                f"Probability_{class_name}"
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
                            sep=';'
                        ).encode("utf-8")

                        st.download_button(
                            label="📥 Download Hasil Prediksi",
                            data=csv,
                            file_name="student_prediction_results.csv",
                            mime="text/csv"
                        )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat membaca atau memproses CSV: {e}"
            )


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "Student Dropout and Academic Success Prediction | "
    "Machine Learning Education Project"
)
