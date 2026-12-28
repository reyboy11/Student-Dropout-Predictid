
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
Aplikasi Machine Learning untuk memprediksi status akademik
mahasiswa berdasarkan karakteristik demografis, informasi
pendaftaran, dan performa akademik.
""")

st.divider()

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

    # ======================================
    # 6.1 PREDIKSI CEPAT
    # ======================================

    st.markdown("### ⚡ Prediksi Cepat Mahasiswa")

    st.write(
        "Masukkan nama dan nilai akademik mahasiswa. "
        "Sistem akan memprediksi status akademik "
        "menggunakan model Machine Learning."
    )

    st.info(
        "Mode simulasi: pengguna mengisi empat indikator "
        "akademik. Sebanyak 32 fitur lainnya menggunakan "
        "nilai median atau modus dari dataset referensi."
    )

    with st.form("form_prediksi_cepat"):

        nama = st.text_input(
            "👤 Nama Mahasiswa",
            value="Mahasiswa 1"
        )

        col1, col2 = st.columns(2)

        with col1:

            nilai_sem1 = st.number_input(
                "📘 Rata-rata Nilai Semester 1",
                min_value=0.0,
                max_value=20.0,
                value=12.0,
                step=0.5
            )

            lulus_sem1 = st.number_input(
                "✅ Mata Kuliah Lulus Semester 1",
                min_value=0,
                value=5,
                step=1
            )

        with col2:

            nilai_sem2 = st.number_input(
                "📗 Rata-rata Nilai Semester 2",
                min_value=0.0,
                max_value=20.0,
                value=10.0,
                step=0.5
            )

            lulus_sem2 = st.number_input(
                "✅ Mata Kuliah Lulus Semester 2",
                min_value=0,
                value=4,
                step=1
            )

        prediksi_cepat = st.form_submit_button(
            "🔍 Prediksi Status Mahasiswa",
            use_container_width=True
        )

    if prediksi_cepat:

        # Membuat profil default dari dataset
        data_input = {}

        for kolom in feature_columns:

            if kolom in categorical_features + binary_features:

                data_input[kolom] = (
                    reference_X[kolom].mode().iloc[0]
                )

            else:

                median_value = reference_X[kolom].median()

                if pd.api.types.is_integer_dtype(
                    reference_X[kolom]
                ):
                    data_input[kolom] = int(
                        round(median_value)
                    )
                else:
                    data_input[kolom] = float(
                        median_value
                    )

        # Menggunakan nilai yang dimasukkan pengguna
        data_input[
            "Curricular units 1st sem (grade)"
        ] = nilai_sem1

        data_input[
            "Curricular units 2nd sem (grade)"
        ] = nilai_sem2

        data_input[
            "Curricular units 1st sem (approved)"
        ] = lulus_sem1

        data_input[
            "Curricular units 2nd sem (approved)"
        ] = lulus_sem2

        # Membentuk dataframe dengan 36 fitur
        input_df = pd.DataFrame(
            [data_input],
            columns=feature_columns
        )

        # Menjalankan prediksi
        hasil_prediksi = model.predict(input_df)[0]

        probabilitas = model.predict_proba(
            input_df
        )[0]

        kelas = getattr(
            model,
            "classes_",
            target_classes
        )

        # ======================================
        # MENAMPILKAN HASIL
        # ======================================

        st.divider()

        st.subheader(
            f"📊 Hasil Prediksi: {nama}"
        )

        a, b = st.columns(2)

        with a:
            st.metric(
                "Nilai Semester 1",
                nilai_sem1
            )

            st.metric(
                "Mata Kuliah Lulus Semester 1",
                lulus_sem1
            )

        with b:
            st.metric(
                "Nilai Semester 2",
                nilai_sem2
            )

            st.metric(
                "Mata Kuliah Lulus Semester 2",
                lulus_sem2
            )

        st.markdown("### 🎯 Status Akademik")

        if hasil_prediksi == "Dropout":

            st.error(
                "🔴 HASIL PREDIKSI: DROPOUT"
            )

            st.write(
                "Berdasarkan profil yang disimulasikan, "
                "model memprediksi mahasiswa berada "
                "pada kategori Dropout."
            )

        elif hasil_prediksi == "Graduate":

            st.success(
                "🟢 HASIL PREDIKSI: GRADUATE"
            )

            st.write(
                "Berdasarkan profil yang disimulasikan, "
                "model memprediksi mahasiswa berada "
                "pada kategori Graduate."
            )

        else:

            st.info(
                "🟡 HASIL PREDIKSI: ENROLLED"
            )

            st.write(
                "Berdasarkan profil yang disimulasikan, "
                "model memprediksi mahasiswa berada "
                "pada kategori Enrolled."
            )

        # ======================================
        # PROBABILITAS PREDIKSI
        # ======================================

        hasil_df = pd.DataFrame({
            "Status Akademik": kelas,
            "Probabilitas (%)": (
                probabilitas * 100
            ).round(2)
        })

        st.markdown(
            "### 📈 Probabilitas Setiap Kelas"
        )

        st.bar_chart(
            hasil_df.set_index(
                "Status Akademik"
            )
        )

        st.dataframe(
            hasil_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Hasil merupakan prediksi statistik "
            "berdasarkan empat input akademik dan "
            "32 fitur dengan nilai asumsi. "
            "Prediksi bukan kepastian status mahasiswa. "
            "Skala nilai yang digunakan adalah 0 sampai 20."
        )

    st.divider()

    # ======================================
    # 6.2 PREDIKSI MANUAL (36 FITUR)
    # ======================================

    st.markdown("### 📝 Prediksi Manual")

    st.info(
        "Masukkan informasi mahasiswa pada seluruh fitur. "
        "Nilai awal diambil dari median atau kategori "
        "yang paling sering muncul pada dataset."
    )

    with st.expander(
        "Buka Form Prediksi Lengkap (36 Fitur)"
    ):

        with st.form("prediction_form"):

            input_values = {}

            columns = st.columns(2)

            for i, col in enumerate(feature_columns):

                with columns[i % 2]:

                    # Fitur kategorikal
                    if col in categorical_features:

                        options = sorted(
                            reference_X[col]
                            .dropna()
                            .unique()
                            .tolist()
                        )

                        default_value = (
                            reference_X[col]
                            .mode()
                            .iloc[0]
                        )

                        default_index = options.index(
                            default_value
                        )

                        input_values[col] = st.selectbox(
                            col,
                            options=options,
                            index=default_index,
                            key=f"cat_{i}"
                        )

                    # Fitur biner
                    elif col in binary_features:

                        options = sorted(
                            reference_X[col]
                            .dropna()
                            .unique()
                            .tolist()
                        )

                        default_value = (
                            reference_X[col]
                            .mode()
                            .iloc[0]
                        )

                        default_index = options.index(
                            default_value
                        )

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

                            default_value = int(
                                round(series.median())
                            )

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

                            default_value = float(
                                series.median()
                            )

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

        probabilities = model.predict_proba(
            input_df
        )[0]

        st.divider()

        st.subheader("Hasil Prediksi Manual")

        if prediction == "Dropout":

            st.error(
                "Prediksi Status: DROPOUT"
            )

        elif prediction == "Graduate":

            st.success(
                "Prediksi Status: GRADUATE"
            )

        else:

            st.info(
                "Prediksi Status: ENROLLED"
            )

        probability_classes = getattr(
            model,
            "classes_",
            target_classes
        )

        probability_df = pd.DataFrame({
            "Status Akademik": probability_classes,
            "Probabilitas (%)": probabilities * 100
        })

        st.markdown(
            "### Probabilitas Setiap Kelas"
        )

        st.bar_chart(
            probability_df.set_index(
                "Status Akademik"
            )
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

    st.subheader(
        "Prediksi Banyak Mahasiswa"
    )

    st.write("""
    Upload file CSV yang berisi data mahasiswa
    dengan 36 kolom fitur sesuai struktur
    dataset pelatihan.
    """)

    uploaded_file = st.file_uploader(
        "Upload Dataset CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(
                uploaded_file,
                sep=";",
                skipinitialspace=True
            )

            batch_df.columns = (
                batch_df.columns
                .astype(str)
                .str.strip()
            )

            st.write("Preview Dataset:")

            st.dataframe(
                batch_df.head(),
                use_container_width=True
            )

            # Pencocokan nama kolom
            column_lookup = {
                col.strip().casefold(): col
                for col in batch_df.columns
            }

            missing = [
                col for col in feature_columns
                if col.strip().casefold()
                not in column_lookup
            ]

            if missing:

                st.error(
                    f"Kolom berikut tidak ditemukan: {missing}"
                )

            else:

                X_batch = batch_df[
                    [
                        column_lookup[
                            col.strip().casefold()
                        ]
                        for col in feature_columns
                    ]
                ].copy()

                X_batch.columns = feature_columns

                # Mengubah data menjadi numerik
                for col in feature_columns:

                    X_batch[col] = pd.to_numeric(
                        X_batch[col],
                        errors="coerce"
                    )

                invalid_rows = X_batch.isna().any(
                    axis=1
                )

                if invalid_rows.any():

                    st.error(
                        f"Ditemukan {invalid_rows.sum()} "
                        "baris yang memiliki nilai kosong "
                        "atau bukan angka. "
                        "Perbaiki data sebelum prediksi."
                    )

                else:

                    unknown_categories = []

                    for col in categorical_features:

                        known_values = set(
                            reference_X[col]
                            .dropna()
                            .unique()
                        )

                        new_values = (
                            set(X_batch[col].unique())
                            - known_values
                        )

                        if new_values:

                            unknown_categories.append(
                                f"{col}: {new_values}"
                            )

                    if unknown_categories:

                        st.warning(
                            "Terdapat kode kategori yang "
                            "tidak ditemukan dalam data "
                            "training. OneHotEncoder akan "
                            "menangani kategori tersebut "
                            "sebagai kategori tidak dikenal."
                        )

                    if st.button(
                        "🚀 Jalankan Prediksi"
                    ):

                        predictions = model.predict(
                            X_batch
                        )

                        probabilities = (
                            model.predict_proba(
                                X_batch
                            )
                        )

                        results = batch_df.copy()

                        results[
                            "Predicted_Status"
                        ] = predictions

                        probability_classes = getattr(
                            model,
                            "classes_",
                            target_classes
                        )

                        for i, class_name in enumerate(
                            probability_classes
                        ):

                            results[
                                f"Probability_{class_name}"
                            ] = probabilities[:, i]

                        st.success(
                            "Prediksi berhasil untuk "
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
                            label="📥 Download Hasil Prediksi",
                            data=csv,
                            file_name="student_prediction_results.csv",
                            mime="text/csv"
                        )

        except Exception as e:

            st.error(
                "Terjadi kesalahan saat membaca "
                f"atau memproses CSV: {e}"
            )


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "Student Dropout and Academic Success Prediction | "
    "Machine Learning & Deep Learning Education Project"
)
