from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Kultivar Anggur · Soft Coquette",
    page_icon="🍓",
    layout="wide",
)

KOLOM_MENTAH = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
]


def inject_soft_coquette_style() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-main: #FFF8FA;
            --bg-card: #FFFFFF;
            --bg-soft: #FDECEF;
            --border-lace: #F6D5DE;
            --ink-main: #4A2C38;
            --ink-muted: #875C6E;
            --accent-rose: #D97296;
            --accent-deep: #B84E74;
        }

        .stApp {
            background: linear-gradient(180deg, #FFF9FB 0%, #FDEEF3 100%);
            color: var(--ink-main);
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        h1, h2, h3, .coquette-title {
            font-family: 'Playfair Display', serif !important;
            color: var(--ink-main) !important;
            letter-spacing: -0.01em;
        }

        p, label, span, div {
            color: var(--ink-main);
        }

        .coquette-hero {
            background: linear-gradient(135deg, #FFFFFF 0%, #FFE8EF 100%);
            border: 1.5px solid var(--border-lace);
            border-radius: 24px;
            padding: 1.5rem 1.8rem;
            box-shadow: 0 10px 28px rgba(217, 114, 150, 0.12);
            margin-bottom: 1.2rem;
        }

        .coquette-badge {
            display: inline-block;
            background: #FFF0F5;
            border: 1px solid #F3C6D4;
            color: var(--accent-deep);
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.5rem;
        }

        .coquette-sub {
            color: var(--ink-muted) !important;
            font-size: 0.95rem;
            margin-top: 0.25rem;
        }

        .section-card {
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid var(--border-lace);
            border-radius: 20px;
            padding: 1.2rem 1.3rem;
            box-shadow: 0 6px 20px rgba(217, 114, 150, 0.08);
            margin-bottom: 1rem;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background: #FFF2F6;
            padding: 6px;
            border-radius: 999px;
            border: 1px solid var(--border-lace);
            width: fit-content;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 8px 18px;
            font-weight: 600;
            color: var(--ink-muted);
            background: transparent;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #F39AB8 0%, #DF7399 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 12px rgba(217, 114, 150, 0.25);
        }

        /* Number input */
        div[data-testid="stNumberInput"] label {
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            color: var(--ink-main) !important;
        }

        div[data-testid="stNumberInput"] input {
            background-color: #FFFDFD !important;
            color: var(--ink-main) !important;
            border: 1.2px solid #F2CED9 !important;
            border-radius: 14px !important;
        }

        div[data-testid="stNumberInput"] input:focus {
            border-color: var(--accent-rose) !important;
            box-shadow: 0 0 0 3px rgba(217, 114, 150, 0.18) !important;
        }

        div[data-testid="stNumberInput"] button {
            background-color: #FDE8EF !important;
            color: var(--accent-deep) !important;
            border: 1px solid #F2CED9 !important;
            border-radius: 12px !important;
        }

        /* Primary button */
        .stButton > button[kind="primary"],
        .stButton > button {
            background: linear-gradient(135deg, #F293B3 0%, #D96B93 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 999px !important;
            padding: 0.6rem 1.6rem !important;
            font-weight: 600 !important;
            box-shadow: 0 8px 20px rgba(217, 107, 147, 0.28) !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        }

        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 10px 24px rgba(217, 107, 147, 0.36) !important;
        }

        /* Metric cards */
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid var(--border-lace);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            box-shadow: 0 6px 16px rgba(217, 114, 150, 0.08);
        }

        div[data-testid="stMetricValue"] {
            color: var(--accent-deep) !important;
            font-weight: 700 !important;
        }

        /* Result highlight banner */
        .pred-result-box {
            background: linear-gradient(135deg, #FFF0F5 0%, #FFE3EC 100%);
            border: 1.5px solid #ECAEC3;
            border-left: 6px solid #D96B93;
            border-radius: 18px;
            padding: 1rem 1.25rem;
            margin: 0.8rem 0 1rem 0;
            font-size: 1.05rem;
            font-weight: 600;
            color: #5C2B3E;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def fe_wine(df_in: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    df_out = df_in.copy()

    # Fitur rasio dari pasangan fitur saling terkait (identik dengan tahap training)
    df_out["rasio_flavanoid_fenol"] = (
        df_out["flavanoids"] / (df_out["total_phenols"].abs() + eps)
    )
    df_out["rasio_od280_flavanoid"] = (
        df_out["od280_od315_of_diluted_wines"] / (df_out["flavanoids"].abs() + eps)
    )
    df_out["rasio_proline_alkohol"] = (
        df_out["proline"] / (df_out["alcohol"].abs() + eps)
    )

    df_out.replace([np.inf, -np.inf], np.nan, inplace=True)

    fitur_akhir = KOLOM_MENTAH + [
        "rasio_flavanoid_fenol",
        "rasio_od280_flavanoid",
        "rasio_proline_alkohol",
    ]
    return df_out[fitur_akhir]


MODEL_PATH = Path(__file__).resolve().parent / "models" / "wine_cultivar_model.joblib"


@st.cache_resource
def load_model_artifact(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Model belum ditemukan di '{path}'. Jalankan proses training terlebih dahulu."
        )
    return joblib.load(path)


def main() -> None:
    inject_soft_coquette_style()

    st.markdown(
        """
        <div class="coquette-hero">
            <div class="coquette-badge">🎀 Kasus 1 · Klasifikasi Kultivar Anggur</div>
            <h1 style="margin:0; font-size:2rem;">Klasifikasi Jenis Anggur dari Analisis Kimia</h1>
            <p class="coquette-sub">
                Masukkan 13 parameter kimia mentah untuk memprediksi kultivar anggur,
                melihat probabilitas tiap kelas, dan meninjau metrik evaluasi model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        artifact = load_model_artifact(MODEL_PATH)
    except FileNotFoundError as err:
        st.error(str(err))
        st.stop()

    pipeline = artifact["pipeline"]
    model_name = artifact.get("model_name", "Classifier")
    feature_cols = artifact.get("feature_columns", [])
    train_medians = artifact.get("train_medians", {})
    test_eval = artifact.get("test_evaluation", {})
    cv_summary = artifact.get("cv_summary", {})

    tab_pred, tab_eval = st.tabs(
        ["🌸 Prediksi Sampel Anggur", "🌷 Metrik Evaluasi Model"]
    )

    with tab_pred:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Input Parameter Kimia Mentah")
        input_data = {}
        cols = st.columns(3)

        for idx, col_name in enumerate(KOLOM_MENTAH):
            default_val = float(train_medians.get(col_name, 0.0))
            with cols[idx % 3]:
                input_data[col_name] = st.number_input(
                    label=col_name,
                    value=round(default_val, 4),
                    step=0.01,
                    format="%.4f",
                )

        st.markdown("<br>", unsafe_allow_html=True)
        klik_prediksi = st.button("✨ Prediksi Kultivar", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

        if klik_prediksi:
            df_input_mentah = pd.DataFrame([input_data])
            df_input_fe = fe_wine(df_input_mentah)
            if feature_cols:
                df_input_fe = df_input_fe[feature_cols]

            prediksi = pipeline.predict(df_input_fe)[0]
            probabilitas = pipeline.predict_proba(df_input_fe)[0]
            daftar_kelas = pipeline.classes_

            st.markdown(
                f'<div class="pred-result-box">🍷 Hasil Prediksi Kultivar: <u>{prediksi}</u></div>',
                unsafe_allow_html=True,
            )

            df_proba = pd.DataFrame(
                {"Kultivar": daftar_kelas, "Probabilitas": probabilitas}
            ).sort_values("Probabilitas", ascending=False)

            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("#### Probabilitas Prediksi per Kultivar")
            df_tampil = df_proba.copy()
            df_tampil["Persentase"] = (df_tampil["Probabilitas"] * 100).map(
                lambda x: f"{x:.2f}%"
            )
            st.dataframe(df_tampil, use_container_width=True, hide_index=True)
            st.bar_chart(
                df_proba.set_index("Kultivar")["Probabilitas"],
                color="#E07299",
            )
            st.markdown("</div>", unsafe_allow_html=True)

    with tab_eval:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader(f"Ringkasan Evaluasi · {model_name}")

        if test_eval:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Accuracy", f"{test_eval.get('test_accuracy', 0.0):.4f}")
            c2.metric("Test Macro-F1", f"{test_eval.get('test_f1_macro', 0.0):.4f}")
            c3.metric(
                "Test Macro-Precision",
                f"{test_eval.get('test_precision_macro', 0.0):.4f}",
            )
            c4.metric(
                "Test Macro-Recall",
                f"{test_eval.get('test_recall_macro', 0.0):.4f}",
            )

            cm = test_eval.get("confusion_matrix")
            labels = test_eval.get("labels")
            if cm is not None and labels is not None:
                st.markdown("#### Confusion Matrix (Data Test)")
                df_cm = pd.DataFrame(
                    cm,
                    index=[f"Aktual: {lbl}" for lbl in labels],
                    columns=[f"Prediksi: {lbl}" for lbl in labels],
                )
                st.dataframe(df_cm, use_container_width=True)
        else:
            st.info(
                "Metadata evaluasi test belum tersimpan di artefak model. "
                "Pastikan key 'test_evaluation' disertakan saat menyimpan joblib."
            )

        if cv_summary:
            st.markdown("#### Perbandingan 5-Fold Cross-Validation (Data Train)")
            rows = []
            for nama_mdl, info in cv_summary.items():
                rows.append(
                    {
                        "Algoritma": nama_mdl,
                        "CV Accuracy Mean": round(info.get("cv_accuracy_mean", 0.0), 4),
                        "CV Macro-F1 Mean": round(info.get("cv_f1_macro_mean", 0.0), 4),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
