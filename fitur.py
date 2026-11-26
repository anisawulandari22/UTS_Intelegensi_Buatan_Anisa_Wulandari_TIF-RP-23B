"""Modul feature engineering untuk Kasus 1 (Klasifikasi Kultivar Anggur)."""

import numpy as np
import pandas as pd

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

FITUR_RASIO = [
    "rasio_flavanoid_fenol",
    "rasio_od280_flavanoid",
    "rasio_proline_alkohol",
]


def fe_wine(df_in: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    """Membuat fitur rasio dari pasangan fitur saling terkait tanpa data leakage."""
    df_out = df_in.copy()

    for col in KOLOM_MENTAH:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(df_out[col], errors="coerce")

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

    fitur_akhir = KOLOM_MENTAH + FITUR_RASIO
    return df_out[fitur_akhir]


def get_feature_columns() -> list:
    return KOLOM_MENTAH + FITUR_RASIO
