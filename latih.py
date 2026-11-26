"""Skrip pelatihan, validasi silang, evaluasi tunggal pada data test,
dan penyimpanan model ke folder models/."""

from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fitur import KOLOM_MENTAH, fe_wine, get_feature_columns

RANDOM_STATE = 42
TARGET_COL = "kultivar"


def cari_file_dataset(base_dir: Path) -> Path:
    kandidat_path = [
        base_dir / "data" / "wine.csv",
        base_dir / "kasus01_wine.csv",
    ]
    for p in kandidat_path:
        if p.exists():
            return p
    raise FileNotFoundError(
        "File dataset tidak ditemukan. Pastikan 'data/wine.csv' atau 'kasus01_wine.csv' ada di folder kerja."
    )


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = cari_file_dataset(base_dir)
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df_mentah = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    X_raw = df_mentah[KOLOM_MENTAH]
    y = df_mentah[TARGET_COL]

    # 1. Split train-test terlebih dahulu (sebelum FE, imputasi, dan scaling)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 2. Terapkan feature engineering secara terpisah pada train dan test
    X_train = fe_wine(X_train_raw)
    X_test = fe_wine(X_test_raw)
    feature_cols = get_feature_columns()

    # 3. Definisikan pipeline model
    kandidat = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
        ]),
    }

    # 4. Pemilihan model dengan 5-fold Stratified CV pada data train saja
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_summary = {}
    best_name = None
    best_score = -1.0

    print("=== 5-Fold Stratified Cross-Validation (Data Train) ===")
    for name, pipe in kandidat.items():
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro"]
        )
        mean_acc = float(np.mean(scores["test_accuracy"]))
        std_acc = float(np.std(scores["test_accuracy"]))
        mean_f1 = float(np.mean(scores["test_f1_macro"]))
        std_f1 = float(np.std(scores["test_f1_macro"]))

        cv_summary[name] = {
            "cv_accuracy_mean": mean_acc,
            "cv_accuracy_std": std_acc,
            "cv_f1_macro_mean": mean_f1,
            "cv_f1_macro_std": std_f1,
        }
        print(
            f"- {name}: CV Acc = {mean_acc:.4f} (+/- {std_acc:.4f}) | "
            f"CV Macro-F1 = {mean_f1:.4f} (+/- {std_f1:.4f})"
        )

        if mean_f1 > best_score:
            best_score = mean_f1
            best_name = name

    # 5. Fit ulang pada data train & evaluasi SEKALI pada data test
    for pipe in kandidat.values():
        pipe.fit(X_train, y_train)

    best_pipe = kandidat[best_name]
    y_pred = best_pipe.predict(X_test)
    labels_kelas = list(best_pipe.classes_)

    acc_test = float(accuracy_score(y_test, y_pred))
    prec_macro_test = float(
        precision_score(y_test, y_pred, average="macro", zero_division=0)
    )
    rec_macro_test = float(
        recall_score(y_test, y_pred, average="macro", zero_division=0)
    )
    f1_macro_test = float(
        f1_score(y_test, y_pred, average="macro", zero_division=0)
    )
    cm_test = confusion_matrix(y_test, y_pred, labels=labels_kelas)

    print(f"\n=== Evaluasi Test Set ({best_name}) ===")
    print(f"Accuracy       : {acc_test:.4f}")
    print(f"Macro-Precision: {prec_macro_test:.4f}")
    print(f"Macro-Recall   : {rec_macro_test:.4f}")
    print(f"Macro-F1       : {f1_macro_test:.4f}")
    print("\nConfusion Matrix:\n", cm_test)
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

    # 6. Simpan pipeline lengkap + metadata ke folder models/
    os.makedirs(models_dir, exist_ok=True)
    out_path = models_dir / "wine_cultivar_model.joblib"
    joblib.dump(
        {
            "pipeline": best_pipe,
            "model_name": best_name,
            "classes": labels_kelas,
            "feature_columns": feature_cols,
            "train_medians": X_train.median(numeric_only=True).to_dict(),
            "cv_summary": cv_summary,
            "test_evaluation": {
                "test_accuracy": acc_test,
                "test_precision_macro": prec_macro_test,
                "test_recall_macro": rec_macro_test,
                "test_f1_macro": f1_macro_test,
                "confusion_matrix": cm_test.tolist(),
                "labels": labels_kelas,
            },
        },
        out_path,
    )
    print(f"\nArtefak berhasil disimpan ke: {out_path.relative_to(base_dir)}")


if __name__ == "__main__":
    main()
