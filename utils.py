
"""
Utilitaires partagés pour Diamond Classification AI.

Gère :
- Le chargement du modèle TensorFlow/Keras.
- Le chargement des préprocesseurs.
- Le chargement du dataset.
- Les prédictions.
- L'évaluation du modèle.
- L'historique des prédictions.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from sklearn.model_selection import train_test_split


tf.get_logger().setLevel("ERROR")


# --------------------------------------------------
# 1. CHEMINS DU PROJET
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "diamonds.csv"

# Priorité au nouveau modèle HDF5
MODEL_H5_PATH = BASE_DIR / "best_diamonds_model.h5"

# Ancien modèle Keras en solution de secours
MODEL_KERAS_PATH = BASE_DIR / "best_diamonds_model.keras"

BUNDLE_PATH = BASE_DIR / "diamonds_preprocessors.joblib"

ALT_PREPROCESSOR_PATH = BASE_DIR / "preprocessor.pkl"

ALT_ENCODER_PATH = BASE_DIR / "label_encoder.pkl"

STYLE_PATH = BASE_DIR / "assets" / "style.css"


SEED = 42

DEFAULT_CUT_CLASSES = [
    "Fair",
    "Good",
    "Very Good",
    "Premium",
    "Ideal",
]

DEFAULT_COLOR_ORDER = [
    "D", "E", "F", "G", "H", "I", "J"
]

DEFAULT_CLARITY_ORDER = [
    "I1", "SI2", "SI1", "VS2",
    "VS1", "VVS2", "VVS1", "IF",
]

DEFAULT_NUM_FEATURES = [
    "carat", "depth", "table", "price", "x", "y", "z"
]

DEFAULT_CAT_FEATURES = [
    "color", "clarity"
]


# --------------------------------------------------
# 2. COULEURS DE L'APPLICATION
# --------------------------------------------------

DIAMOND_COLORS = {
    "navy": "#0B132B",
    "slate": "#1C2541",
    "blue": "#0284C7",
    "light_blue": "#38BDF8",
    "turquoise": "#14B8A6",
    "ice": "#E0F7FA",
    "palette": [
        "#0B132B",
        "#1E3A8A",
        "#0284C7",
        "#06B6D4",
        "#2EC4B6",
    ],
}


# --------------------------------------------------
# 3. STYLE CSS
# --------------------------------------------------

def apply_custom_css() -> None:
    """Injecte le CSS et la marque dans la sidebar."""

    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True,
        )

    with st.sidebar:
        st.markdown(
            """
            <div style="
                padding: 0.6rem 0.2rem 1rem 0.2rem;
                border-bottom: 1px solid rgba(111,255,233,0.22);
                margin-bottom: 0.8rem;
            ">
                <div style="
                    font-size: 1.25rem;
                    font-weight: 700;
                    color: #FFFFFF;
                ">
                    💎 Diamond AI
                </div>

                <div style="
                    font-size: 0.8rem;
                    color: #A5F3FC;
                ">
                    Classification Multiclasse • Keras
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# 4. CARTES KPI
# --------------------------------------------------

def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
) -> str:
    """Retourne le HTML d'une carte KPI stylisée."""

    sub_html = (
        f'<div class="kpi-sub">{subtitle}</div>'
        if subtitle
        else ""
    )

    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {sub_html}
    </div>
    """


# --------------------------------------------------
# 5. CHARGEMENT DU DATASET
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def load_diamonds_data() -> pd.DataFrame:
    """Charge le dataset diamonds.csv."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    return df


# --------------------------------------------------
# 6. SÉLECTION DU MODÈLE
# --------------------------------------------------

def get_model_path() -> Path:
    """
    Sélectionne le modèle disponible.

    Priorité :
    1. best_diamonds_model.h5
    2. best_diamonds_model.keras
    """

    if MODEL_H5_PATH.exists():
        return MODEL_H5_PATH

    if MODEL_KERAS_PATH.exists():
        return MODEL_KERAS_PATH

    raise FileNotFoundError(
        "Aucun modèle TensorFlow trouvé.\n"
        f"Fichiers attendus :\n"
        f"- {MODEL_H5_PATH.name}\n"
        f"- {MODEL_KERAS_PATH.name}"
    )


# --------------------------------------------------
# 7. CHARGEMENT DU MODÈLE ET DES PRÉPROCESSEURS
# --------------------------------------------------

@st.cache_resource(
    show_spinner="Chargement du modèle TensorFlow et des préprocesseurs..."
)
def load_artifacts() -> dict[str, Any]:
    """
    Charge le modèle Keras et les préprocesseurs.

    Le modèle HDF5 est prioritaire pour éviter
    les problèmes de chargement du fichier .keras.
    """

    model_path = get_model_path()

    # --------------------------------------------------
    # Chargement du modèle
    # --------------------------------------------------

    try:
        model = tf.keras.models.load_model(
            str(model_path),
            compile=False,
        )

    except Exception as error:
        raise RuntimeError(
            f"Impossible de charger le modèle : {model_path.name}.\n"
            f"Erreur originale : {error}\n\n"
            "Vérifie que le modèle est correctement sauvegardé "
            "et compatible avec TensorFlow 2.15."
        ) from error

    # --------------------------------------------------
    # Chargement des préprocesseurs
    # --------------------------------------------------

    if BUNDLE_PATH.exists():

        bundle = joblib.load(BUNDLE_PATH)

        preprocessor = bundle["preprocessor"]

        cut_classes = list(
            bundle.get(
                "cut_classes",
                DEFAULT_CUT_CLASSES,
            )
        )

        label_to_id = dict(
            bundle.get(
                "label_to_id",
                {
                    c: i
                    for i, c in enumerate(cut_classes)
                },
            )
        )

        id_to_label = dict(
            bundle.get(
                "id_to_label",
                {
                    i: c
                    for i, c in enumerate(cut_classes)
                },
            )
        )

        num_features = list(
            bundle.get(
                "num_features",
                DEFAULT_NUM_FEATURES,
            )
        )

        cat_features = list(
            bundle.get(
                "cat_features",
                DEFAULT_CAT_FEATURES,
            )
        )

        color_order = list(
            bundle.get(
                "color_order",
                DEFAULT_COLOR_ORDER,
            )
        )

        clarity_order = list(
            bundle.get(
                "clarity_order",
                DEFAULT_CLARITY_ORDER,
            )
        )

        artifact_source = BUNDLE_PATH.name

    elif (
        ALT_PREPROCESSOR_PATH.exists()
        and ALT_ENCODER_PATH.exists()
    ):

        preprocessor = joblib.load(
            ALT_PREPROCESSOR_PATH
        )

        encoder = joblib.load(
            ALT_ENCODER_PATH
        )

        if hasattr(encoder, "classes_"):

            cut_classes = list(encoder.classes_)

            label_to_id = {
                c: int(i)
                for i, c in enumerate(cut_classes)
            }

            id_to_label = {
                int(i): c
                for i, c in enumerate(cut_classes)
            }

        else:

            cut_classes = DEFAULT_CUT_CLASSES

            label_to_id = {
                c: i
                for i, c in enumerate(cut_classes)
            }

            id_to_label = {
                i: c
                for i, c in enumerate(cut_classes)
            }

        num_features = DEFAULT_NUM_FEATURES
        cat_features = DEFAULT_CAT_FEATURES

        color_order = DEFAULT_COLOR_ORDER
        clarity_order = DEFAULT_CLARITY_ORDER

        artifact_source = (
            f"{ALT_PREPROCESSOR_PATH.name} + "
            f"{ALT_ENCODER_PATH.name}"
        )

    else:

        raise FileNotFoundError(
            "Préprocesseurs introuvables.\n"
            "Fichiers attendus :\n"
            "- diamonds_preprocessors.joblib\n"
            "ou\n"
            "- preprocessor.pkl et label_encoder.pkl"
        )

    # --------------------------------------------------
    # Vérification de la sortie du modèle
    # --------------------------------------------------

    output_shape = model.output_shape

    if isinstance(output_shape, list):
        output_shape = output_shape[0]

    if output_shape[-1] != len(cut_classes):
        raise ValueError(
            "Incompatibilité entre le modèle et les classes.\n"
            f"Sorties du modèle : {output_shape[-1]}\n"
            f"Classes du préprocesseur : {len(cut_classes)}"
        )

    # --------------------------------------------------
    # Compilation pour l'évaluation
    # --------------------------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return {
        "model": model,
        "preprocessor": preprocessor,
        "cut_classes": cut_classes,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "num_features": num_features,
        "cat_features": cat_features,
        "color_order": color_order,
        "clarity_order": clarity_order,
        "artifact_source": artifact_source,
        "model_source": model_path.name,
    }


# --------------------------------------------------
# 8. PRÉDICTION D'UN DIAMANT
# --------------------------------------------------

def predict_diamond_cut(
    features: dict[str, Any],
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """
    Valide les entrées et prédit la classe du diamant.
    """

    num_features = artifacts["num_features"]
    cat_features = artifacts["cat_features"]

    color_order = artifacts["color_order"]
    clarity_order = artifacts["clarity_order"]

    cut_classes = artifacts["cut_classes"]

    # Vérification des caractéristiques numériques
    for col in num_features:

        if col not in features:
            raise ValueError(
                f"Caractéristique manquante : {col}"
            )

        val = float(features[col])

        if not np.isfinite(val) or val <= 0:
            raise ValueError(
                f"La caractéristique '{col}' "
                "doit être un nombre strictement positif."
            )

    # Vérification des catégories
    if features.get("color") not in color_order:
        raise ValueError(
            f"Couleur invalide : {features.get('color')}"
        )

    if features.get("clarity") not in clarity_order:
        raise ValueError(
            f"Pureté invalide : {features.get('clarity')}"
        )

    # Respect de l'ordre des colonnes d'entraînement
    ordered_cols = num_features + cat_features

    row = {
        col: (
            float(features[col])
            if col in num_features
            else str(features[col])
        )
        for col in ordered_cols
    }

    input_df = pd.DataFrame(
        [row],
        columns=ordered_cols,
    )

    # Prétraitement
    X_proc = artifacts["preprocessor"].transform(
        input_df
    ).astype(np.float32)

    # Prédiction
    probs = artifacts["model"].predict(
        X_proc,
        verbose=0,
    )[0]

    probs = np.clip(probs, 0.0, 1.0)

    probs_sum = float(np.sum(probs))

    if probs_sum > 0:
        probs = probs / probs_sum

    pred_idx = int(np.argmax(probs))

    pred_class = cut_classes[pred_idx]

    confidence = float(probs[pred_idx])

    prob_dict = {
        cls: float(probs[i])
        for i, cls in enumerate(cut_classes)
    }

    return {
        "predicted_class": pred_class,
        "confidence": confidence,
        "probabilities": prob_dict,
        "ordered_input": row,
    }


# --------------------------------------------------
# 9. ÉVALUATION DU MODÈLE
# --------------------------------------------------

@st.cache_data(
    show_spinner="Calcul des performances réelles sur le jeu de test..."
)
def evaluate_model_on_test_split() -> dict[str, Any]:
    """
    Reproduit la séparation stratifiée 70/15/15
    et calcule les métriques sur le jeu de test.
    """

    artifacts = load_artifacts()

    df = load_diamonds_data()

    df_clean = df.drop_duplicates().reset_index(
        drop=True
    )

    num_features = artifacts["num_features"]
    cat_features = artifacts["cat_features"]

    cut_classes = artifacts["cut_classes"]
    label_to_id = artifacts["label_to_id"]

    X = df_clean[
        num_features + cat_features
    ]

    y = df_clean["cut"].map(
        label_to_id
    ).to_numpy(dtype=np.int32)

    if np.isnan(y).any():
        raise ValueError(
            "Certaines classes du dataset ne correspondent "
            "pas au label encoder."
        )

    # Première séparation : 70 % entraînement, 30 % temporaire
    _, X_temp, _, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=SEED,
    )

    # Deuxième séparation : 15 % validation, 15 % test
    _, X_test, _, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=SEED,
    )

    # Prétraitement du jeu de test
    X_test_proc = artifacts["preprocessor"].transform(
        X_test
    ).astype(np.float32)

    # Évaluation
    test_loss, _ = artifacts["model"].evaluate(
        X_test_proc,
        y_test,
        batch_size=256,
        verbose=0,
    )

    y_pred_proba = artifacts["model"].predict(
        X_test_proc,
        batch_size=256,
        verbose=0,
    )

    y_pred = np.argmax(
        y_pred_proba,
        axis=1,
    )

    # Matrice de confusion
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(cut_classes)),
    )

    row_sums = cm.sum(axis=1, keepdims=True)

    cm_norm = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    ) * 100.0

    # Rapport de classification
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(cut_classes)),
        target_names=cut_classes,
        output_dict=True,
        digits=4,
        zero_division=0,
    )

    report_rows = []

    for cls in cut_classes:

        row = report_dict[cls]

        report_rows.append({
            "Classe": cls,
            "Precision": round(row["precision"], 4),
            "Recall": round(row["recall"], 4),
            "F1-score": round(row["f1-score"], 4),
            "Support": int(row["support"]),
        })

    report_df = pd.DataFrame(report_rows)

    return {
        "n_total_clean": len(df_clean),
        "n_test": len(X_test),
        "test_loss": float(test_loss),
        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),
        "precision_weighted": float(
            precision_score(
                y_test,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall_weighted": float(
            recall_score(
                y_test,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_test,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "precision_macro": float(
            precision_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": cm,
        "confusion_matrix_norm": cm_norm,
        "report_df": report_df,
        "report_text": classification_report(
            y_test,
            y_pred,
            labels=np.arange(len(cut_classes)),
            target_names=cut_classes,
            digits=4,
            zero_division=0,
        ),
        "cut_classes": cut_classes,
    }


# --------------------------------------------------
# 10. HISTORIQUE DES PRÉDICTIONS
# --------------------------------------------------

def init_prediction_history() -> None:
    """Initialise l'historique des prédictions."""

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []


def add_prediction_to_history(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> None:
    """Ajoute une prédiction horodatée dans l'historique."""

    init_prediction_history()

    entry: dict[str, Any] = {
        "Date & Heure": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "carat": inputs["carat"],
        "color": inputs["color"],
        "clarity": inputs["clarity"],
        "depth": inputs["depth"],
        "table": inputs["table"],
        "price": inputs["price"],
        "x": inputs["x"],
        "y": inputs["y"],
        "z": inputs["z"],
        "Classe prédite": result["predicted_class"],
        "Confiance (%)": round(
            result["confidence"] * 100.0,
            2,
        ),
    }

    for cls, prob in result["probabilities"].items():

        entry[f"Prob_{cls} (%)"] = round(
            prob * 100.0,
            2,
        )

    st.session_state["prediction_history"].insert(
        0,
        entry,
    )
