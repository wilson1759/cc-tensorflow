
"""
Page 1 : Prédiction interactive de la qualité de taille ('cut') d'un diamant.
Compatible avec Streamlit 1.40.2 et TensorFlow 2.15.0.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    DIAMOND_COLORS,
    add_prediction_to_history,
    apply_custom_css,
    init_prediction_history,
    load_artifacts,
    load_diamonds_data,
    predict_diamond_cut,
)

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Prédiction | Diamond AI",
    page_icon="💎",
    layout="wide",
)

apply_custom_css()
init_prediction_history()

# ---------------------------------------------------------
# EN-TÊTE
# ---------------------------------------------------------

st.markdown(
    """
    <div class="diamond-hero">
        <div class="diamond-badge">
            INFÉRENCE TEMPS RÉEL • MODÈLE TENSORFLOW / KERAS
        </div>
        <h1>💎 Prédiction de la Qualité de Taille</h1>
        <p>
            Ajustez les caractéristiques physiques et gemmologiques
            du diamant puis cliquez sur <strong>Predict</strong>
            pour obtenir la prédiction du réseau de neurones.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# CHARGEMENT DES RESSOURCES
# ---------------------------------------------------------

try:
    artifacts = load_artifacts()
    df = load_diamonds_data()

except Exception as exc:
    st.error(
        f"Impossible de charger le modèle ou les données : {exc}"
    )
    st.stop()

# Vérification du dataset
required_columns = [
    "carat", "depth", "table", "price",
    "x", "y", "z", "color", "clarity",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        f"Colonnes manquantes dans le dataset : {missing_columns}"
    )
    st.stop()

df_valid_dims = df[
    (df["x"] > 0) &
    (df["y"] > 0) &
    (df["z"] > 0)
]

if df_valid_dims.empty:
    st.error("Aucune dimension valide trouvée dans le dataset.")
    st.stop()

st.info(
    "ℹ️ Le modèle entraîné dans `bissa_williams.ipynb` "
    "utilise les 9 variables d'entrée : "
    "`carat`, `depth`, `table`, `price`, `x`, `y`, `z`, "
    "`color` et `clarity`."
)

# ---------------------------------------------------------
# DISPOSITION
# ---------------------------------------------------------

col_form, col_result = st.columns(
    [1.05, 1.0],
    gap="large",
)

# ---------------------------------------------------------
# FORMULAIRE DE PRÉDICTION
# ---------------------------------------------------------

with col_form:

    with st.form("prediction_form"):

        st.subheader("🔧 Caractéristiques du diamant")

        c1, c2 = st.columns(2)

        with c1:

            carat = st.slider(
                "Carat (poids)",
                min_value=float(df["carat"].min()),
                max_value=float(df["carat"].max()),
                value=float(min(0.70, df["carat"].max())),
                step=0.01,
            )

            depth = st.slider(
                "Depth (% profondeur totale)",
                min_value=float(df["depth"].min()),
                max_value=float(df["depth"].max()),
                value=float(min(61.8, df["depth"].max())),
                step=0.1,
            )

            table = st.slider(
                "Table (% largeur supérieure)",
                min_value=float(df["table"].min()),
                max_value=float(df["table"].max()),
                value=float(min(56.0, df["table"].max())),
                step=0.1,
            )

            price = st.slider(
                "Price (USD)",
                min_value=int(df["price"].min()),
                max_value=int(df["price"].max()),
                value=int(min(2850, df["price"].max())),
                step=25,
            )

        with c2:

            x = st.slider(
                "x — Longueur (mm)",
                min_value=float(df_valid_dims["x"].min()),
                max_value=float(df_valid_dims["x"].max()),
                value=float(
                    min(5.70, df_valid_dims["x"].max())
                ),
                step=0.01,
            )

            y = st.slider(
                "y — Largeur (mm)",
                min_value=float(df_valid_dims["y"].min()),
                max_value=float(df_valid_dims["y"].max()),
                value=float(
                    min(5.73, df_valid_dims["y"].max())
                ),
                step=0.01,
            )

            z = st.slider(
                "z — Profondeur (mm)",
                min_value=float(df_valid_dims["z"].min()),
                max_value=float(df_valid_dims["z"].max()),
                value=float(
                    min(3.53, df_valid_dims["z"].max())
                ),
                step=0.01,
            )

            color = st.selectbox(
                "Color (Couleur : D = meilleure → J)",
                options=artifacts["color_order"],
                index=min(1, len(artifacts["color_order"]) - 1),
            )

            clarity = st.selectbox(
                "Clarity (Pureté : I1 → IF = sans défaut)",
                options=artifacts["clarity_order"],
                index=min(4, len(artifacts["clarity_order"]) - 1),
            )

        # Compatible avec Streamlit 1.40.2
        submitted = st.form_submit_button(
            "🔮 Predict",
            type="primary",
            use_container_width=True,
        )

# ---------------------------------------------------------
# AFFICHAGE DES RÉSULTATS
# ---------------------------------------------------------

with col_result:

    st.subheader("📊 Résultat de la classification")

    if submitted:

        features_input = {
            "carat": carat,
            "depth": depth,
            "table": table,
            "price": price,
            "x": x,
            "y": y,
            "z": z,
            "color": color,
            "clarity": clarity,
        }

        try:

            res = predict_diamond_cut(
                features_input,
                artifacts,
            )

            add_prediction_to_history(
                features_input,
                res,
            )

            st.session_state["last_prediction"] = res

            st.success(
                "Prédiction effectuée et enregistrée dans l'historique."
            )

        except ValueError as err:

            st.error(f"Entrée invalide : {err}")

        except Exception as err:

            st.error(f"Erreur lors de l'inférence : {err}")

    # -----------------------------------------------------
    # RÉCUPÉRATION DE LA DERNIÈRE PRÉDICTION
    # -----------------------------------------------------

    last_res = st.session_state.get("last_prediction")

    if last_res is None:

        st.markdown(
            """
            <div class="info-panel">
                <h3>En attente d'une prédiction</h3>
                <p>
                    Réglez les paramètres du diamant à gauche
                    puis cliquez sur <strong>Predict</strong>.
                </p>
                <ul>
                    <li>La classe prédite parmi les 5 qualités ;</li>
                    <li>L'indicateur visuel de confiance ;</li>
                    <li>La distribution des probabilités Softmax.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        # -------------------------------------------------
        # INDICATEUR DE CONFIANCE
        # -------------------------------------------------

        conf_pct = last_res["confidence"] * 100.0

        if conf_pct >= 80:
            conf_label = "Confiance élevée"

        elif conf_pct >= 55:
            conf_label = "Confiance modérée"

        else:
            conf_label = "Confiance incertaine (classes proches)"

        st.markdown(
            f"""
            <div class="prediction-result-card">
                <div class="pred-title">
                    Qualité de taille prédite
                </div>
                <div class="pred-class">
                    {last_res['predicted_class']}
                </div>
                <div class="pred-conf">
                    Confiance : {conf_pct:.2f} % — {conf_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # -------------------------------------------------
        # JAUGE DE CONFIANCE
        # -------------------------------------------------

        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(conf_pct, 2),
                number={
                    "suffix": " %",
                    "font": {
                        "size": 28,
                        "color": "#0B132B",
                    },
                },
                title={
                    "text": "Indicateur de confiance",
                    "font": {
                        "size": 15,
                        "color": "#1C2541",
                    },
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickwidth": 1,
                    },
                    "bar": {
                        "color": "#06B6D4",
                    },
                    "bgcolor": "#F1F5F9",
                    "steps": [
                        {
                            "range": [0, 50],
                            "color": "#E0F2FE",
                        },
                        {
                            "range": [50, 80],
                            "color": "#BAE6FD",
                        },
                        {
                            "range": [80, 100],
                            "color": "#99F6E4",
                        },
                    ],
                    "threshold": {
                        "line": {
                            "color": "#0B132B",
                            "width": 3,
                        },
                        "thickness": 0.75,
                        "value": conf_pct,
                    },
                },
            )
        )

        gauge_fig.update_layout(
            height=230,
            margin=dict(
                t=45,
                b=10,
                l=25,
                r=25,
            ),
            paper_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(
            gauge_fig,
            use_container_width=True,
        )

        # -------------------------------------------------
        # PROBABILITÉS DES 5 CLASSES
        # -------------------------------------------------

        prob_df = pd.DataFrame(
            {
                "Classe": list(
                    last_res["probabilities"].keys()
                ),
                "Probabilité (%)": [
                    round(v * 100.0, 2)
                    for v in last_res["probabilities"].values()
                ],
            }
        )

        bar_fig = px.bar(
            prob_df,
            x="Probabilité (%)",
            y="Classe",
            orientation="h",
            color="Classe",
            text=prob_df["Probabilité (%)"].apply(
                lambda v: f"{v:.2f} %"
            ),
            color_discrete_sequence=DIAMOND_COLORS["palette"],
            title="Probabilités Softmax des 5 classes",
        )

        bar_fig.update_traces(
            textposition="outside",
            showlegend=False,
        )

        bar_fig.update_layout(
            height=290,
            xaxis=dict(
                range=[0, 112],
                gridcolor="#E2E8F0",
            ),
            yaxis=dict(
                categoryorder="array",
                categoryarray=artifacts["cut_classes"],
            ),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="#FFFFFF",
            margin=dict(
                t=45,
                b=15,
                l=15,
                r=20,
            ),
        )

        st.plotly_chart(
            bar_fig,
            use_container_width=True,
        )

        # -------------------------------------------------
        # TABLEAU DES PROBABILITÉS
        # -------------------------------------------------

        st.dataframe(
            prob_df,
            use_container_width=True,
            hide_index=True,
        )
