"""
Page 1 : Prédiction interactive de la qualité de taille ('cut') d'un diamant.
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

st.set_page_config(page_title="Prédiction | Diamond AI", page_icon="💎", layout="wide")
apply_custom_css()
init_prediction_history()

st.markdown(
    """
    <div class="diamond-hero">
        <div class="diamond-badge">INFÉRENCE TEMPS RÉEL • MODÈLE TENSORFLOW / KERAS</div>
        <h1>💎 Prédiction de la Qualité de Taille</h1>
        <p>
            Ajustez les caractéristiques physiques et gemmologiques du diamant ci-dessous puis cliquez sur
            <strong>Predict</strong> pour obtenir la prédiction du réseau de neurones et les probabilités associées.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    artifacts = load_artifacts()
    df = load_diamonds_data()
except Exception as exc:
    st.error(f"Impossible de charger le modèle ou les données : {exc}")
    st.stop()

# Bornes réelles issues du dataset pour des sliders réalistes
df_valid_dims = df[(df["x"] > 0) & (df["y"] > 0) & (df["z"] > 0)]

st.info(
    "ℹ️ Le modèle entraîné dans `bissa_williams.ipynb` utilise les **9 variables d'entrée** du dataset "
    "(`carat`, `depth`, `table`, `price`, `x`, `y`, `z`, `color`, `clarity`) dans leur ordre exact d'entraînement."
)

col_form, col_result = st.columns([1.05, 1.0], gap="large")

with col_form:
    with st.form("prediction_form"):
        st.subheader("🔧 Caractéristiques du diamant")

        c1, c2 = st.columns(2)
        with c1:
            carat = st.slider(
                "Carat (poids)",
                min_value=float(df["carat"].min()),
                max_value=float(round(df["carat"].max(), 2)),
                value=0.70,
                step=0.01,
            )
            depth = st.slider(
                "Depth (% profondeur totale)",
                min_value=float(df["depth"].min()),
                max_value=float(df["depth"].max()),
                value=61.8,
                step=0.1,
            )
            table = st.slider(
                "Table (% largeur supérieure)",
                min_value=float(df["table"].min()),
                max_value=float(df["table"].max()),
                value=56.0,
                step=0.1,
            )
            price = st.slider(
                "Price (USD)",
                min_value=int(df["price"].min()),
                max_value=int(df["price"].max()),
                value=2850,
                step=25,
            )

        with c2:
            x = st.slider(
                "x — Longueur (mm)",
                min_value=float(round(df_valid_dims["x"].min(), 2)),
                max_value=float(round(df_valid_dims["x"].max(), 2)),
                value=5.70,
                step=0.01,
            )
            y = st.slider(
                "y — Largeur (mm)",
                min_value=float(round(df_valid_dims["y"].min(), 2)),
                max_value=float(round(df_valid_dims["y"].max(), 2)),
                value=5.73,
                step=0.01,
            )
            z = st.slider(
                "z — Profondeur (mm)",
                min_value=float(round(df_valid_dims["z"].min(), 2)),
                max_value=float(round(df_valid_dims["z"].max(), 2)),
                value=3.53,
                step=0.01,
            )
            color = st.selectbox(
                "Color (Couleur : D = meilleure → J)",
                options=artifacts["color_order"],
                index=1,
            )
            clarity = st.selectbox(
                "Clarity (Pureté : I1 → IF = sans défaut)",
                options=artifacts["clarity_order"],
                index=4,
            )

        submitted = st.form_submit_button("🔮 Predict", type="primary", width="stretch")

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
            res = predict_diamond_cut(features_input, artifacts)
            add_prediction_to_history(features_input, res)
            st.session_state["last_prediction"] = res
            st.success("Prédiction effectuée et enregistrée dans l'historique.")
        except ValueError as err:
            st.error(f"Entrée invalide : {err}")
        except Exception as err:
            st.error(f"Erreur lors de l'inférence : {err}")

    last_res = st.session_state.get("last_prediction")
    if last_res is None:
        st.markdown(
            """
            <div class="info-panel">
                <h3>En attente d'une prédiction</h3>
                <p>
                    Réglez les paramètres du diamant à gauche puis cliquez sur <strong>Predict</strong> pour afficher :
                </p>
                <ul>
                    <li>La classe prédite parmi les 5 qualités de taille ;</li>
                    <li>L'indicateur visuel de confiance du modèle ;</li>
                    <li>La distribution complète des probabilités Softmax.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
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
                <div class="pred-title">Qualité de taille prédite</div>
                <div class="pred-class">{last_res['predicted_class']}</div>
                <div class="pred-conf">Confiance : {conf_pct:.2f} % — {conf_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Jauge de confiance Plotly
        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(conf_pct, 2),
                number={"suffix": " %", "font": {"size": 28, "color": "#0B132B"}},
                title={"text": "Indicateur de confiance", "font": {"size": 15, "color": "#1C2541"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#06B6D4"},
                    "bgcolor": "#F1F5F9",
                    "steps": [
                        {"range": [0, 50], "color": "#E0F2FE"},
                        {"range": [50, 80], "color": "#BAE6FD"},
                        {"range": [80, 100], "color": "#99F6E4"},
                    ],
                    "threshold": {"line": {"color": "#0B132B", "width": 3}, "thickness": 0.75, "value": conf_pct},
                },
            )
        )
        gauge_fig.update_layout(height=230, margin=dict(t=45, b=10, l=25, r=25), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(gauge_fig, width="stretch")

        # Tableau + graphique des probabilités des 5 classes
        prob_df = pd.DataFrame(
            {
                "Classe": list(last_res["probabilities"].keys()),
                "Probabilité (%)": [round(v * 100.0, 2) for v in last_res["probabilities"].values()],
            }
        )

        bar_fig = px.bar(
            prob_df,
            x="Probabilité (%)",
            y="Classe",
            orientation="h",
            color="Classe",
            text=prob_df["Probabilité (%)"].apply(lambda v: f"{v:.2f} %"),
            color_discrete_sequence=DIAMOND_COLORS["palette"],
            title="Probabilités Softmax des 5 classes",
        )
        bar_fig.update_traces(textposition="outside", showlegend=False)
        bar_fig.update_layout(
            height=290,
            xaxis=dict(range=[0, 112], gridcolor="#E2E8F0"),
            yaxis=dict(categoryorder="array", categoryarray=artifacts["cut_classes"]),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="#FFFFFF",
            margin=dict(t=45, b=15, l=15, r=20),
        )
        st.plotly_chart(bar_fig, width="stretch")

        st.dataframe(prob_df, width="stretch", hide_index=True)
