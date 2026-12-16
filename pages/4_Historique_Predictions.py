
"""
Page 4 : Historique des prédictions effectuées durant la session
et export CSV.
Compatible avec Streamlit 1.40.2.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (
    DIAMOND_COLORS,
    apply_custom_css,
    init_prediction_history,
    render_kpi_card,
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Historique | Diamond AI",
    page_icon="🗂️",
    layout="wide",
)

apply_custom_css()
init_prediction_history()

# --------------------------------------------------
# 2. EN-TÊTE
# --------------------------------------------------

st.markdown(
    """
    <div class="diamond-hero">
        <div class="diamond-badge">TRAÇABILITÉ • EXPORT CSV</div>
        <h1>🗂️ Historique des Prédictions</h1>
        <p>
            Consultez l'ensemble des prédictions réalisées depuis
            la page <strong>Prédiction</strong>, analysez leur répartition
            et téléchargez le journal complet au format CSV.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 3. RÉCUPÉRATION DES DONNÉES
# --------------------------------------------------

history = st.session_state.get("prediction_history", [])

if not history:
    st.info(
        "Aucune prédiction enregistrée pour le moment. "
        "Rendez-vous sur la page **💎 Prédiction** et cliquez "
        "sur **Predict** pour alimenter l'historique."
    )
    st.stop()

hist_df = pd.DataFrame(history)

required_columns = [
    "Classe prédite",
    "Confiance (%)",
]

missing_columns = [
    column
    for column in required_columns
    if column not in hist_df.columns
]

if missing_columns:
    st.error(
        f"Colonnes manquantes dans l'historique : {missing_columns}"
    )
    st.stop()

# Conversion sécurisée
hist_df["Confiance (%)"] = pd.to_numeric(
    hist_df["Confiance (%)"],
    errors="coerce",
)

hist_df = hist_df.dropna(
    subset=["Classe prédite"]
).copy()

if hist_df.empty:
    st.warning("Aucune prédiction exploitable dans l'historique.")
    st.stop()

# --------------------------------------------------
# 4. INDICATEURS KPI
# --------------------------------------------------

st.subheader("Indicateurs de l'historique")

top_classes = hist_df["Classe prédite"].mode()

top_class = (
    str(top_classes.iloc[0])
    if not top_classes.empty
    else "Indisponible"
)

mean_conf = hist_df["Confiance (%)"].mean()

mean_conf_text = (
    f"{mean_conf:.2f} %"
    if pd.notna(mean_conf)
    else "Indisponible"
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        render_kpi_card(
            "Prédictions réalisées",
            str(len(hist_df)),
            "Session active",
        ),
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        render_kpi_card(
            "Classe la plus fréquente",
            top_class,
            "Mode statistique",
        ),
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        render_kpi_card(
            "Confiance moyenne",
            mean_conf_text,
            "Moyenne des scores max",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# --------------------------------------------------
# 5. FILTRAGE
# --------------------------------------------------

st.subheader("Historique des prédictions")

classes_present = sorted(
    hist_df["Classe prédite"]
    .astype(str)
    .unique()
    .tolist()
)

col_filter, col_export, col_clear = st.columns(
    [2.2, 1.0, 0.8]
)

with col_filter:
    filter_cls = st.multiselect(
        "Filtrer par classe prédite :",
        options=classes_present,
        default=classes_present,
    )

if filter_cls:
    filtered_df = hist_df[
        hist_df["Classe prédite"].astype(str).isin(filter_cls)
    ].copy()
else:
    filtered_df = hist_df.iloc[0:0].copy()

# --------------------------------------------------
# 6. EXPORT CSV
# --------------------------------------------------

with col_export:

    st.write("")

    csv_bytes = filtered_df.to_csv(
        index=False,
    ).encode("utf-8-sig")

    # Aucun paramètre width : compatibilité Streamlit 1.40.2
    st.download_button(
        "⬇️ Télécharger CSV",
        csv_bytes,
        "historique_predictions_diamants.csv",
        "text/csv",
        type="primary",
    )

# --------------------------------------------------
# 7. SUPPRESSION DE L'HISTORIQUE
# --------------------------------------------------

with col_clear:

    st.write("")

    # Aucun paramètre width
    if st.button(
        "🗑️ Vider",
        help="Supprimer toutes les prédictions de la session",
    ):
        st.session_state["prediction_history"] = []
        st.session_state.pop("last_prediction", None)
        st.rerun()

# --------------------------------------------------
# 8. TABLEAU DÉTAILLÉ
# --------------------------------------------------

st.subheader("Journal détaillé")

if filtered_df.empty:

    st.warning(
        "Aucune prédiction ne correspond au filtre sélectionné."
    )

else:

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"{len(filtered_df)} prédiction(s) affichée(s) "
        f"sur {len(hist_df)} enregistrée(s)."
    )

# --------------------------------------------------
# 9. GRAPHIQUE
# --------------------------------------------------

st.markdown("---")

st.subheader("Répartition des classes prédites")

if not filtered_df.empty:

    counts = (
        filtered_df["Classe prédite"]
        .value_counts()
        .rename_axis("Classe prédite")
        .reset_index(name="Nombre")
    )

    fig = px.bar(
        counts,
        x="Classe prédite",
        y="Nombre",
        color="Classe prédite",
        text="Nombre",
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Répartition des classes prédites dans l'historique",
    )

    fig.update_traces(
        textposition="outside",
        showlegend=False,
    )

    max_count = counts["Nombre"].max()

    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(
            range=[0, max_count * 1.2],
            gridcolor="#E2E8F0",
        ),
        height=340,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

else:

    st.info(
        "Aucune donnée disponible pour afficher le graphique."
    )

# --------------------------------------------------
# 10. CONCLUSION
# --------------------------------------------------

st.markdown("---")

st.success(
    "Gestion de l'historique terminée. "
    "Vous pouvez consulter, filtrer, exporter et réinitialiser "
    "vos prédictions."
)
