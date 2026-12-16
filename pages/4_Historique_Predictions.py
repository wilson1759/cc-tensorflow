"""
Page 4 : Historique des prédictions effectuées durant la session et export CSV.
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

st.set_page_config(page_title="Historique | Diamond AI", page_icon="🗂️", layout="wide")
apply_custom_css()
init_prediction_history()

st.markdown(
    """
    <div class="diamond-hero">
        <div class="diamond-badge">TRAÇABILITÉ • EXPORT CSV</div>
        <h1>🗂️ Historique des Prédictions</h1>
        <p>
            Consultez l'ensemble des prédictions réalisées depuis la page <strong>Prédiction</strong>,
            analysez leur répartition et téléchargez le journal complet au format CSV.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

history = st.session_state["prediction_history"]

if not history:
    st.info(
        "Aucune prédiction enregistrée pour le moment. "
        "Rendez-vous sur la page **💎 Prédiction** et cliquez sur **Predict** pour alimenter l'historique."
    )
    st.stop()

hist_df = pd.DataFrame(history)

# KPI de l'historique
top_class = hist_df["Classe prédite"].mode().iloc[0]
mean_conf = hist_df["Confiance (%)"].mean()

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(render_kpi_card("Prédictions réalisées", f"{len(hist_df)}", "Session active"), unsafe_allow_html=True)
with c2:
    st.markdown(render_kpi_card("Classe la plus fréquente", top_class, "Mode statistique"), unsafe_allow_html=True)
with c3:
    st.markdown(render_kpi_card("Confiance moyenne", f"{mean_conf:.2f} %", "Moyenne des scores max"), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Barre d'actions : filtre + téléchargement CSV + réinitialisation
col_filter, col_dl, col_clear = st.columns([2.2, 1.0, 0.8])
with col_filter:
    classes_present = sorted(hist_df["Classe prédite"].unique().tolist())
    filter_cls = st.multiselect(
        "Filtrer par classe prédite :",
        options=classes_present,
        default=classes_present,
    )

filtered_df = hist_df[hist_df["Classe prédite"].isin(filter_cls)] if filter_cls else hist_df.iloc[0:0]

with col_dl:
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8-sig")
    st.write("")
    st.download_button(
        label="⬇️ Télécharger l'historique (CSV)",
        data=csv_bytes,
        file_name="historique_predictions_diamants.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )

with col_clear:
    st.write("")
    if st.button("🗑️ Vider", width="stretch"):
        st.session_state["prediction_history"] = []
        st.session_state.pop("last_prediction", None)
        st.rerun()

st.dataframe(filtered_df, width="stretch", hide_index=True)

if len(filtered_df) > 0:
    counts = filtered_df["Classe prédite"].value_counts().reset_index()
    counts.columns = ["Classe prédite", "Nombre"]
    fig = px.bar(
        counts,
        x="Classe prédite",
        y="Nombre",
        color="Classe prédite",
        text="Nombre",
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Répartition des classes prédites dans l'historique",
    )
    fig.update_traces(textposition="outside", showlegend=False)
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(range=[0, counts["Nombre"].max() * 1.2], gridcolor="#E2E8F0"),
        height=340,
    )
    st.plotly_chart(fig, width="stretch")
