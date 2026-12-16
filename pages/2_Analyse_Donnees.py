"""
Page 2 : Analyse exploratoire interactive des données (`diamonds.csv`) avec Pandas, Plotly et Seaborn.
"""

import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import seaborn as sns
import streamlit as st

from utils import (
    DIAMOND_COLORS,
    apply_custom_css,
    init_prediction_history,
    load_artifacts,
    load_diamonds_data,
)

st.set_page_config(page_title="Analyse des Données | Diamond AI", page_icon="📊", layout="wide")
apply_custom_css()
init_prediction_history()

st.markdown(
    """
    <div class="diamond-hero">
        <div class="diamond-badge">EXPLORATION DE DONNÉES • PANDAS • PLOTLY • SEABORN</div>
        <h1>📊 Analyse Exploratoire des Données</h1>
        <p>
            Visualisations interactives des caractéristiques physiques, catégorielles et des corrélations sur
            <code>diamonds.csv</code>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    df = load_diamonds_data()
    artifacts = load_artifacts()
except Exception as exc:
    st.error(f"Erreur de chargement : {exc}")
    st.stop()

cut_classes = artifacts["cut_classes"]
color_order = artifacts["color_order"]
clarity_order = artifacts["clarity_order"]
num_features = artifacts["num_features"]

# Filtre interactif par qualité de taille
selected_cuts = st.multiselect(
    "Filtrer par qualité de taille (`cut`) :",
    options=cut_classes,
    default=cut_classes,
)

if not selected_cuts:
    st.warning("Veuillez sélectionner au moins une classe `cut`.")
    st.stop()

df_filtered = df[df["cut"].isin(selected_cuts)]

# 1. Aperçu & Statistiques descriptives
st.subheader("1. Aperçu du dataset et statistiques descriptives")
tab_preview, tab_stats_num, tab_stats_cat = st.tabs(
    ["Aperçu des lignes", "Statistiques numériques", "Statistiques catégorielles & Qualité"]
)

with tab_preview:
    n_preview = st.slider("Nombre de lignes à afficher", 5, 50, 10)
    st.dataframe(df_filtered.head(n_preview), width="stretch")
    st.caption(f"Sous-ensemble affiché : {len(df_filtered):,} lignes × {df_filtered.shape[1]} colonnes.")

with tab_stats_num:
    st.dataframe(df_filtered[num_features].describe().T.round(4), width="stretch")

with tab_stats_cat:
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Variables catégorielles**")
        st.dataframe(df_filtered[["cut", "color", "clarity"]].describe().T, width="stretch")
    with c2:
        st.write("**Contrôle qualité des données**")
        qc_df = df.isnull().sum().reset_index()
        qc_df.columns = ["Colonne", "Valeurs manquantes"]
        qc_df["Type"] = [str(df[c].dtype) for c in qc_df["Colonne"]]
        st.dataframe(qc_df, width="stretch", hide_index=True)

st.markdown("---")

# 2. Distributions de cut et carat
st.subheader("2. Distribution de `cut` et `carat`")
col_left, col_right = st.columns(2, gap="large")

with col_left:
    cut_counts = (
        df_filtered["cut"]
        .value_counts()
        .reindex([c for c in cut_classes if c in selected_cuts])
        .reset_index()
    )
    cut_counts.columns = ["cut", "Effectif"]
    fig_cut = px.bar(
        cut_counts,
        x="cut",
        y="Effectif",
        color="cut",
        text="Effectif",
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Distribution de la variable cible `cut`",
    )
    fig_cut.update_traces(textposition="outside", showlegend=False)
    fig_cut.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(range=[0, cut_counts["Effectif"].max() * 1.15], gridcolor="#E2E8F0"),
        height=400,
    )
    st.plotly_chart(fig_cut, width="stretch")

with col_right:
    fig_carat = px.histogram(
        df_filtered,
        x="carat",
        nbins=45,
        color="cut",
        category_orders={"cut": cut_classes},
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Distribution de `carat` selon `cut`",
        opacity=0.78,
    )
    fig_carat.update_layout(
        barmode="overlay",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(gridcolor="#E2E8F0"),
        height=400,
    )
    st.plotly_chart(fig_carat, width="stretch")

# 3. Analyse de color et clarity
st.subheader("3. Analyse de `color` et `clarity` selon la qualité de taille")
col_c1, col_c2 = st.columns(2, gap="large")

with col_c1:
    color_ct = (
        df_filtered.groupby(["color", "cut"])
        .size()
        .reset_index(name="Effectif")
    )
    fig_color = px.bar(
        color_ct,
        x="color",
        y="Effectif",
        color="cut",
        barmode="group",
        category_orders={"color": color_order, "cut": cut_classes},
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Analyse de `color` par classe `cut`",
    )
    fig_color.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="#FFFFFF", height=400)
    st.plotly_chart(fig_color, width="stretch")

with col_c2:
    clarity_ct = (
        df_filtered.groupby(["clarity", "cut"])
        .size()
        .reset_index(name="Effectif")
    )
    fig_clarity = px.bar(
        clarity_ct,
        x="clarity",
        y="Effectif",
        color="cut",
        barmode="group",
        category_orders={"clarity": clarity_order, "cut": cut_classes},
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Analyse de `clarity` par classe `cut`",
    )
    fig_clarity.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="#FFFFFF", height=400)
    st.plotly_chart(fig_clarity, width="stretch")

# 4. Heatmap des corrélations (Plotly interactif + Seaborn)
st.subheader("4. Heatmap des corrélations des variables numériques")
corr_matrix = df_filtered[num_features].corr()

heat_mode = st.radio(
    "Mode d'affichage de la heatmap :",
    options=["Plotly (interactif)", "Seaborn (statique haute résolution)"],
    horizontal=True,
)

if heat_mode == "Plotly (interactif)":
    fig_corr = px.imshow(
        corr_matrix.round(2),
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Tealrose",
        zmin=-1,
        zmax=1,
        title="Matrice de corrélation interactive (variables numériques)",
    )
    fig_corr.update_layout(height=520, paper_bgcolor="#FFFFFF")
    st.plotly_chart(fig_corr, width="stretch")
else:
    fig_sb, ax = plt.subplots(figsize=(9, 6))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Matrice de corrélation (Seaborn)")
    st.pyplot(fig_sb, width="stretch")
    plt.close(fig_sb)
