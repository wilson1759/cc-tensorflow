
"""
Page 2 : Analyse exploratoire interactive des données (diamonds.csv)
avec Pandas, Plotly et Seaborn.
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

# --------------------------------------------------
# 1. CONFIGURATION DE LA PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="Analyse des Données | Diamond AI",
    page_icon="📊",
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
        <div class="diamond-badge">
            EXPLORATION DE DONNÉES • PANDAS • PLOTLY • SEABORN
        </div>
        <h1>📊 Analyse Exploratoire des Données</h1>
        <p>
            Visualisations interactives des caractéristiques physiques,
            catégorielles et des corrélations sur diamonds.csv.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 3. CHARGEMENT DES DONNÉES
# --------------------------------------------------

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

# --------------------------------------------------
# 4. FILTRAGE INTERACTIF
# --------------------------------------------------

st.subheader("Filtrage des données")

selected_cuts = st.multiselect(
    "Filtrer par qualité de taille (`cut`) :",
    options=cut_classes,
    default=cut_classes,
)

if not selected_cuts:
    st.warning("Veuillez sélectionner au moins une classe `cut`.")
    st.stop()

df_filtered = df[df["cut"].isin(selected_cuts)]

st.metric(
    "Nombre de diamants sélectionnés",
    f"{len(df_filtered):,}",
)

# --------------------------------------------------
# 5. APERÇU ET STATISTIQUES DESCRIPTIVES
# --------------------------------------------------

st.subheader("1. Aperçu du dataset et statistiques descriptives")

tab_preview, tab_stats_num, tab_stats_cat = st.tabs(
    [
        "Aperçu des lignes",
        "Statistiques numériques",
        "Statistiques catégorielles & Qualité",
    ]
)

with tab_preview:

    n_preview = st.slider(
        "Nombre de lignes à afficher",
        min_value=5,
        max_value=50,
        value=10,
    )

    st.dataframe(
        df_filtered.head(n_preview),
        use_container_width=True,
    )

    st.caption(
        f"Sous-ensemble affiché : {len(df_filtered):,} lignes "
        f"× {df_filtered.shape[1]} colonnes."
    )

with tab_stats_num:

    st.write("**Statistiques des variables numériques**")

    st.dataframe(
        df_filtered[num_features].describe().T.round(4),
        use_container_width=True,
    )

with tab_stats_cat:

    c1, c2 = st.columns(2)

    with c1:

        st.write("**Variables catégorielles**")

        st.dataframe(
            df_filtered[["cut", "color", "clarity"]].describe().T,
            use_container_width=True,
        )

    with c2:

        st.write("**Contrôle qualité des données**")

        qc_df = df.isnull().sum().reset_index()

        qc_df.columns = [
            "Colonne",
            "Valeurs manquantes",
        ]

        qc_df["Type"] = [
            str(df[c].dtype)
            for c in qc_df["Colonne"]
        ]

        st.dataframe(
            qc_df,
            use_container_width=True,
            hide_index=True,
        )

st.markdown("---")

# --------------------------------------------------
# 6. DISTRIBUTION DE CUT ET CARAT
# --------------------------------------------------

st.subheader("2. Distribution de `cut` et `carat`")

col_left, col_right = st.columns(2, gap="large")

with col_left:

    cut_counts = (
        df_filtered["cut"]
        .value_counts()
        .reindex(
            [c for c in cut_classes if c in selected_cuts],
            fill_value=0,
        )
        .rename_axis("cut")
        .reset_index(name="Effectif")
    )

    fig_cut = px.bar(
        cut_counts,
        x="cut",
        y="Effectif",
        color="cut",
        text="Effectif",
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Distribution de la variable cible `cut`",
    )

    fig_cut.update_traces(
        textposition="outside",
        showlegend=False,
    )

    max_count = (
        cut_counts["Effectif"].max()
        if not cut_counts.empty
        else 1
    )

    fig_cut.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF",
        yaxis=dict(
            range=[0, max_count * 1.15],
            gridcolor="#E2E8F0",
        ),
        height=400,
    )

    st.plotly_chart(
        fig_cut,
        use_container_width=True,
    )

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

    st.plotly_chart(
        fig_carat,
        use_container_width=True,
    )

# --------------------------------------------------
# 7. ANALYSE DE COLOR ET CLARITY
# --------------------------------------------------

st.subheader(
    "3. Analyse de `color` et `clarity` selon la qualité de taille"
)

col_c1, col_c2 = st.columns(2, gap="large")

with col_c1:

    color_ct = (
        df_filtered
        .groupby(["color", "cut"])
        .size()
        .reset_index(name="Effectif")
    )

    fig_color = px.bar(
        color_ct,
        x="color",
        y="Effectif",
        color="cut",
        barmode="group",
        category_orders={
            "color": color_order,
            "cut": cut_classes,
        },
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Analyse de `color` par classe `cut`",
    )

    fig_color.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF",
        height=400,
    )

    st.plotly_chart(
        fig_color,
        use_container_width=True,
    )

with col_c2:

    clarity_ct = (
        df_filtered
        .groupby(["clarity", "cut"])
        .size()
        .reset_index(name="Effectif")
    )

    fig_clarity = px.bar(
        clarity_ct,
        x="clarity",
        y="Effectif",
        color="cut",
        barmode="group",
        category_orders={
            "clarity": clarity_order,
            "cut": cut_classes,
        },
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Analyse de `clarity` par classe `cut`",
    )

    fig_clarity.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF",
        height=400,
    )

    st.plotly_chart(
        fig_clarity,
        use_container_width=True,
    )

# --------------------------------------------------
# 8. HEATMAP DES CORRÉLATIONS
# --------------------------------------------------

st.subheader(
    "4. Heatmap des corrélations des variables numériques"
)

corr_matrix = df_filtered[num_features].corr()

heat_mode = st.radio(
    "Mode d'affichage de la heatmap :",
    options=[
        "Plotly (interactif)",
        "Seaborn (statique haute résolution)",
    ],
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
        title="Matrice de corrélation interactive",
    )

    fig_corr.update_layout(
        height=520,
        paper_bgcolor="#FFFFFF",
    )

    st.plotly_chart(
        fig_corr,
        use_container_width=True,
    )

else:

    fig_sb, ax = plt.subplots(figsize=(9, 6))

    mask = np.triu(
        np.ones_like(corr_matrix, dtype=bool),
        k=1,
    )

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

    st.pyplot(
        fig_sb,
        use_container_width=True,
    )

    plt.close(fig_sb)

# --------------------------------------------------
# 9. CONCLUSION
# --------------------------------------------------

st.markdown("---")

st.subheader("5. Synthèse de l'analyse")

st.write(
    f"""
    - **Nombre de diamants analysés :** {len(df_filtered):,}
    - **Nombre de classes sélectionnées :** {len(selected_cuts)}
    - **Variables numériques étudiées :** {len(num_features)}
    - **Nombre de variables du dataset :** {df_filtered.shape[1]}
    """
)

st.success(
    "Analyse exploratoire terminée. "
    "Utilisez les filtres et les visualisations pour approfondir "
    "l'étude du dataset."
)
