
"""
Page 3 : Performances réelles du modèle TensorFlow/Keras
sur le jeu de test indépendant.
"""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    DIAMOND_COLORS,
    apply_custom_css,
    evaluate_model_on_test_split,
    init_prediction_history,
    load_artifacts,
    render_kpi_card,
)

# --------------------------------------------------
# 1. CONFIGURATION DE LA PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="Performance du Modèle | Diamond AI",
    page_icon="📈",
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
            ÉVALUATION RÉELLE • JEU DE TEST STRATIFIÉ (15 %)
        </div>
        <h1>📈 Performance du Modèle</h1>
        <p>
            Toutes les métriques ci-dessous sont calculées en direct
            à partir du modèle entraîné
            <code>best_diamonds_model.keras</code> sur les échantillons
            de test indépendants (<code>random_state=42</code>).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 3. CHARGEMENT ET ÉVALUATION DU MODÈLE
# --------------------------------------------------

try:
    artifacts = load_artifacts()
    metrics = evaluate_model_on_test_split()

except Exception as exc:
    st.error(f"Impossible d'évaluer le modèle : {exc}")
    st.stop()

# --------------------------------------------------
# 4. CARTES KPI
# --------------------------------------------------

st.subheader("Indicateurs globaux de performance")

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        render_kpi_card(
            "Accuracy (Test)",
            f"{metrics['accuracy'] * 100:.2f} %",
            (
                f"Test Loss : {metrics['test_loss']:.4f} "
                f"({metrics['n_test']:,} échantillons)"
            ).replace(",", " "),
        ),
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        render_kpi_card(
            "Precision (Weighted)",
            f"{metrics['precision_weighted']:.4f}",
            f"Precision Macro : {metrics['precision_macro']:.4f}",
        ),
        unsafe_allow_html=True,
    )

with k3:
    st.markdown(
        render_kpi_card(
            "Recall (Weighted)",
            f"{metrics['recall_weighted']:.4f}",
            f"Recall Macro : {metrics['recall_macro']:.4f}",
        ),
        unsafe_allow_html=True,
    )

with k4:
    st.markdown(
        render_kpi_card(
            "F1-score (Weighted)",
            f"{metrics['f1_weighted']:.4f}",
            f"F1-score Macro : {metrics['f1_macro']:.4f}",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# --------------------------------------------------
# 5. MATRICE DE CONFUSION ET CLASSIFICATION REPORT
# --------------------------------------------------

col_cm, col_rep = st.columns(
    [1.05, 1.0],
    gap="large",
)

# MATRICE DE CONFUSION

with col_cm:

    st.subheader("Matrice de confusion")

    cm_mode = st.radio(
        "Affichage de la matrice :",
        options=[
            "Pourcentages normalisés (%)",
            "Effectifs bruts",
        ],
        horizontal=True,
    )

    classes = metrics["cut_classes"]

    if cm_mode == "Pourcentages normalisés (%)":

        z_data = metrics["confusion_matrix_norm"].round(1)
        fmt_txt = ".1f"

        title_cm = (
            "Matrice de confusion normalisée "
            "(% par classe réelle)"
        )

    else:

        z_data = metrics["confusion_matrix"]
        fmt_txt = "d"

        title_cm = "Matrice de confusion (effectifs bruts)"

    fig_cm = px.imshow(
        z_data,
        x=classes,
        y=classes,
        text_auto=fmt_txt,
        color_continuous_scale="Teal",
        labels={
            "x": "Classe prédite",
            "y": "Classe réelle",
        },
        title=title_cm,
    )

    fig_cm.update_layout(
        height=470,
        paper_bgcolor="#FFFFFF",
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True,
    )

# CLASSIFICATION REPORT

with col_rep:

    st.subheader("Classification Report par classe")

    report_df = metrics["report_df"]

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True,
    )

    # Graphique des métriques par classe

    fig_cls = go.Figure()

    for metric_col, color in [
        ("Precision", DIAMOND_COLORS["navy"]),
        ("Recall", DIAMOND_COLORS["blue"]),
        ("F1-score", DIAMOND_COLORS["turquoise"]),
    ]:

        fig_cls.add_trace(
            go.Bar(
                name=metric_col,
                x=report_df["Classe"],
                y=report_df[metric_col],
                marker_color=color,
                text=report_df[metric_col].apply(
                    lambda v: f"{v:.2f}"
                ),
                textposition="outside",
            )
        )

    fig_cls.update_layout(
        barmode="group",
        title="Precision, Recall et F1-score par classe",
        yaxis=dict(
            range=[0, 1.12],
            gridcolor="#E2E8F0",
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF",
        height=350,
        margin=dict(
            t=50,
            b=20,
            l=20,
            r=20,
        ),
    )

    st.plotly_chart(
        fig_cls,
        use_container_width=True,
    )

# --------------------------------------------------
# 6. CLASSIFICATION REPORT COMPLET
# --------------------------------------------------

with st.expander(
    "Voir le Classification Report complet (texte brut)"
):

    st.code(
        metrics["report_text"],
        language="text",
    )

# --------------------------------------------------
# 7. ARCHITECTURE DU RÉSEAU DE NEURONES
# --------------------------------------------------

with st.expander(
    "Architecture du réseau de neurones chargé"
):

    layer_rows = []

    for layer in artifacts["model"].layers:

        layer_rows.append(
            {
                "Couche": layer.name,
                "Type": layer.__class__.__name__,
                "Forme de sortie": str(layer.output_shape),
                "Paramètres": int(layer.count_params()),
            }
        )

    st.dataframe(
        layer_rows,
        use_container_width=True,
        hide_index=True,
    )

    # Formater le nombre de paramètres AVANT st.caption()

    total_params = artifacts["model"].count_params()

    total_params_formatted = f"{total_params:,}".replace(",", " ")

    st.caption(
        f"Nombre total de paramètres : {total_params_formatted}"
    )

# --------------------------------------------------
# 8. SYNTHÈSE DES PERFORMANCES
# --------------------------------------------------

st.markdown("---")

st.subheader("Synthèse des performances")

n_test_formatted = f"{metrics['n_test']:,}".replace(",", " ")

st.markdown(
    f"""
    - **Accuracy :** {metrics['accuracy'] * 100:.2f} %
    - **Precision pondérée :** {metrics['precision_weighted']:.4f}
    - **Recall pondéré :** {metrics['recall_weighted']:.4f}
    - **F1-score pondéré :** {metrics['f1_weighted']:.4f}
    - **Échantillons de test :** {n_test_formatted}
    """
)

st.success(
    "Évaluation du modèle terminée. "
    "Les résultats présentés proviennent du jeu de test indépendant."
)
