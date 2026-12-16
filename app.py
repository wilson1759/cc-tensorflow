"""
Page d'accueil de l'application Streamlit : Diamond Classification AI.
Lancez l'application avec : `streamlit run app.py`
"""

import plotly.express as px
import streamlit as st
import tensorflow as tf

from utils import (
    DIAMOND_COLORS,
    apply_custom_css,
    evaluate_model_on_test_split,
    init_prediction_history,
    load_artifacts,
    load_diamonds_data,
    render_kpi_card,
)

st.set_page_config(
    page_title="Diamond Classification AI",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()
init_prediction_history()

# En-tête Hero
st.markdown(
    """
    <div class="diamond-hero">
        <div class="diamond-badge">DEEP LEARNING • TENSORFLOW / KERAS • CLASSIFICATION MULTICLASSE</div>
        <h1>💎 Diamond Classification AI</h1>
        <p>
            Plateforme intelligente d'analyse gemmologique et de prédiction automatique de la qualité de taille
            (<code>cut</code>) des diamants à l'aide d'un réseau de neurones artificiels entraîné sur le jeu de données
            <code>diamonds.csv</code>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Chargement sécurisé des données et artefacts
try:
    df = load_diamonds_data()
    artifacts = load_artifacts()
    metrics = evaluate_model_on_test_split()
except FileNotFoundError as exc:
    st.error(f"Fichier requis manquant : {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Erreur lors du chargement des ressources : {exc}")
    st.stop()

n_rows_raw = len(df)
n_rows_clean = metrics["n_total_clean"]
n_features_raw = len(artifacts["num_features"]) + len(artifacts["cat_features"])
n_features_encoded = int(artifacts["model"].input_shape[-1])
n_classes = len(artifacts["cut_classes"])

# Cartes KPI principales
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        render_kpi_card(
            "Observations (Dataset)",
            f"{n_rows_raw:,}".replace(",", " "),
            f"{n_rows_clean:,} uniques après déduplication".replace(",", " "),
        ),
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        render_kpi_card(
            "Caractéristiques",
            f"{n_features_raw} brutes",
            f"{n_features_encoded} variables après encodage",
        ),
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        render_kpi_card(
            "Classes cibles (cut)",
            f"{n_classes} niveaux",
            "Fair → Good → Very Good → Premium → Ideal",
        ),
        unsafe_allow_html=True,
    )
with col4:
    st.markdown(
        render_kpi_card(
            "Accuracy (Test réel)",
            f"{metrics['accuracy'] * 100:.2f} %",
            f"F1 pondéré : {metrics['f1_weighted']:.4f} | TensorFlow {tf.__version__}",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# Présentation détaillée & répartition des classes
left_col, right_col = st.columns([1.15, 1.0], gap="large")

with left_col:
    st.markdown(
        f"""
        <div class="info-panel">
            <h3>📌 Présentation & Objectif du Projet</h3>
            <p>
                <strong>Diamond Classification AI</strong> exploite un réseau de neurones multicouches (ANN / MLP)
                construit avec <strong>TensorFlow / Keras ({tf.__version__})</strong> afin de prédire la qualité
                de taille d'un diamant (<code>cut</code>) parmi 5 catégories officielles :
                <em>{", ".join(artifacts["cut_classes"])}</em>.
            </p>
            <ul>
                <li><strong>Dataset :</strong> <code>diamonds.csv</code> ({n_rows_raw:,} observations initiales, 0 valeur manquante).</li>
                <li><strong>Prétraitement :</strong> Standardisation (<code>StandardScaler</code>) des variables numériques et encodage One-Hot (<code>OneHotEncoder</code>) pour <code>color</code> et <code>clarity</code>, ajustés uniquement sur l'entraînement.</li>
                <li><strong>Artefacts connectés :</strong> <code>best_diamonds_model.keras</code> et <code>{artifacts["artifact_source"]}</code>.</li>
                <li><strong>Architecture ANN :</strong> Dense(128, ReLU) + BN + Dropout(0.3) → Dense(64, ReLU) + BN + Dropout(0.2) → Dense(32, ReLU) → Softmax(5).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-panel">
            <h3>🧭 Navigation dans l'application</h3>
            <ul>
                <li><strong>💎 Prédiction :</strong> Saisissez les caractéristiques d'un diamant et obtenez la classe prédite, les probabilités des 5 classes et le niveau de confiance.</li>
                <li><strong>📊 Analyse des Données :</strong> Explorez interactivement les distributions (<code>cut</code>, <code>carat</code>, <code>color</code>, <code>clarity</code>) et les corrélations.</li>
                <li><strong>📈 Performance du Modèle :</strong> Consultez les métriques réelles calculées sur les 8 070 diamants de test, la matrice de confusion et le rapport par classe.</li>
                <li><strong>🗂️ Historique des Prédictions :</strong> Retrouvez toutes les prédictions effectuées durant la session et exportez-les en CSV.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right_col:
    cut_counts = (
        df["cut"]
        .value_counts()
        .reindex(artifacts["cut_classes"])
        .reset_index()
    )
    cut_counts.columns = ["Qualité (cut)", "Effectif"]
    cut_counts["Proportion (%)"] = (cut_counts["Effectif"] / len(df) * 100).round(2)

    fig = px.bar(
        cut_counts,
        x="Qualité (cut)",
        y="Effectif",
        color="Qualité (cut)",
        text=cut_counts.apply(lambda r: f"{int(r['Effectif']):,}<br>({r['Proportion (%)']}%)".replace(",", " "), axis=1),
        color_discrete_sequence=DIAMOND_COLORS["palette"],
        title="Répartition des 5 classes cibles dans diamonds.csv",
    )
    fig.update_traces(textposition="outside", showlegend=False)
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF",
        yaxis_title="Nombre de diamants",
        xaxis_title="Qualité de taille (cut)",
        yaxis=dict(range=[0, cut_counts["Effectif"].max() * 1.18], gridcolor="#E2E8F0"),
        margin=dict(t=55, l=20, r=20, b=20),
        height=440,
    )
    st.plotly_chart(fig, width="stretch")
