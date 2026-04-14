"""
SMS / Email Spam Detector  –  Streamlit Web Application
========================================================
Run:
    streamlit run app.py
"""

import os
import pickle
import subprocess
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Spam Detector",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_model.pkl")
STATS_PATH = os.path.join(BASE_DIR, "models", "stats.pkl")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def model_exists() -> bool:
    return os.path.exists(MODEL_PATH) and os.path.exists(STATS_PATH)


@st.cache_resource(show_spinner=False)
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner=False)
def load_stats() -> dict:
    with open(STATS_PATH, "rb") as f:
        return pickle.load(f)


def run_training():
    """Run train.py as a subprocess and stream output."""
    train_script = os.path.join(BASE_DIR, "train.py")
    process = subprocess.Popen(
        [sys.executable, train_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=BASE_DIR,
    )
    output_lines = []
    log_area = st.empty()
    for line in process.stdout:
        output_lines.append(line)
        log_area.code("".join(output_lines), language="text")
    process.wait()
    return process.returncode == 0


def predict(pipeline, text: str) -> tuple[str, float]:
    """Return (label, spam_probability)."""
    prob = pipeline.predict_proba([text])[0]
    label = "SPAM" if prob[1] >= 0.5 else "HAM"
    return label, float(prob[1])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def sidebar():
    st.sidebar.title("📧 Spam Detector")
    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigation",
        ["🔍 Predict", "📊 Dashboard", "⚙️ Train Model"],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("SMS / Email Spam Classifier · Naive Bayes + TF-IDF")
    return page


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_predict(pipeline):
    st.title("🔍 Spam / Ham Classifier")
    st.markdown(
        "Entrez un message SMS ou Email ci-dessous pour savoir s'il est **spam** ou **ham** (légitime)."
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        user_input = st.text_area(
            "Message",
            height=150,
            placeholder="Ex: Congratulations! You have won a free iPhone. Click here to claim…",
        )
    with col2:
        st.markdown("#### Exemples rapides")
        examples = {
            "Spam 1": "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! Call 09061701461.",
            "Spam 2": "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry.",
            "Ham 1": "Hey, are we still meeting tomorrow at 10am for coffee?",
            "Ham 2": "I'll be home around 7. Can you start dinner?",
        }
        for label, msg in examples.items():
            if st.button(label, use_container_width=True):
                st.session_state["sample"] = msg
                st.rerun()

    if "sample" in st.session_state:
        user_input = st.session_state.pop("sample")

    if st.button("Analyser", type="primary", use_container_width=True):
        if not user_input.strip():
            st.warning("Veuillez entrer un message.")
            return

        from preprocess import transform_text

        processed = transform_text(user_input)
        label, spam_prob = predict(pipeline, processed)
        ham_prob = 1 - spam_prob

        st.markdown("---")
        if label == "SPAM":
            st.error(f"## 🚫 SPAM  ({spam_prob * 100:.1f}% de probabilité)")
        else:
            st.success(f"## ✅ HAM – Message légitime  ({ham_prob * 100:.1f}% de confiance)")

        col_a, col_b = st.columns(2)
        with col_a:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=spam_prob * 100,
                title={"text": "Probabilité Spam (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "crimson" if spam_prob > 0.5 else "green"},
                    "steps": [
                        {"range": [0, 40], "color": "#d4edda"},
                        {"range": [40, 60], "color": "#fff3cd"},
                        {"range": [60, 100], "color": "#f8d7da"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 4},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            ))
            fig.update_layout(height=280)
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            fig2 = go.Figure(go.Bar(
                x=["Ham", "Spam"],
                y=[ham_prob * 100, spam_prob * 100],
                marker_color=["#28a745", "#dc3545"],
                text=[f"{ham_prob*100:.1f}%", f"{spam_prob*100:.1f}%"],
                textposition="auto",
            ))
            fig2.update_layout(
                title="Probabilités par classe",
                yaxis_title="%",
                height=280,
            )
            st.plotly_chart(fig2, use_container_width=True)

        with st.expander("Détails de prétraitement"):
            st.write(f"**Texte original** : {user_input}")
            st.write(f"**Texte traité** : {processed}")
            st.write(f"**Nb caractères** : {len(user_input)}")
            st.write(f"**Nb mots** : {len(user_input.split())}")


def page_dashboard(stats: dict):
    st.title("📊 Dashboard – Vue d'ensemble du modèle")

    total = stats["total"]
    ham = stats["ham"]
    spam = stats["spam"]
    metrics = stats["metrics"]

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Messages totaux", f"{total:,}")
    c2.metric("Ham (légitimes)", f"{ham:,}")
    c3.metric("Spam", f"{spam:,}")
    c4.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    c5.metric("Precision", f"{metrics['precision']*100:.1f}%")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Répartition Ham / Spam")
        fig_pie = px.pie(
            names=["Ham", "Spam"],
            values=[ham, spam],
            color_discrete_map={"Ham": "#28a745", "Spam": "#dc3545"},
            hole=0.4,
        )
        fig_pie.update_traces(textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.subheader("Matrice de confusion")
        cm = metrics["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Prédit Ham", "Prédit Spam"],
            y=["Réel Ham", "Réel Spam"],
            color_continuous_scale="Blues",
            aspect="auto",
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("Rapport de classification")
    st.code(metrics["report"], language="text")

    st.subheader("Métriques clés")
    metrics_df = pd.DataFrame({
        "Métrique": ["Accuracy", "Precision (Spam)"],
        "Score": [metrics["accuracy"], metrics["precision"]],
    })
    fig_bar = px.bar(
        metrics_df,
        x="Métrique",
        y="Score",
        text_auto=".3f",
        color="Métrique",
        color_discrete_sequence=["#0d6efd", "#dc3545"],
        range_y=[0, 1],
    )
    st.plotly_chart(fig_bar, use_container_width=True)


def page_train():
    st.title("⚙️ Entraînement du modèle")
    st.markdown(
        """
Le modèle utilise le pipeline suivant :

| Étape | Détail |
|---|---|
| **Prétraitement** | Minuscules → Tokenisation NLTK → Suppression stopwords → Stemming |
| **Vectorisation** | TF-IDF (3 000 features max) |
| **Classifieur** | Multinomial Naive Bayes |
| **Dataset** | UCI SMS Spam Collection (5 572 messages) |
        """
    )

    if model_exists():
        st.info("Un modèle entraîné existe déjà. Vous pouvez le ré-entraîner si vous le souhaitez.")

    if st.button("🚀 Lancer l'entraînement", type="primary"):
        with st.spinner("Téléchargement des données et entraînement en cours…"):
            success = run_training()

        if success:
            st.success("Entraînement terminé ! Rechargez la page pour voir les nouvelles métriques.")
            st.cache_resource.clear()
            st.cache_data.clear()
        else:
            st.error("L'entraînement a échoué. Consultez les logs ci-dessus.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    page = sidebar()

    if page == "🔍 Predict":
        if not model_exists():
            st.warning(
                "Aucun modèle trouvé. Allez dans **⚙️ Train Model** pour entraîner le modèle d'abord."
            )
            return
        pipeline = load_model()
        page_predict(pipeline)

    elif page == "📊 Dashboard":
        if not model_exists():
            st.warning(
                "Aucun modèle trouvé. Allez dans **⚙️ Train Model** pour entraîner le modèle d'abord."
            )
            return
        stats = load_stats()
        page_dashboard(stats)

    elif page == "⚙️ Train Model":
        page_train()


if __name__ == "__main__":
    main()
