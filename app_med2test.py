import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px

# ===================== CONFIG PAGE =====================
st.set_page_config(
    page_title="Prédiction du Churn Patient",
    page_icon="🏥",
    layout="wide"
)

# ===================== CSS DARK PRO =====================
st.markdown("""
<style>
/* Background général */
.main {
    background-color: #0e1117;
    color: #ffffff;
}

/* ===== SIDEBAR CONTAINER ===== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020617, #0f172a);
    border-right: 1px solid #1f2937;
}

/* ===== SIDEBAR TITLE ===== */
.sidebar-title {
    font-size: 18px;
    font-weight: 600;
    color: #e5e7eb;
    margin-bottom: 20px;
}

/* ===== RADIO BUTTON GROUP ===== */
div[role="radiogroup"] > label {
    background: transparent;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 8px;
    color: #cbd5f5;
    font-size: 15px;
    font-weight: 500;
    transition: all 0.25s ease;
    border: 1px solid transparent;
}

/* Hover effect */
div[role="radiogroup"] > label:hover {
    background: #020617;
    border: 1px solid #1c90e3;
    color: #ffffff;
    transform: translateX(4px);
}

/* Selected option */
div[role="radiogroup"] > label[data-checked="true"] {
    background: linear-gradient(90deg, #1c90e3, #2563eb);
    color: white;
    font-weight: 600;
    border: none;
    box-shadow: 0 8px 20px rgba(28,144,227,0.4);
}

/* Hide radio circle */
input[type="radio"] {
    display: none;
}

/* Titres */
h1, h2, h3 {
    color: #e5e7eb;
    font-weight: 600;
}

/* Boutons */
.stButton > button {
    background-color: #1c90e3;
    color: white;
    border-radius: 10px;
    height: 45px;
    font-size: 16px;
}

/* Cartes KPI */
.kpi-card {
    background: #111827;
    padding: 22px;
    border-radius: 18px;
    box-shadow: 0 12px 30px rgba(0,0,0,0.6);
    text-align: center;
}

.kpi-title {
    color: #9ca3af;
    font-size: 14px;
}

.kpi-value {
    font-size: 32px;
    font-weight: bold;
    color: #1c90e3;
}

/* Séparateur */
.divider {
    height: 1px;
    background: #1f2933;
    margin: 30px 0;
}

/* Hero box */
.hero-box {
    background: linear-gradient(135deg, #020617, #0f172a);
    padding: 50px;
    border-radius: 25px;
    box-shadow: 0 20px 40px rgba(0,0,0,0.6);
}

.hero-title {
    font-size: 40px;
    font-weight: 700;
    color: #e5e7eb;
}

.hero-subtitle {
    font-size: 18px;
    color: #9ca3af;
    margin-top: 10px;
}

/* Texte */
p, ul, li {
    color: #cbd5f5;
}
</style>
""", unsafe_allow_html=True)

# Animation fade-in
st.markdown("""
<style>
.fade-in {
    animation: fadeIn 1.2s ease-in;
}
@keyframes fadeIn {
    from {opacity: 0; transform: translateY(20px);}
    to {opacity: 1; transform: translateY(0);}
}
</style>
""", unsafe_allow_html=True)

# ===================== TITRE =====================
st.title("🏥 Application de prédiction du Churn des Patients")
st.caption("Analyse & Prédiction basée sur un modèle SVM Optimisé")

# ===================== MODEL =====================
@st.cache_resource
def load_model():
    with open("svm_opt_churn_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ===================== SIDEBAR =====================
st.sidebar.markdown('<div class="sidebar-title">🧭 Navigation</div>', unsafe_allow_html=True)

menu = st.sidebar.radio(
    "",
    ["🏠 Accueil", "📊 Dashboard", "📁 Jeu de données", "📝 Formulaire Patient"]
)

# Seuil de prédiction (calibré)
threshold = st.sidebar.slider(
    "Seuil de prédiction (probabilité de churn)",
    0.1, 0.9, 0.4, 0.05
)
# ===================== PAGE ACCUEIL =====================
if menu == "🏠 Accueil":

    st.markdown("""
    <div class="hero-box fade-in">
        <div class="hero-title">🏥 Plateforme intelligente de prédiction du churn patient</div>
        <div class="hero-subtitle">
        Intelligence artificielle au service de la fidélisation des patients
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("""
        <div class="fade-in">
        <h3>🧠 Pourquoi ce projet ?</h3>
        <p style="font-size:16px;">
        Le churn patient impacte directement la performance des établissements de santé.
        L'anticiper permet d'améliorer la qualité des soins et l'expérience patient.
        </p>
        <p style="font-size:16px;">
        Cette application utilise un <b>modèle SVM optimisé</b> avec 33 features pour prédire 
        le risque de départ à partir de données médicales et comportementales.
        </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.image(
            "https://images.unsplash.com/photo-1588776814546-1ffcf47267a5",
            use_container_width=True,
            caption="Analyse prédictive appliquée à la santé"
        )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown("### ⚙️ Fonctionnalités principales")

    f1, f2, f3 = st.columns(3)

    with f1:
        st.image("https://cdn-icons-png.flaticon.com/512/2785/2785482.png", width=90)
        st.markdown("**📊 Dashboard interactif**")
        st.caption("Suivi visuel des indicateurs clés du churn")

    with f2:
        st.image("https://cdn-icons-png.flaticon.com/512/2920/2920277.png", width=90)
        st.markdown("**🔮 Prédiction intelligente**")
        st.caption("Modèle SVM optimisé avec Pipeline")

    with f3:
        st.image("https://cdn-icons-png.flaticon.com/512/4320/4320346.png", width=90)
        st.markdown("**📝 Analyse individuelle**")
        st.caption("Évaluation patient personnalisée")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    col3, col4 = st.columns([1, 1.2])

    with col3:
        st.image(
            "https://images.unsplash.com/photo-1579684385127-1ef15d508118",
            use_container_width=True
        )

    with col4:
        st.markdown("""
        <div class="fade-in">
        <h3>🛠️ Technologies utilisées</h3>
        <ul style="font-size:16px;">
            <li>🐍 Python</li>
            <li>📈 Streamlit</li>
            <li>🤖 Scikit-learn (SVM Pipeline)</li>
            <li>📊 Plotly</li>
            <li>💾 Pickle</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # -------- CALL TO ACTION --------
    st.markdown("""
    <div class="fade-in" style="text-align:center;">
        <h2>🚀 Commencer l'analyse</h2>
        <p style="color:#9ca3af;">
        Utilisez le menu de navigation pour explorer le dashboard,
        analyser les données ou lancer une prédiction.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ===================== DASHBOARD =====================
elif menu == "📊 Dashboard":
    st.subheader("📊 Tableau de bord – Analyse globale")
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- KPI ----
    col1, col2, col3, col4 = st.columns(4)

    kpis = [
        ("Total Patients", "10 000"),
        ("Taux de churn", "23 %"),
        ("Patients fidèles", "77 %"),
        ("Satisfaction moyenne", "3.8 / 5")
    ]

    for col, (title, value) in zip([col1, col2, col3, col4], kpis):
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">{title}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    # ---- DATA SIMULÉE ----
    df = pd.DataFrame({
        "Satisfaction": np.random.randint(1, 6, 800),
        "Churned": np.random.randint(0, 2, 800),
        "Distance": np.random.randint(1, 60, 800),
        "Month": np.random.choice(
            ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"], 800
        )
    })

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ===================== PAGES DU DASHBOARD =====================
    dashboard_page = st.radio(
        "📌 Sections du dashboard",
        ["Vue générale", "Analyse du churn", "Tendances temporelles"],
        horizontal=True
    )

    # ===================== PAGE 1 : VUE GÉNÉRALE =====================
    if dashboard_page == "Vue générale":
        st.markdown("### 📊 Distribution de la satisfaction")

        fig_hist = px.histogram(
            df,
            x="Satisfaction",
            nbins=5,
            template="plotly_dark",
            color_discrete_sequence=["#1c90e3"]
        )

        fig_hist.update_layout(
            title=None,
            bargap=0.15,
            xaxis_title="Niveau de satisfaction",
            yaxis_title="Nombre de patients",
            font=dict(size=14),
            showlegend=False
        )

        st.plotly_chart(fig_hist, use_container_width=True)

        st.markdown("### 🟠 Répartition globale du churn")

        churn_dist = df["Churned"].value_counts().reset_index()
        churn_dist.columns = ["Churn", "Nombre"]

        fig_donut = px.pie(
            churn_dist,
            names="Churn",
            values="Nombre",
            hole=0.6,
            template="plotly_dark",
            color_discrete_sequence=["#22c55e", "#ef4444"]
        )

        fig_donut.update_layout(title=None)
        st.plotly_chart(fig_donut, use_container_width=True)

    # ===================== PAGE 2 : ANALYSE DU CHURN =====================
    elif dashboard_page == "Analyse du churn":
        colA, colB = st.columns(2)

        with colA:
            st.markdown("### 📉 Distance vs Churn")

            fig_box = px.box(
                df,
                x="Churned",
                y="Distance",
                template="plotly_dark",
                color="Churned",
                color_discrete_sequence=["#22c55e", "#ef4444"]
            )

            fig_box.update_layout(
                title=None,
                xaxis_title="Churn",
                yaxis_title="Distance au centre"
            )

            st.plotly_chart(fig_box, use_container_width=True)

        with colB:
            st.markdown("### 📊 Satisfaction moyenne par churn")

            avg_sat = df.groupby("Churned")["Satisfaction"].mean().reset_index()

            fig_bar = px.bar(
                avg_sat,
                x="Churned",
                y="Satisfaction",
                template="plotly_dark",
                color="Churned",
                color_discrete_sequence=["#22c55e", "#ef4444"]
            )

            fig_bar.update_layout(
                title=None,
                xaxis_title="Churn",
                yaxis_title="Satisfaction moyenne",
                showlegend=False
            )

            st.plotly_chart(fig_bar, use_container_width=True)

    # ===================== PAGE 3 : TENDANCES =====================
    elif dashboard_page == "Tendances temporelles":
        st.markdown("### 📈 Évolution mensuelle du churn")

        churn_month = (
            df.groupby("Month")["Churned"]
            .mean()
            .reset_index()
        )

        fig_line = px.line(
            churn_month,
            x="Month",
            y="Churned",
            template="plotly_dark",
            markers=True,
            color_discrete_sequence=["#1c90e3"]
        )

        fig_line.update_layout(
            title=None,
            xaxis_title="Mois",
            yaxis_title="Taux de churn"
        )

        st.plotly_chart(fig_line, use_container_width=True)

# ===================== DATASET =====================
elif menu == "📁 Jeu de données":
    st.subheader("📁 Visualisation du jeu de données")

    uploaded_file = st.file_uploader("Charger un fichier CSV", type="csv")

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success("Dataset chargé avec succès ✅")
        st.dataframe(df.head())

        st.markdown("### 📊 Statistiques descriptives")
        st.dataframe(df.describe())

# ===================== FORMULAIRE =====================
elif menu == "📝 Formulaire Patient":
    st.subheader("📝 Informations du patient")
    st.info("🔬 Modèle optimisé avec 33 features incluant le scaler intégré dans le Pipeline")
    
    with st.form("patient_form"):
        st.markdown("#### 📋 Informations démographiques")
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Âge", 0, 120, 45)
            tenure = st.number_input("Ancienneté (mois)", 0, 200, 36)
            visits = st.number_input("Visites l'an dernier", 0, 50, 8)
            missed = st.number_input("RDV manqués", 0, 50, 0)
            days_since = st.number_input("Jours depuis dernière visite", 0, 365, 30)

        with col2:
            distance = st.number_input("Distance (miles)", 0.0, 500.0, 5.2)
            cost = st.number_input("Coût moyen", 0.0, 10000.0, 150.0)
            billing = st.number_input("Problèmes de facturation", 0, 20, 0)
            portal = st.number_input("Utilisation portail", 0, 100, 25)
            referrals = st.number_input("Références faites", 0, 20, 2)

        st.markdown("#### 😊 Satisfaction")
        col3, col4 = st.columns(2)
        
        with col3:
            overall = st.slider("Satisfaction globale", 1, 5, 5)
            wait_time = st.slider("Satisfaction temps d'attente", 1, 5, 5)
        
        with col4:
            staff = st.slider("Satisfaction personnel", 1, 5, 5)
            provider = st.slider("Note médecin", 1, 5, 5)

        st.markdown("#### 🏷️ Informations administratives")
        col5, col6, col7, col8 = st.columns(4)
        
        with col5:
            gender = st.selectbox("Genre", ["Female", "Male"])
        with col6:
            state = st.selectbox("État", ["FL","GA","IL","MI","NC","NY","OH","PA","TX"])
        with col7:
            specialty = st.selectbox("Spécialité", [
                "Family Medicine","General Practice","Internal Medicine",
                "Neurology","Orthopedics","Pediatrics"
            ])
        with col8:
            insurance = st.selectbox("Assurance", ["Medicare","Private","Self-Pay"])

        submit = st.form_submit_button("🔮 Lancer la prédiction")

    if submit:
        # Animation de ballons
        st.balloons()
        
        # Créer le dataframe avec TOUTES les features encodées comme attendu par le modèle
        input_df = pd.DataFrame([{
            "Age": age,
            "Tenure_Months": tenure,
            "Visits_Last_Year": visits,
            "Missed_Appointments": missed,
            "Days_Since_Last_Visit": days_since,
            "Overall_Satisfaction": overall,
            "Wait_Time_Satisfaction": wait_time,
            "Staff_Satisfaction": staff,
            "Provider_Rating": provider,
            "Avg_Out_Of_Pocket_Cost": cost,
            "Billing_Issues": billing,
            "Portal_Usage": portal,
            "Referrals_Made": referrals,
            "Distance_To_Facility_Miles": distance,
            # Variables catégorielles encodées en one-hot
            "Gender_Male": 1 if gender == "Male" else 0,
            "State_FL": 1 if state == "FL" else 0,
            "State_GA": 1 if state == "GA" else 0,
            "State_IL": 1 if state == "IL" else 0,
            "State_MI": 1 if state == "MI" else 0,
            "State_NC": 1 if state == "NC" else 0,
            "State_NY": 1 if state == "NY" else 0,
            "State_OH": 1 if state == "OH" else 0,
            "State_PA": 1 if state == "PA" else 0,
            "State_TX": 1 if state == "TX" else 0,
            "Specialty_Family Medicine": 1 if specialty == "Family Medicine" else 0,
            "Specialty_General Practice": 1 if specialty == "General Practice" else 0,
            "Specialty_Internal Medicine": 1 if specialty == "Internal Medicine" else 0,
            "Specialty_Neurology": 1 if specialty == "Neurology" else 0,
            "Specialty_Orthopedics": 1 if specialty == "Orthopedics" else 0,
            "Specialty_Pediatrics": 1 if specialty == "Pediatrics" else 0,
            "Insurance_Type_Medicare": 1 if insurance == "Medicare" else 0,
            "Insurance_Type_Private": 1 if insurance == "Private" else 0,
            "Insurance_Type_Self-Pay": 1 if insurance == "Self-Pay" else 0,
        }])

        # Align columns with training features (prétraitées)
        try:
            X_cols = pd.read_pickle("preprocessed_data.pkl")[0].columns
            input_df = input_df.reindex(columns=X_cols, fill_value=0)
        except Exception as e:
            # si le fichier n'existe pas ou autre erreur, on affiche un avertissement
            st.warning(f"Impossible d'aligner les colonnes d'entrée: {e}")

        with st.spinner("🔄 Analyse en cours..."):
            # Utiliser la probabilité et le seuil plutôt que predict direct
            prob = model.predict_proba(input_df)[0]
            pred = 1 if prob[1] > threshold else 0

        # Afficher les résultats
        col_res1, col_res2 = st.columns(2)
        
        with col_res1:
            if pred == 1:
                st.error(f"### ⚠️ Patient à risque de churn")
                st.metric("Probabilité de churn", f"{prob[1]:.2%}", delta=f"{prob[1]-0.5:.2%}")
            else:
                st.success(f"### ✅ Patient fidèle")
                st.metric("Probabilité de fidélité", f"{prob[0]:.2%}", delta=f"{prob[0]-0.5:.2%}")
        
        with col_res2:
            st.markdown("#### 📊 Distribution des probabilités")
            prob_df = pd.DataFrame({
                "Catégorie": ["Fidèle", "Churn"],
                "Probabilité": [prob[0], prob[1]]
            })
            fig_prob = px.bar(
                prob_df,
                x="Catégorie",
                y="Probabilité",
                template="plotly_dark",
                color="Catégorie",
                color_discrete_map={"Fidèle": "#22c55e", "Churn": "#ef4444"}
            )
            fig_prob.update_layout(showlegend=False, height=250)
            st.plotly_chart(fig_prob, use_container_width=True)
