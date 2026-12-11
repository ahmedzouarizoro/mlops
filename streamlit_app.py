import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Réadmission diabète", page_icon="🩺")

st.sidebar.title("État de l'API")
try:
    r = requests.get(f"{API_URL}/", timeout=3)
    if r.status_code == 200:
        st.sidebar.success("🟢 API joignable")
    else:
        st.sidebar.error(f"🔴 API : code {r.status_code}")
except requests.exceptions.RequestException:
    st.sidebar.error("🔴 API injoignable")

st.title("🩺 Prédiction de réadmission (diabète)")
st.write("Renseignez les données du patient puis cliquez sur Prédire.")

AGES = [
    "[0-10)",
    "[10-20)",
    "[20-30)",
    "[30-40)",
    "[40-50)",
    "[50-60)",
    "[60-70)",
    "[70-80)",
    "[80-90)",
    "[90-100)",
]
DRUG_VALUES = ["No", "Steady", "Up", "Down"]
DRUGS = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "glimepiride",
    "glipizide",
    "glyburide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "insulin",
    "glyburide-metformin",
]
RACES = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"]
SPECIALTIES = [
    "Inconnu",
    "InternalMedicine",
    "Emergency/Trauma",
    "Family/GeneralPractice",
    "Cardiology",
    "Surgery",
    "Other",
]
GLU = ["None", "Norm", ">200", ">300"]
A1C = ["None", "Norm", ">7", ">8"]
ADMISSION_TYPES = ["Emergency", "Urgent", "Elective", "Inconnu"]
DISCHARGES = ["Home", "Home with care", "SNF", "Rehab", "AMA", "Other", "Inconnu"]
SOURCES = ["Referral", "Emergency room", "Transfer", "Inconnu"]
DIAG_GROUPS = [
    "Circulatory",
    "Respiratory",
    "Digestive",
    "Diabetes",
    "Injury",
    "Musculoskeletal",
    "Genitourinary",
    "Neoplasms",
    "Other",
]

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        race = st.selectbox("Origine", RACES)
        gender = st.selectbox("Sexe", ["Female", "Male"])
        age = st.selectbox("Tranche d'âge", AGES, index=6)
        time_in_hospital = st.number_input("Jours à l'hôpital", 1, 14, 3)
        num_lab = st.number_input("Analyses en labo", 0, 150, 40)
        num_proc = st.number_input("Procédures", 0, 6, 0)
        num_med = st.number_input("Médicaments", 1, 80, 15)
        specialty = st.selectbox("Spécialité médicale", SPECIALTIES)
        glu = st.selectbox("Glucose sérique max", GLU)
        a1c = st.selectbox("Résultat A1C", A1C)
    with col2:
        n_out = st.number_input("Visites ambulatoires", 0, 40, 0)
        n_emerg = st.number_input("Urgences", 0, 80, 0)
        n_inp = st.number_input("Hospitalisations passées", 0, 20, 0)
        n_diag = st.number_input("Nombre de diagnostics", 1, 16, 7)
        change = st.selectbox("Changement de traitement", ["No", "Ch"])
        adm_type = st.selectbox("Type d'admission", ADMISSION_TYPES)
        discharge = st.selectbox("Sortie vers", DISCHARGES)
        source = st.selectbox("Source d'admission", SOURCES)
        diag1 = st.selectbox("Diagnostic 1", DIAG_GROUPS)
        diag2 = st.selectbox("Diagnostic 2", DIAG_GROUPS)
        diag3 = st.selectbox("Diagnostic 3", DIAG_GROUPS)
    with st.expander("Médicaments du patient"):
        drugs = {d: st.selectbox(d, DRUG_VALUES) for d in DRUGS}
    submitted = st.form_submit_button("Prédire")

if submitted:
    nb_used = sum(1 for v in drugs.values() if v != "No")
    nb_changes = sum(1 for v in drugs.values() if v in ("Up", "Down"))
    features = {
        "race": race,
        "gender": gender,
        "age": AGES.index(age),
        "time_in_hospital": time_in_hospital,
        "medical_specialty": specialty,
        "num_lab_procedures": num_lab,
        "num_procedures": num_proc,
        "num_medications": num_med,
        "number_outpatient": n_out,
        "number_emergency": n_emerg,
        "number_inpatient": n_inp,
        "number_diagnoses": n_diag,
        "max_glu_serum": glu,
        "A1Cresult": a1c,
        "change": change,
        "total_visits": n_out + n_emerg + n_inp,
        "nb_meds_used": nb_used,
        "nb_med_changes": nb_changes,
        "admission_type": adm_type,
        "discharge_disposition": discharge,
        "admission_source": source,
        "diag_1_group": diag1,
        "diag_2_group": diag2,
        "diag_3_group": diag3,
    }
    features.update(drugs)
    try:
        with st.spinner("Prédiction en cours..."):
            resp = requests.post(
                f"{API_URL}/predict",
                json={"features": features},
                timeout=10,
            )
        if resp.status_code == 200:
            data = resp.json()
            if data["prediction"] == 1:
                st.error("⚠️ Réadmission probable")
            else:
                st.success("✅ Réadmission peu probable")
            probas = data.get("probabilities", [])
            if probas:
                st.metric("Confiance maximale", f"{max(probas):.1%}")
        elif resp.status_code == 422:
            st.error("Données refusées par l'API (422).")
            st.json(resp.json())
        else:
            msg = f"Erreur interne de l'API ({resp.status_code})."
            st.error(msg + " Vérifiez les colonnes envoyées.")
    except requests.exceptions.ConnectionError:
        st.error("API injoignable. Est-elle démarrée sur le port 8000 ?")
    except requests.exceptions.Timeout:
        st.error("L'API met trop de temps à répondre.")
