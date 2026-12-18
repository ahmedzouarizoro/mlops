"""Tests unitaires de model_pipeline.py : pour chaque fonction, un cas normal et au moins un cas limite.

Les étapes de préparation sont testées sur de petits tableaux écrits à la main ; celles qui contrôlent les effectifs
du fichier UCI (charger_donnees, filtrer_cohorte, finaliser_variables, prepare_data) sur le vrai fichier.
Aucun test n'utilise le réseau : le téléchargement est simulé.
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import model_pipeline as mp

DATA = Path(__file__).resolve().parent / "data"
DONNEES = DATA / "diabetic_data.csv"


# ---------- jeux de données partagés ----------
@pytest.fixture(scope="module")
def brut():
    mp.telecharger_donnees(DONNEES)  # ne télécharge que si le fichier manque
    return mp.charger_donnees(DONNEES)


@pytest.fixture(scope="module")
def donnees():
    mp.telecharger_donnees(DONNEES)
    return mp.prepare_data(DONNEES)


@pytest.fixture(scope="module")
def modele(donnees):
    X_train, _, y_train, _ = donnees
    return mp.train_model(X_train.iloc[:3000], y_train[:3000])[0]  # petit échantillon : quelques secondes


def ligne(**valeurs):
    """Un séjour au format du fichier brut, avec des valeurs ordinaires ; `valeurs` remplace celles que l'on veut."""
    base = {
        "encounter_id": 1,
        "patient_nbr": 1,
        "race": "Caucasian",
        "gender": "Female",
        "age": "[70-80)",
        "weight": np.nan,
        "admission_type_id": 1,
        "discharge_disposition_id": 1,
        "admission_source_id": 7,
        "payer_code": np.nan,
        "medical_specialty": "Cardiology",
        "diag_1": "428",
        "diag_2": "250.01",
        "diag_3": "V45",
        "number_outpatient": 1,
        "number_emergency": 2,
        "number_inpatient": 3,
        "A1Cresult": "None",
        "max_glu_serum": "None",
        "diabetesMed": "Yes",
        "readmitted": "<30",
    }
    base.update({med: "No" for med in mp.MEDS_23})
    base["insulin"] = "Up"
    base.update(valeurs)
    return base


# ---------- regroupements ----------
def test_map_admission_cas_normal():
    assert mp.map_admission(1) == "Emergency"
    assert mp.map_admission(3) == "Elective"


def test_map_admission_cas_limite_code_inconnu():
    assert mp.map_admission(5) == "Inconnu"  # 5 = « Not Available » dans IDS_mapping


def test_map_discharge_cas_normal():
    assert mp.map_discharge(1) == "Home"
    assert mp.map_discharge(6) == mp.map_discharge(8) == "Home with care"


def test_map_discharge_cas_limites():
    assert mp.map_discharge(18) == "Inconnu"  # code « NULL »
    assert mp.map_discharge(99) == "Other"  # code absent de la liste


def test_map_source_cas_normal():
    assert mp.map_source(7) == "Emergency room"
    assert mp.map_source(2) == "Referral"


def test_map_source_cas_limite_code_inconnu():
    assert mp.map_source(17) == "Inconnu"


def test_group_specialty_cas_normal():
    assert mp.group_specialty("Cardiology") == "Cardiology"
    assert mp.group_specialty("Surgery-General") == "Surgery"


def test_group_specialty_cas_limites():
    assert mp.group_specialty("Inconnu") == "Inconnu"
    assert mp.group_specialty("Surgical-Specialty") == "Surgery"  # « Surgical » compte aussi
    assert mp.group_specialty("Pediatrics-Endocrinology") == "Other"


def test_group_icd9_cas_normal():
    assert mp.group_icd9("428") == "Circulatoire"
    assert mp.group_icd9("250.83") == "Diabète"


def test_group_icd9_cas_limites():
    assert mp.group_icd9(np.nan) == "Aucun"  # diagnostic absent
    assert mp.group_icd9("V57") == "Autre"  # codes V et E : hors familles
    assert mp.group_icd9("785.5") == "Circulatoire"  # 785 rattaché à sa famille malgré l'intervalle


# ---------- étapes de la préparation ----------
def test_telecharger_donnees_cas_normal_fichier_present(tmp_path, monkeypatch):
    fichier = tmp_path / "diabetic_data.csv"
    fichier.write_text("déjà là")

    def interdit(*args, **kwargs):
        raise AssertionError("aucun téléchargement attendu")

    monkeypatch.setattr(mp.urllib.request, "urlopen", interdit)
    assert mp.telecharger_donnees(fichier) == fichier
    assert fichier.read_text() == "déjà là"


def test_telecharger_donnees_cas_limite_fichier_absent(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("diabetic_data.csv", "a,b\n1,2\n")
        z.writestr("IDS_mapping.csv", "ignoré")
    monkeypatch.setattr(mp.urllib.request, "urlopen", lambda url: io.BytesIO(archive.getvalue()))
    fichier = tmp_path / "nouveau_dossier" / "diabetic_data.csv"  # le dossier n'existe pas encore
    mp.telecharger_donnees(fichier)
    assert fichier.read_text() == "a,b\n1,2\n"


def test_charger_donnees_cas_normal(brut):
    assert brut.shape == (101766, 50)
    assert (brut["A1Cresult"] == "None").sum() > 0  # « None » = examen non fait, gardé comme texte, pas comme manquant
    assert brut["race"].isna().sum() > 0  # seul « ? » devient une valeur manquante


def test_charger_donnees_cas_limite_mauvais_fichier(tmp_path):
    fichier = tmp_path / "autre.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(fichier, index=False)
    with pytest.raises(AssertionError):
        mp.charger_donnees(fichier)


def test_ajouter_variables_derivees_cas_normal():
    df = pd.DataFrame([ligne(metformin="Steady")])
    res = mp.ajouter_variables_derivees(df)
    assert res.loc[0, "total_visits"] == 6  # 1 + 2 + 3
    assert res.loc[0, "nb_meds_used"] == 2  # insulin (Up) et metformin (Steady)
    assert res.loc[0, "nb_med_changes"] == 1  # seule insulin a changé
    assert "total_visits" not in df  # le tableau d'entrée n'est pas modifié


def test_ajouter_variables_derivees_cas_limite_aucun_medicament():
    res = mp.ajouter_variables_derivees(pd.DataFrame([ligne(insulin="No")]))
    assert res.loc[0, "nb_meds_used"] == 0 and res.loc[0, "nb_med_changes"] == 0


def test_filtrer_cohorte_cas_normal(brut):
    etapes = {}
    df = mp.filtrer_cohorte(mp.ajouter_variables_derivees(brut), etapes)
    assert len(df) == 69977 and df["patient_nbr"].is_unique  # un séjour par patient
    assert list(etapes.values()) == [101766, 99343, 69990, 69987, 69977]


def test_filtrer_cohorte_cas_limite_autre_fichier():
    # les effectifs contrôlés sont ceux du fichier UCI : un autre fichier est refusé au lieu d'être mal filtré
    with pytest.raises(AssertionError):
        mp.filtrer_cohorte(pd.DataFrame([ligne()]))


def test_traiter_manquants_cas_normal():
    df = pd.DataFrame([ligne(race=np.nan, medical_specialty=np.nan, A1Cresult=">8")])
    res = mp.traiter_manquants(df)
    assert "weight" not in res and "payer_code" not in res
    assert res.loc[0, "race"] == res.loc[0, "medical_specialty"] == "Inconnu"
    assert res.loc[0, "A1Cresult"] == ">8" and res.loc[0, "max_glu_serum"] == "Non testé"


def test_traiter_manquants_cas_limite_colonnes_absentes():
    # les fichiers de nouveaux patients n'ont ni weight ni payer_code
    df = pd.DataFrame([ligne()]).drop(columns=["weight", "payer_code"])
    assert mp.traiter_manquants(df).loc[0, "A1Cresult"] == "Non testé"


def test_regrouper_categories_cas_normal():
    res = mp.regrouper_categories(pd.DataFrame([ligne()]))
    assert res.loc[0, "admission_type"] == "Emergency"
    assert res.loc[0, "discharge_disposition"] == "Home"
    assert res.loc[0, "admission_source"] == "Emergency room"
    assert res.loc[0, "age"] == 7  # [70-80) -> rang 7
    assert [res.loc[0, f"diag_{i}_group"] for i in (1, 2, 3)] == ["Circulatoire", "Diabète", "Autre"]
    assert "diag_1" not in res


def test_regrouper_categories_cas_limite_age_inattendu():
    with pytest.raises(AssertionError):
        mp.regrouper_categories(pd.DataFrame([ligne(age="70-80")]))


def test_finaliser_variables_cas_normal(donnees):
    X_train, X_test, y_train, y_test = donnees
    X = pd.concat([X_train, X_test])
    assert X.shape[1] == 35
    assert not set(mp.MEDS_RARES + ["diabetesMed", "readmitted", "encounter_id", "patient_nbr"]) & set(X.columns)
    assert round(np.concatenate([y_train, y_test]).mean(), 4) == 0.0898


def test_finaliser_variables_cas_limite_diabetesmed_incoherent():
    # diabetesMed = « No » alors qu'un médicament est prescrit : la règle qui justifie de retirer la colonne est violée
    df = mp.ajouter_variables_derivees(pd.DataFrame([ligne(diabetesMed="No")]))
    with pytest.raises(AssertionError):
        mp.finaliser_variables(df)


def test_separer_train_test_cas_normal():
    df = pd.DataFrame({"x": range(100), "target_readmission": [1] * 10 + [0] * 90})
    X_train, X_test, y_train, y_test = mp.separer_train_test(df)
    assert len(X_train) == 80 and len(X_test) == 20
    assert y_test.sum() == 2  # stratifié : 10 % de positifs des deux côtés
    assert "target_readmission" not in X_train


def test_separer_train_test_cas_limite_reproductible():
    df = pd.DataFrame({"x": range(100), "target_readmission": [1] * 10 + [0] * 90})
    assert mp.separer_train_test(df)[1].index.equals(mp.separer_train_test(df)[1].index)  # graine fixe


def test_prepare_data_cas_normal(donnees):
    X_train, X_test, y_train, y_test = donnees
    assert X_train.shape == (55981, 35) and X_test.shape == (13996, 35)
    assert len(y_train) == 55981 and X_train.isna().sum().sum() == 0


def test_prepare_data_cas_limite_fichier_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.prepare_data(tmp_path / "absent.csv")


# ---------- modèle ----------
def test_make_prep_cas_normal():
    X = pd.DataFrame({"age": [1, 2, 3], "gender": ["F", "M", "F"]})
    sortie = mp.make_prep(X).fit_transform(X)
    assert sortie.shape == (3, 3)  # 2 colonnes one-hot pour gender + 1 colonne centrée-réduite pour age


def test_make_prep_cas_limite_que_des_numeriques():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0, 0, 1]})
    sortie = mp.make_prep(X).fit_transform(X)
    assert sortie.shape == (3, 2) and abs(sortie.mean()) < 1e-9  # centrées


def test_train_model_cas_normal(modele, donnees):
    _, X_test, _, _ = donnees
    s = modele.predict_proba(X_test.iloc[:100])[:, 1]
    assert s.shape == (100,) and ((s >= 0) & (s <= 1)).all()


def test_train_model_cas_limite_poids_des_positifs(modele, donnees):
    _, _, y_train, _ = donnees
    y = y_train[:3000]
    attendu = (y == 0).sum() / (y == 1).sum()  # calculé quand spw n'est pas donné
    assert modele.named_steps["clf"].get_params()["scale_pos_weight"] == pytest.approx(attendu)


def test_top10_cas_normal():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.arange(10, 0, -1)  # le seul réadmis a le score le plus élevé
    assert mp.top10(y, s) == 1.0


def test_top10_cas_limite_arrondi_superieur():
    # 10 % de 5 patients = 0,5 -> on garde 1 patient (arrondi au-dessus), jamais 0
    assert mp.top10(np.array([0, 1, 0, 0, 0]), np.array([0.1, 0.9, 0.2, 0.3, 0.4])) == 1.0


class Parfait:
    """Faux modèle qui donne à chaque patient sa vraie réponse comme score."""

    def __init__(self, y):
        self.y = np.asarray(y, dtype=float)

    def predict_proba(self, X):
        return np.column_stack([1 - self.y, self.y])


def test_evaluate_model_cas_normal(modele, donnees):
    _, X_test, _, y_test = donnees
    res = mp.evaluate_model(modele, X_test, y_test)
    assert set(res) == {"top10", "roc_auc", "pr_auc"}
    assert 0.55 < res["roc_auc"] < 0.75  # petit échantillon d'apprentissage : moins bon que le modèle complet


def test_evaluate_model_cas_limite_modele_parfait():
    y = np.array([0] * 18 + [1] * 2)
    assert mp.evaluate_model(Parfait(y), None, y) == {"top10": 1.0, "roc_auc": 1.0, "pr_auc": 1.0}


def test_save_model_et_load_model_cas_normal(tmp_path):
    chemin = tmp_path / "modele.joblib"
    mp.save_model({"poids": [1, 2, 3]}, chemin)
    assert mp.load_model(chemin) == {"poids": [1, 2, 3]}


def test_load_model_cas_limite_fichier_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.load_model(tmp_path / "absent.joblib")


# ---------- prédiction ----------
def test_preparer_nouveaux_cas_normal():
    X = mp.preparer_nouveaux(DATA / "nouveaux_patients.csv")
    assert len(X) == 1000
    assert {"total_visits", "admission_type", "diag_1_group"} <= set(X.columns)


def test_preparer_nouveaux_cas_limite_cellules_vides(tmp_path):
    df = pd.DataFrame([ligne(race="", medical_specialty="", diag_2="")]).drop(columns=["weight", "payer_code"])
    fichier = tmp_path / "nouveaux.csv"
    df.to_csv(fichier, index=False)
    X = mp.preparer_nouveaux(fichier)
    assert X.loc[0, "race"] == "Inconnu" and X.loc[0, "medical_specialty"] == "Inconnu"
    assert X.loc[0, "diag_2_group"] == "Aucun"


def test_predict_cas_normal(modele):
    X = mp.preparer_nouveaux(DATA / "nouveaux_patients.csv")
    pred = mp.predict(modele, X)
    assert len(pred) == 1000 and pred["prioritaire"].sum() == 100  # 10 % du lot
    assert pred.loc[pred["prioritaire"], "score"].min() >= pred.loc[~pred["prioritaire"], "score"].max()


def test_predict_cas_limite_petit_lot(modele):
    X = mp.preparer_nouveaux(DATA / "nouveaux_patients.csv").head(5)
    X["colonne_en_trop"] = 1  # ignorée : le modèle ne lit que ses variables
    assert mp.predict(modele, X)["prioritaire"].sum() == 1  # 10 % de 5 = 0,5 -> 1
