"""Pipeline du notebook final v2 (Diabetes 130-US Hospitals), découpé en fonctions (Atelier 2 : modularisation).

prepare_data() enchaîne une fonction par étape de la section III du notebook (3.0.1 à 3.0.5, puis découpage 3.2.1) ;
train_model(), evaluate_model(), save_model() et load_model() reprennent la section IV (XGBoost réglé, modèle retenu).
"""

import io
import math
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import subprocess  # nosec
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def init_mlflow():
    """Configure MLflow au moment de l'utiliser (pas à l'import)."""
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("diabetes-readmission")


def start_run(**kwargs):
    init_mlflow()
    return mlflow.start_run(**kwargs)


RS = 42
UCI_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
MEDS_23 = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
# liste figée (seuil 0,1 % calculé sur le fichier complet, pas sur la cohorte)
MEDS_RARES = [
    "acetohexamide",
    "glimepiride-pioglitazone",
    "metformin-pioglitazone",
    "metformin-rosiglitazone",
    "troglitazone",
    "glipizide-metformin",
    "tolbutamide",
    "miglitol",
    "tolazamide",
    "chlorpropamide",
    "citoglipton",
    "examide",
]


# ---------- regroupements (3.0.4) ----------
def map_admission(x):
    return {1: "Emergency", 2: "Urgent", 3: "Elective"}.get(x, "Inconnu")


def map_discharge(x):
    if x == 1:
        return "Home"
    if x in (6, 8):
        return "Home with care"
    if x == 3:
        return "SNF"
    if x == 22:
        return "Rehab"
    if x == 7:
        return "AMA"
    if x in (18, 25, 26):
        return "Inconnu"
    return "Other"


def map_source(x):
    if x in (1, 2, 3):
        return "Referral"
    if x == 7:
        return "Emergency room"
    if x in (4, 5, 6, 10, 18, 22, 25, 26):
        return "Transfer"
    return "Inconnu"


def group_specialty(x):
    if x == "Inconnu":
        return "Inconnu"
    if x in ("InternalMedicine", "Family/GeneralPractice"):
        return x
    if "Emergency/Trauma" in x:
        return "Emergency/Trauma"
    if "Cardiology" in x:
        return "Cardiology"
    if "Surgery" in x or "Surgical" in x:
        return "Surgery"
    return "Other"


def group_icd9(code):
    if pd.isna(code):
        return "Aucun"
    code = str(code).strip()
    if code.startswith(("V", "E")):
        return "Autre"
    x = float(code)
    if 390 <= x < 460 or math.floor(x) == 785:
        return "Circulatoire"
    if 460 <= x < 520 or math.floor(x) == 786:
        return "Respiratoire"
    if 520 <= x < 580 or math.floor(x) == 787:
        return "Digestif"
    if 250 <= x < 251:
        return "Diabète"
    if 800 <= x < 1000:
        return "Traumatisme"
    if 710 <= x < 740:
        return "Musculo-squelettique"
    if 580 <= x < 630 or math.floor(x) == 788:
        return "Génito-urinaire"
    if 140 <= x < 240:
        return "Tumeur"
    return "Autre"


# ---------- étapes de la préparation ----------
def telecharger_donnees(data_path="data/diabetic_data.csv", url=UCI_URL):
    """Télécharge le fichier brut depuis l'UCI s'il n'est pas déjà sur la machine (19 Mo : il n'est pas dans Git).
    L'archive (3 Mo) contient diabetic_data.csv, identique octet pour octet au fichier utilisé jusqu'ici."""
    data_path = Path(data_path)
    if data_path.exists():
        return data_path
    data_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as reponse:  # nosec B310
        archive = zipfile.ZipFile(io.BytesIO(reponse.read()))
    data_path.write_bytes(archive.read("diabetic_data.csv"))
    print(f"Données téléchargées : {data_path}")
    return data_path


def charger_donnees(data_path="data/diabetic_data.csv"):
    """Lit le fichier brut UCI. Seul « ? » est une valeur manquante (sinon pandas lit « None » comme NaN)."""
    raw = pd.read_csv(data_path, keep_default_na=False, na_values=["?"], low_memory=False)
    assert raw.shape == (101766, 50)
    return raw


def ajouter_variables_derivees(df):
    """3.0.1 : total des visites de l'année précédente, médicaments du diabète actifs, médicaments modifiés."""
    df = df.copy()
    df["total_visits"] = df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    df["nb_meds_used"] = (df[MEDS_23] != "No").sum(axis=1)
    df["nb_med_changes"] = df[MEDS_23].isin(["Up", "Down"]).sum(axis=1)
    return df


def filtrer_cohorte(df, etapes=None):
    """3.0.2 : exclut décès et soins palliatifs, garde le premier séjour par patient, retire genre inconnu et diag_1
    absent.
    `etapes` (dict, optionnel) reçoit l'effectif après chaque étape."""
    etapes = {} if etapes is None else etapes
    etapes["séjours bruts"] = len(df)
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    assert etapes["séjours bruts"] - len(df) == 2423
    etapes["sans décès / soins palliatifs"] = len(df)
    df = df.sort_values(["patient_nbr", "encounter_id"]).drop_duplicates(subset="patient_nbr", keep="first")
    assert len(df) == 69990
    etapes["premier séjour par patient"] = len(df)
    df = df[df["gender"] != "Unknown/Invalid"]
    assert len(df) == 69987
    etapes["genre connu"] = len(df)
    df = df[df["diag_1"].notna()]
    assert len(df) == 69977
    etapes["diagnostic principal connu"] = len(df)
    return df.copy()


def traiter_manquants(df):
    """3.0.3 : supprime weight et payer_code ; manquants de race et spécialité -> « Inconnu » ;
    examen non fait -> « Non testé »."""
    df = df.drop(columns=["weight", "payer_code"], errors="ignore")  # absentes des fichiers de nouveaux patients
    df["race"] = df["race"].fillna("Inconnu")
    df["medical_specialty"] = df["medical_specialty"].fillna("Inconnu")
    df["A1Cresult"] = df["A1Cresult"].replace("None", "Non testé")
    df["max_glu_serum"] = df["max_glu_serum"].replace("None", "Non testé")
    return df


def regrouper_categories(df):
    """3.0.4 : regroupe admission, sortie, provenance, spécialité, âge (rang 0-9) et diagnostics (familles CIM-9)."""
    df = df.copy()
    df["admission_type"] = df["admission_type_id"].apply(map_admission)
    df["discharge_disposition"] = df["discharge_disposition_id"].apply(map_discharge)
    df["admission_source"] = df["admission_source_id"].apply(map_source)
    df["medical_specialty"] = df["medical_specialty"].apply(group_specialty)
    df["age"] = df["age"].map({f"[{10*i}-{10*(i+1)})": i for i in range(10)})
    assert df["age"].notna().all()
    for i in (1, 2, 3):
        df[f"diag_{i}_group"] = df[f"diag_{i}"].apply(group_icd9)
    return df.drop(columns=["diag_1", "diag_2", "diag_3"])


def finaliser_variables(df):
    """3.0.5 : retire les 12 médicaments rares et diabetesMed, crée la cible (réadmission < 30 j), retire
    identifiants et codes."""
    df = df.drop(columns=MEDS_RARES)
    assert (df["diabetesMed"].eq("Yes") == (df["nb_meds_used"] > 0)).all()  # diabetesMed se déduit des médicaments
    df = df.drop(columns=["diabetesMed"])
    df["target_readmission"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(
        columns=[
            "readmitted",
            "encounter_id",
            "patient_nbr",
            "admission_type_id",
            "discharge_disposition_id",
            "admission_source_id",
        ]
    ).reset_index(drop=True)
    assert len(df) == 69977 and df.isna().sum().sum() == 0 and round(df["target_readmission"].mean(), 4) == 0.0898
    return df


def separer_train_test(df):
    """3.2.1 : découpage stratifié 80 / 20, graine 42."""
    y = df["target_readmission"].values
    X = df.drop(columns=["target_readmission"])
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)


def prepare_data(data_path="data/diabetic_data.csv"):
    """Charge et prépare les données (section III). Renvoie X_train, X_test, y_train, y_test.
    Le centrage-réduction et le one-hot ne sont pas faits ici : ils sont appris dans le pipeline du modèle, sur
    l'apprentissage seul.
    """
    df = charger_donnees(data_path)
    df = ajouter_variables_derivees(df)
    df = filtrer_cohorte(df)
    df = traiter_manquants(df)
    df = regrouper_categories(df)
    df = finaliser_variables(df)
    return separer_train_test(df)


# ---------- modèle ----------
def make_prep(X):
    """One-hot des variables qualitatives, centrage-réduction des numériques."""
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    nums = [c for c in X.columns if c not in cats]
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats), ("num", StandardScaler(), nums)]
    )


def train_model(X_train, y_train, spw=None, n_estimators=600):
    """Entraîne XGBoost et enregistre le modèle dans MLflow."""

    if spw is None:
        spw = float((y_train == 0).sum() / (y_train == 1).sum())

    params = {
        "n_estimators": n_estimators,
        "learning_rate": 0.02,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": spw,
        "random_state": RS,
    }

    clf = XGBClassifier(
        **params,
        n_jobs=-1,
        eval_metric="logloss",
    )

    model = Pipeline(
        [
            ("prep", make_prep(X_train)),
            ("clf", clf),
        ]
    )

    with start_run(run_name=f"xgb-{n_estimators}-arbres") as run:
        model.fit(X_train, y_train)

        mlflow.log_params(params)

        try:
            commit = subprocess.check_output(  # nosec
                ["git", "rev-parse", "--short", "HEAD"],
                text=True,
            ).strip()
        except Exception:
            commit = "unknown"

        mlflow.set_tags(
            {
                "model": "XGBoost",
                "project": "diabetes-readmission",
                "git_commit": commit,
            }
        )

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(5),
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )

        run_id = run.info.run_id

    print("Run MLflow créé :", run_id)

    return model, run_id

    clf = XGBClassifier(
        **params,
        n_jobs=-1,
        eval_metric="logloss",
    )

    model = Pipeline([("prep", make_prep(X_train)), ("clf", clf)])

    with start_run(run_name="xgboost-diabetes") as run:
        # Entraînement
        model.fit(X_train, y_train)

        # Enregistrement des paramètres
        mlflow.log_params(params)

        # Enregistrement des tags
        try:
            commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()  # nosec
        except Exception:
            commit = "unknown"

        mlflow.set_tags(
            {
                "model": "XGBoost",
                "project": "diabetes-readmission",
                "git_commit": commit,
            }
        )

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(5),
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )

        run_id = run.info.run_id

    print("Run MLflow créé :", run_id)

    return model, run_id


def top10(y_true, s, frac=0.10):
    """Part de réadmis parmi les 10 % de patients aux scores les plus élevés."""
    n = int(math.ceil(frac * len(s)))
    return float(np.asarray(y_true)[np.argsort(-np.asarray(s), kind="stable")[:n]].mean())


def evaluate_model(model, X_test, y_test, run_id=None):
    """Évalue le modèle et enregistre les métriques dans MLflow."""

    s = model.predict_proba(X_test)[:, 1]

    res = {
        "top10": top10(y_test, s),
        "roc_auc": roc_auc_score(y_test, s),
        "pr_auc": average_precision_score(y_test, s),
    }

    print(f"Top 10 % : {res['top10']:.2%} | " f"ROC-AUC : {res['roc_auc']:.3f} | " f"PR-AUC : {res['pr_auc']:.3f}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_test, s)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {res['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title("Courbe ROC")
    plt.legend()
    plt.savefig("roc_curve.png")
    plt.close()

    if run_id is not None:
        with start_run(run_id=run_id):
            mlflow.log_metrics(res)
            mlflow.log_artifact("roc_curve.png")
    else:
        with start_run(run_name="evaluation"):
            mlflow.log_metrics(res)
            mlflow.log_artifact("roc_curve.png")

    return res


def save_model(model, model_path="model.joblib"):
    """Enregistre le modèle (prétraitement compris) avec joblib."""
    joblib.dump(model, model_path)
    print(f"Modèle enregistré : {model_path}")


def load_model(model_path="model.joblib"):
    """Recharge un modèle enregistré par save_model()."""
    model = joblib.load(model_path)
    print(f"Modèle chargé : {model_path}")
    return model


# ---------- prédiction sur de nouveaux patients ----------
def preparer_nouveaux(data_path="data/nouveaux_patients.csv"):
    """Nouveaux patients au format du fichier brut (sans identifiants ni réadmission, cellule vide = manquant) :
    mêmes transformations que prepare_data, sans le filtrage de cohorte ni les contrôles d'effectifs propres au
    fichier UCI.
    """
    df = pd.read_csv(data_path, keep_default_na=False, na_values=["", "?"], low_memory=False)
    df = ajouter_variables_derivees(df)
    df = traiter_manquants(df)
    return regrouper_categories(df)


def predict(model, X, frac=0.10):
    """Score de risque de chaque patient ; prioritaire = parmi les 10 % de scores les plus élevés du lot.
    Le modèle ne lit que ses propres variables (feature_names_in_) : les colonnes en trop sont ignorées."""
    s = model.predict_proba(X[model.feature_names_in_])[:, 1]
    prioritaire = np.zeros(len(s), dtype=bool)
    prioritaire[np.argsort(-s, kind="stable")[: int(math.ceil(frac * len(s)))]] = True
    return pd.DataFrame({"score": s, "prioritaire": prioritaire}, index=X.index)
