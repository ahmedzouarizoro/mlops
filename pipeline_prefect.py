"""Atelier 3 : pipeline Prefect.

Chaque task appelle une fonction de model_pipeline.py (celles qu'utilise main.py) ou un outil de contrôle du code ;
chaque flow enchaîne des tasks. Lancement direct, sans déploiement :
    python pipeline_prefect.py --flow all | train (ou entrainement) | evaluate | predict | code | install | clean
"""

import argparse
import importlib
import shutil
import subprocess  # nosec
import sys
from pathlib import Path

from prefect import flow, task

import model_pipeline

DOSSIER = Path(__file__).resolve().parent  # chemins absolus : le worker ne lance pas forcément depuis ce dossier
DEPOT = "https://github.com/ahmedzouarizoro/mlops.git"
DONNEES = DOSSIER / "data" / "diabetic_data.csv"
NOUVEAUX = DOSSIER / "data" / "nouveaux_patients.csv"
MODELE = DOSSIER / "model.joblib"
PREDICTIONS = DOSSIER / "predictions.csv"
# RQ de l'atelier : les contrôles ne portent que sur nos fichiers, pas sur .venv ni le reste du disque
FICHIERS_CODE = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "deploiement_prefect.py",
    "webhook_recepteur.py",
]
TESTS = ["test_model_pipeline.py", "test_webhook_recepteur.py"]


N_ESTIMATORS = 600


def lancer(*commande):
    """Lance une commande dans le dossier du projet ; si elle échoue, la task échoue."""
    subprocess.run(commande, cwd=DOSSIER, check=True)  # nosec


# ---------- tasks : projet et code ----------
@task
def recuperer_projet(dossier=DOSSIER, depot=DEPOT):
    """Étape 6 : clone le dépôt s'il n'est pas encore sur la machine, sinon le met à jour.
    model_pipeline est ensuite rechargé pour que la suite du flow utilise le code qui vient d'arriver."""
    if (Path(dossier) / ".git").exists():
        subprocess.run(["git", "-C", str(dossier), "pull", "--ff-only", "origin", "main"], check=True)  # nosec
    else:
        subprocess.run(["git", "clone", str(depot), str(dossier)], check=True)  # nosec
    importlib.reload(model_pipeline)


@task
def installer_dependances():
    lancer(sys.executable, "-m", "pip", "install", "-r", "requirements.txt")


@task
def formater_code():
    """black --check : signale le code mal formaté sans réécrire les fichiers (la copie locale reste celle du dépôt)."""
    lancer(sys.executable, "-m", "black", "--check", "--diff", *FICHIERS_CODE)


@task
def verifier_qualite():
    lancer(sys.executable, "-m", "flake8", *FICHIERS_CODE)


@task
def verifier_securite():
    """bandit -ll : gravité moyenne et plus ; les assert de contrôle des effectifs (gravité faible) ne bloquent pas."""
    lancer(sys.executable, "-m", "bandit", "-q", "-ll", *FICHIERS_CODE)


@task
def executer_tests():
    lancer(sys.executable, "-m", "pytest", "-q", *TESTS)


# ---------- tasks : données et modèle ----------
@task
def recuperer_donnees(data_path=DONNEES):
    """Le fichier brut n'est pas dans Git : il est téléchargé depuis l'UCI s'il manque."""
    return model_pipeline.telecharger_donnees(data_path)


@task
def preparer_donnees(data_path=DONNEES):
    return model_pipeline.prepare_data(data_path)


@task
def entrainer_modele(X_train, y_train):
    return model_pipeline.train_model(X_train, y_train, n_estimators=N_ESTIMATORS)


@task
def sauvegarder_modele(model, model_path=MODELE):
    model_pipeline.save_model(model, model_path)


@task
def charger_modele(model_path=MODELE):
    return model_pipeline.load_model(model_path)


@task
def evaluer_modele(model, X_test, y_test, run_id):
    return model_pipeline.evaluate_model(model, X_test, y_test, run_id)


@task
def predire(model, entree=NOUVEAUX, sortie=PREDICTIONS):
    """Score les nouveaux patients et écrit les prédictions. Les lots Floci donnent la réadmission réelle (readmis) :
    on la garde à côté du score pour vérifier que les prioritaires sont bien plus souvent réadmis."""
    X = model_pipeline.preparer_nouveaux(entree)
    pred = model_pipeline.predict(model, X)
    if "readmis" in X:
        pred["readmis"] = X["readmis"]
        print(
            f"Réadmis : {pred['readmis'].mean():.1%} du lot, "
            f"{pred.loc[pred['prioritaire'], 'readmis'].mean():.1%} des prioritaires"
        )
    pred.to_csv(sortie, index=False)
    print(f"{len(pred)} patients scorés, {pred['prioritaire'].sum()} prioritaires -> {sortie}")
    return pred


@task
def nettoyer():
    """Supprime ce que le pipeline produit : modèle, prédictions, caches Python et pytest."""
    for fichier in (MODELE, PREDICTIONS):
        fichier.unlink(missing_ok=True)
    for dossier in ("__pycache__", ".pytest_cache"):
        shutil.rmtree(DOSSIER / dossier, ignore_errors=True)


# ---------- flows ----------
def controler_code():
    """Les quatre étapes de suivi du code (étape 4), communes aux flows code et all."""
    formater_code()
    verifier_qualite()
    verifier_securite()
    executer_tests()


@flow(name="install", log_prints=True)
def flow_install():
    recuperer_projet()
    installer_dependances()


@flow(name="code", log_prints=True)
def flow_code():
    recuperer_projet()
    recuperer_donnees()
    controler_code()


@flow(name="all", log_prints=True)
def flow_all():
    recuperer_projet()
    recuperer_donnees()
    installer_dependances()
    controler_code()

    X_train, X_test, y_train, y_test = preparer_donnees()

    model, run_id = entrainer_modele(X_train, y_train)

    sauvegarder_modele(model)

    evaluer_modele(model, X_test, y_test, run_id)


@flow(name="train", log_prints=True)
def flow_train():
    recuperer_projet()
    recuperer_donnees()

    X_train, X_test, y_train, y_test = preparer_donnees()

    model, run_id = entrainer_modele(X_train, y_train)

    sauvegarder_modele(model)

    evaluer_modele(model, X_test, y_test, run_id)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    recuperer_donnees()

    _, X_test, _, y_test = preparer_donnees()

    # À ce stade, il faut choisir le run MLflow à évaluer.
    # Nous compléterons cette partie à l'étape suivante.


@flow(name="predict", log_prints=True)
def flow_predict():
    predire(charger_modele())


@flow(name="clean", log_prints=True)
def flow_clean():
    nettoyer()


@task
def demarrer_api():
    subprocess.run(  # nosec
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000"],
        check=True,
    )


@flow(name="api", log_prints=True)
def flow_api():
    demarrer_api()


@task
def demarrer_mlflow(port=5000):
    """Démarre le serveur MLflow s'il ne répond pas déjà."""
    import subprocess  # nosec
    import sys
    import time
    import urllib.request

    url = f"http://127.0.0.1:{port}/health"

    def repond():
        try:
            return urllib.request.urlopen(url, timeout=2).status == 200  # nosec
        except Exception:
            return False

    if repond():
        print("MLflow tourne déjà.")
        return url

    with open("mlflow.log", "ab") as log:
        subprocess.Popen(  # nosec
            [
                sys.executable,
                "-m",
                "mlflow",
                "server",
                "--backend-store-uri",
                "sqlite:///mlflow.db",
                "--host",
                "0.0.0.0",  # nosec
                "--port",
                str(port),
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
        )

    for _ in range(60):
        if repond():
            print("MLflow démarré :", url)
            return url
        time.sleep(1)
    raise RuntimeError("MLflow n'a pas démarré, voir mlflow.log")


@flow(name="mlflow", log_prints=True)
def flow_mlflow():
    demarrer_mlflow()


FLOWS = {
    "mlflow": flow_mlflow,
    "all": flow_all,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "code": flow_code,
    "install": flow_install,
    "clean": flow_clean,
    "api": flow_api,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", required=True, choices=FLOWS)
    parser.add_argument("--n_estimators", type=int, default=600)
    args = parser.parse_args()
    N_ESTIMATORS = args.n_estimators
    FLOWS[args.flow]()
