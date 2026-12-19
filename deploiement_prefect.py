"""Étape 5 : enregistre chaque flow comme déploiement, avec sa planification, puis exécute les runs (terminal 2).

Prérequis : prefect server start (terminal 1) et
    prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
Lancement manuel (terminal 3) : prefect deployment run 'code/ml-pipeline-code'
Chaque planification précise le fuseau Africa/Tunis : sans lui, Prefect compte en UTC (une heure plus tard qu'à Tunis).
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    flow_all,
    flow_clean,
    flow_code,
    flow_evaluate,
    flow_install,
    flow_mlflow,
    flow_predict,
    flow_train,
)

TUNIS = "Africa/Tunis"

if __name__ == "__main__":
    serve(
        # chaque nuit à 2 h : contrôle du code, préparation, entraînement, sauvegarde, évaluation
        flow_all.to_deployment(
            "ml-pipeline-all", schedule=Cron("0 2 * * *", timezone=TUNIS), tags=["mlops", "full-pipeline"]
        ),
        # chaque lundi à 3 h : réentraînement hebdomadaire
        flow_train.to_deployment(
            "ml-pipeline-train", schedule=Cron("0 3 * * 1", timezone=TUNIS), tags=["mlops", "training"]
        ),
        # toutes les heures : prédiction
        flow_predict.to_deployment(
            "ml-pipeline-predict", schedule=Cron("0 * * * *", timezone=TUNIS), tags=["mlops", "prediction"]
        ),
        # sans planification : opérations ponctuelles, lancées à la main (bouton Run ou prefect deployment run)
        flow_code.to_deployment("ml-pipeline-code", tags=["mlops", "quality"]),
        flow_evaluate.to_deployment("ml-pipeline-evaluate", tags=["mlops", "evaluation"]),
        flow_install.to_deployment("ml-pipeline-install", tags=["mlops", "setup"]),
        flow_clean.to_deployment("ml-pipeline-clean", tags=["mlops", "maintenance"]),
        # sans planification : démarre le serveur MLflow (lancé à la main)
        flow_mlflow.to_deployment("ml-pipeline-mlflow", tags=["mlops", "mlflow"]),
        limit=1,  # un run à la fois : predict ne lit jamais model.joblib pendant que all ou train l'écrit
    )
