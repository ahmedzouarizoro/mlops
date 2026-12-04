"""Récepteur du webhook GitHub (étape 4 du schéma) : vérifie que la requête vient bien de GitHub, ne garde que les push
sur main, puis demande au serveur Prefect de lancer le déploiement code (étape 5) ; le worker l'exécute (étape 6).

Lancement depuis le dossier du projet, avec un fichier .env (non versionné) contenant GITHUB_WEBHOOK_SECRET=... :
    uvicorn webhook_recepteur:app --port 8001 --env-file .env
puis ngrok http 8001 ; dans GitHub (Settings, Webhooks) : URL https://<domaine ngrok>/webhook,
Content type application/json, même secret, événement push.
"""

import hashlib
import hmac
import os

from fastapi import FastAPI, Header, HTTPException, Request
from prefect.deployments import arun_deployment

SECRET = os.environ["GITHUB_WEBHOOK_SECRET"].encode()  # absent : le récepteur refuse de démarrer
BRANCHE = "refs/heads/main"
DEPLOIEMENT = "code/ml-pipeline-code"

app = FastAPI()


def signature_valide(corps, signature):
    """GitHub signe le corps de la requête avec le secret partagé (HMAC-SHA256, en-tête X-Hub-Signature-256).
    On refait le calcul et on compare en temps constant : sans le secret, impossible de fabriquer une signature."""
    attendue = "sha256=" + hmac.new(SECRET, corps, hashlib.sha256).hexdigest()
    return hmac.compare_digest(attendue, signature)


@app.post("/webhook")
async def webhook(request: Request, x_github_event: str = Header(""), x_hub_signature_256: str = Header("")):
    corps = await request.body()
    if not signature_valide(corps, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="signature invalide")
    if x_github_event == "ping":  # envoyé par GitHub à la création du webhook
        return {"statut": "pong"}
    if x_github_event != "push" or (await request.json()).get("ref") != BRANCHE:
        return {"statut": "ignoré"}
    run = await arun_deployment(DEPLOIEMENT, timeout=0)  # timeout=0 : répond à GitHub sans attendre la fin du flow
    return {"statut": "lancé", "flow_run": run.name}
