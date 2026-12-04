"""Tests du récepteur : signature, filtre push / main, appel au déploiement (remplacé par un faux)."""

import hashlib
import hmac
import json
import os
from types import SimpleNamespace

os.environ.setdefault("GITHUB_WEBHOOK_SECRET", "secret-de-test")

from fastapi.testclient import TestClient  # noqa: E402

import webhook_recepteur  # noqa: E402

client = TestClient(webhook_recepteur.app)


def envoyer(evenement, charge, secret=None):
    corps = json.dumps(charge).encode()
    cle = (secret or os.environ["GITHUB_WEBHOOK_SECRET"]).encode()
    signature = "sha256=" + hmac.new(cle, corps, hashlib.sha256).hexdigest()
    entetes = {"X-GitHub-Event": evenement, "X-Hub-Signature-256": signature, "Content-Type": "application/json"}
    return client.post("/webhook", content=corps, headers=entetes)


def faux_deploiement(monkeypatch):
    appels = []

    async def faux(nom, timeout=None):
        appels.append(nom)
        return SimpleNamespace(name="faux-run")

    monkeypatch.setattr(webhook_recepteur, "arun_deployment", faux)
    return appels


def test_push_sur_main_lance_le_deploiement(monkeypatch):
    appels = faux_deploiement(monkeypatch)
    r = envoyer("push", {"ref": "refs/heads/main"})
    assert r.status_code == 200 and r.json()["statut"] == "lancé"
    assert appels == ["code/ml-pipeline-code"]


def test_mauvaise_signature_refusee(monkeypatch):
    appels = faux_deploiement(monkeypatch)
    assert envoyer("push", {"ref": "refs/heads/main"}, secret="autre-secret").status_code == 401
    assert client.post("/webhook", content=b"{}", headers={"X-GitHub-Event": "push"}).status_code == 401  # sans en-tête
    assert appels == []


def test_autre_branche_et_ping_ignores(monkeypatch):
    appels = faux_deploiement(monkeypatch)
    assert envoyer("push", {"ref": "refs/heads/dev"}).json()["statut"] == "ignoré"
    assert envoyer("ping", {"zen": "Keep it logically awesome."}).json()["statut"] == "pong"
    assert appels == []
