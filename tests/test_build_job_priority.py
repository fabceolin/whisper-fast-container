import importlib
import sys
from pathlib import Path

import pytest
from kubernetes import config

ROOT = Path(__file__).resolve().parent.parent
ENV = {
    "FAST_IMAGE": "img:test",
    "FAST_HOST_DATA_DIR": "/d",
    "FAST_HOST_CACHE_DIR": "/c",
}


def _carregar(monkeypatch, **env):
    """Set env, stub the in-cluster config and import a fresh api/app.py."""
    monkeypatch.delenv("FAST_PRIORITY_CLASS", raising=False)
    for key, value in {**ENV, **env}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(config, "load_incluster_config", lambda: None)
    monkeypatch.syspath_prepend(str(ROOT / "api"))
    # Drop the module after the test so other tests never see a stale copy.
    monkeypatch.delitem(sys.modules, "app", raising=False)
    return importlib.import_module("app")


def _spec(app):
    job, _ = app.build_job("r1", "a.wav", "medium", "pt", 5, 500)
    return job.spec.template.spec


def test_job_carrega_a_classe_oportunista(monkeypatch):
    app = _carregar(monkeypatch, FAST_PRIORITY_CLASS="gpu-opportunistic")
    spec = _spec(app)
    assert spec.priority_class_name == "gpu-opportunistic"
    assert spec.termination_grace_period_seconds is None


def test_sem_env_nao_pede_classe(monkeypatch):
    app = _carregar(monkeypatch, FAST_PRIORITY_CLASS="")
    assert _spec(app).priority_class_name is None
