import importlib
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from kubernetes import config

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from hotwords_merge import (  # noqa: E402
    apply_json_replacements,
    llm_hotwords_pass,
    merge,
    phonetically_plausible,
    term_tokens,
)
from transcribe import guess_effective_language, resolve_cohere_model  # noqa: E402

HOTWORDS = "Fabricio, Saurabh, Kartik, Arvind, Extra Space, Dolt, Databricks, ProSil, RoHS, Claude"


def test_resolve_cohere_model():
    assert resolve_cohere_model("cohere-transcribe-2.0") == "CohereLabs/cohere-transcribe-2.0"
    assert resolve_cohere_model("cohere-transcribe-2.0-nano") == "CohereLabs/cohere-transcribe-2.0-nano"
    assert resolve_cohere_model("CohereLabs/cohere-transcribe-2.0") == "CohereLabs/cohere-transcribe-2.0"
    assert resolve_cohere_model("large-v3") is None
    assert resolve_cohere_model("medium") is None


def test_guess_effective_language():
    assert guess_effective_language("pt", "hello world") == "pt"
    assert guess_effective_language("en", "olá mundo") == "en"
    assert guess_effective_language("auto", "Então a gente não tem porque isso está aqui para você") == "pt"
    assert guess_effective_language("auto", "The team will have that ready for what they think about this") == "en"


def test_phonetic_guardrail_accepts_real_mishearings():
    for old, new in [
        ("Rosa", "RoHS"),
        ("ROS", "RoHS"),
        ("Cloud", "Claude"),
        ("Cartic", "Kartik"),
        ("Karthik", "Kartik"),
        ("Soraf", "Saurabh"),
        ("Exospace", "Extra Space"),
        ("X-ray", "Extra"),
        ("data breaks", "Databricks"),
        ("Arun", "Arvind"),
        ("Arvin", "Arvind"),
        ("DALT", "Dolt"),
        ("Fossil", "ProSil"),
    ]:
        assert phonetically_plausible(old, new), f"should accept {old!r} -> {new!r}"


def test_phonetic_guardrail_blocks_llm_wild_guesses():
    for old, new in [
        ("debt card", "Databricks"),
        ("Spider Singer", "ProSil"),
        ("Spider", "ProSil"),
        ("Wazoo", "Vault"),
        ("Patricia", "Pranita"),
        ("dev tool", "Databricks"),
        ("Bye. Bye. Bye.", "Matt."),
    ]:
        assert not phonetically_plausible(old, new), f"should reject {old!r} -> {new!r}"


def test_merge_canonical_case_upgrade():
    plain = "we pushed to dolt and talked to extra space."
    boosted = "we pushed to Dolt and talked to Extra Space."
    merged, fixes = merge(plain, boosted, HOTWORDS, require_phonetic=True)
    assert merged == "we pushed to Dolt and talked to Extra Space."
    assert fixes == [("dolt", "Dolt"), ("extra", "Extra"), ("space.", "Space.")]


def test_merge_acoustic_allows_non_phonetic_audio_fixes():
    plain = "Probably show, right? Patricia and dev tool."
    boosted = "Fabricio, right? Fabricio and Dolt."
    merged, fixes = merge(plain, boosted, HOTWORDS, require_phonetic=False)
    assert merged == "Fabricio, right? Fabricio and Dolt."
    assert len(fixes) == 3


def test_merge_llm_blocks_non_phonetic_hallucinations():
    plain = "California schools and debt card databases, plus Rosa and Cloud."
    boosted = "California schools and Databricks databases, plus RoHS and Claude."
    merged, fixes = merge(plain, boosted, HOTWORDS, require_phonetic=True)
    assert "debt card" in merged
    assert "Databricks" not in merged
    assert "RoHS" in merged
    assert "Claude" in merged
    assert fixes == [("Rosa", "RoHS"), ("Cloud.", "Claude.")]


def test_llm_hotwords_pass_uses_json_and_guardrail():
    plain = "Está pedindo 80 Plus, Rosa, Anatel e faço sozinho com o Cloud."
    fake_resp = MagicMock()
    fake_resp.read.return_value = json.dumps({
        "message": {
            "content": json.dumps({
                "replacements": [
                    {"old": "Rosa", "new": "RoHS"},
                    {"old": "Cloud", "new": "Claude"},
                    {"old": "Anatel", "new": "Databricks"},  # bogus guess -> must be blocked!
                ]
            })
        }
    }).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp
    with patch("hotwords_merge.urllib.request.urlopen", return_value=fake_resp):
        merged, fixes = llm_hotwords_pass(plain, HOTWORDS)
    assert merged == "Está pedindo 80 Plus, RoHS, Anatel e faço sozinho com o Claude."
    assert fixes == [("Rosa,", "RoHS,"), ("Cloud.", "Claude.")]


def test_llm_hotwords_pass_raises_explicitly_on_bad_json():
    fake_resp = MagicMock()
    fake_resp.read.return_value = json.dumps({"message": {"content": "not json"}}).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp
    with patch("hotwords_merge.urllib.request.urlopen", return_value=fake_resp):
        with pytest.raises(json.JSONDecodeError):
            llm_hotwords_pass("hello world", HOTWORDS)


@pytest.fixture
def app(monkeypatch):
    sys.modules.pop("app", None)
    for k, v in {
        "FAST_IMAGE": "img:test",
        "FAST_HOST_DATA_DIR": "/d",
        "FAST_HOST_CACHE_DIR": "/c",
        "FAST_OLLAMA_URL": "http://ollamamq/api/chat",
        "FAST_OLLAMA_MODEL": "qwen3.6",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(config, "load_incluster_config", lambda: None)
    monkeypatch.syspath_prepend(str(ROOT / "api"))
    yield importlib.import_module("app")
    sys.modules.pop("app", None)


def test_build_job_hotwords_modes(app):
    job_plain, _ = app.build_job("r1", "a.wav", "cohere-transcribe-2.0", "auto", 5, 500)
    args_plain = job_plain.spec.template.spec.containers[0].args
    assert not any(a.startswith("--hotwords") for a in args_plain)

    job_both, _ = app.build_job(
        "r2", "a.wav", "cohere-transcribe-2.0", "en", 5, 500,
        hotwords="Fabricio, Kartik", hotwords_mode="both", batch_size=8,
    )
    c = job_both.spec.template.spec.containers[0]
    assert "--hotwords=Fabricio, Kartik" in c.args
    assert "--hotwords-mode=both" in c.args
    env_map = {e.name: e.value for e in (c.env or [])}
    assert env_map["OLLAMA_URL"] == "http://ollamamq/api/chat"
    assert env_map["OLLAMA_MODEL"] == "qwen3.6"
