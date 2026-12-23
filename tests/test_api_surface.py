"""What the guide promises to keep until 2.0. Changing this file is a breaking change."""

import json

import pytest

import guardrails_ko
from guardrails_ko import KoreanGuard
from guardrails_ko.cli import main
from guardrails_ko.detectors import REGISTRY

FINDING = {"detector", "type", "start", "end", "score", "action", "message", "rule"}
RESULT = {"action", "allowed", "findings", "elapsed_ms"}


def test_names():
    assert {
        "PII", "Action", "BlockedError", "Detector", "Finding", "KoreanGuard", "Language", "Length", "Profanity", "PromptInjection",
        "Result", "Secrets", "StreamGuard", "StreamRestorer", "Tone", "aguard_stream", "guard_stream", "restore",
    } <= set(guardrails_ko.__all__)  # fmt: skip


def test_finding_types():
    kinds = {name: cls.types_produced for name, cls in REGISTRY.items()}
    assert kinds["prompt_injection"] >= {"OVERRIDE", "PROMPT_LEAK", "JAILBREAK", "DELIMITER", "MODEL"}
    assert kinds["pii"] >= {
        "RRN", "FRN", "PHONE", "EMAIL", "CARD", "ACCOUNT", "PASSPORT", "DRIVER_LICENSE", "VEHICLE", "ADDRESS", "NAME", "BIRTHDATE",
        "IP", "BUSINESS_NUMBER",
    }  # fmt: skip
    assert kinds["secrets"] >= {"PRIVATE_KEY", "PASSWORD", "JWT", "AWS_ACCESS_KEY", "GITHUB_TOKEN"}
    assert kinds["profanity"] >= {"PROFANITY", "HATE"}
    assert kinds["tone"] >= {"CASUAL", "POLITE"}
    assert kinds["language"] >= {"NOT_KOREAN", "FOREIGN_SCRIPT"}
    assert kinds["length"] >= {"TOO_SHORT", "TOO_LONG"}


def test_records():
    record = KoreanGuard.for_output().check("010-1234-5678").to_dict()
    assert record.keys() >= RESULT and record["findings"][0].keys() >= FINDING


def test_command_line(capsys):
    assert main(["check", "--json", "010-1234-5678"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record.keys() >= RESULT | {"text"} and record["findings"][0].keys() >= FINDING


def test_http():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from guardrails_ko.server import create_app

    client = TestClient(create_app(api_key=""))
    one = client.post("/v1/check", json={"text": "010-1234-5678", "direction": "input"}).json()
    many = client.post("/v1/check/batch", json={"texts": ["010-1234-5678"], "direction": "output"}).json()
    for record in (one, many["results"][0]):
        assert record.keys() >= RESULT | {"text"} and record["findings"][0].keys() >= FINDING
    assert client.get("/healthz").json().keys() >= {"status", "version"}
    assert "guardrails_ko_decisions_total" in client.get("/metrics").text
