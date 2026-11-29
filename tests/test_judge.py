"""judge.py against the real Anthropic SDK, with the network replaced.

The SDK builds and parses every request for real; only the HTTP layer replays
scripted responses. So these check the exact request judge() sends, with no
API key and no cost.
"""

from __future__ import annotations

import json
from pathlib import Path

import anthropic
import httpx2
import pytest

import judge


def message(content: list[dict], stop_reason: str = "end_turn") -> dict:
    return {"id": "msg_test", "type": "message", "role": "assistant",
            "model": "claude-opus-5-5", "content": content, "stop_reason": stop_reason,
            "stop_sequence": None, "usage": {"input_tokens": 50, "output_tokens": 20}}


class Scripted:
    def __init__(self, *responses: dict) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(200, json=self.responses.pop(0))

    @property
    def body(self) -> dict:
        return json.loads(self.requests[-1].content)

    def client(self) -> anthropic.Anthropic:
        return anthropic.Anthropic(
            api_key="sk-test", max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self._handle)))


VERDICT = {"verdict": "partially_supported",
           "unsupported_claims": ["cost 20 million pounds"],
           "note": "The cost is not in the context."}
ARGS = ("When was it built?", "It opened in 1932.", "1932, and it cost 20 million pounds.")


def test_returns_the_structured_verdict() -> None:
    s = Scripted(message([{"type": "text", "text": json.dumps(VERDICT)}]))
    v = judge.judge(*ARGS, client=s.client())
    assert v.verdict == "partially_supported"
    assert v.unsupported_claims == ["cost 20 million pounds"]


def test_the_request() -> None:
    s = Scripted(message([{"type": "text", "text": json.dumps(VERDICT)}]))
    judge.judge(*ARGS, client=s.client())
    body = s.body
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 16000  # room for thinking and the verdict
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert judge.FALLBACK_BETA in s.requests[-1].headers["anthropic-beta"]
    assert "QUESTION:\nWhen was it built?" in body["messages"][0]["content"]


def test_models_without_fallbacks_are_not_sent_them() -> None:
    s = Scripted(message([{"type": "text", "text": json.dumps(VERDICT)}]))
    judge.judge(*ARGS, client=s.client(), model="claude-opus-4-8")
    assert "fallbacks" not in s.body
    assert "server-side-fallback" not in s.requests[-1].headers.get("anthropic-beta", "")


@pytest.mark.parametrize("stop_reason,message_part", [
    ("refusal", "declined"),
    ("max_tokens", "ran out of output tokens"),
])
def test_no_verdict_raises_instead_of_returning_none(stop_reason: str, message_part: str) -> None:
    s = Scripted(message([], stop_reason))
    with pytest.raises(judge.JudgeError, match=message_part):
        judge.judge(*ARGS, client=s.client())


CREDENTIAL_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
                   "ANTHROPIC_FEDERATION_RULE_ID")


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))
    return tmp_path


def test_no_credentials(config_dir: Path) -> None:
    assert judge.have_credentials() is False


def test_an_ant_login_profile_counts(config_dir: Path) -> None:
    (config_dir / "credentials").mkdir()
    (config_dir / "credentials" / "default.json").write_text("{}", encoding="utf-8")
    assert judge.have_credentials() is True


def test_the_demo_without_credentials_prints_the_plan(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    judge._demo()
    out = capsys.readouterr().out
    assert "No Anthropic credentials found" in out
    assert "cost 20 million pounds" in out
