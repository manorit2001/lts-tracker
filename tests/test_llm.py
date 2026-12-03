# SPDX-License-Identifier: GPL-2.0-only
#
# Copyright (C) 2026 Texas Instruments Incorporated - https://www.ti.com/
# Author: Manorit Chawdhry
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 2 as
# published by the Free Software Foundation.
#
# This program is distributed WITHOUT ANY WARRANTY; without even the
# implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License in LICENSE for more details.

import json
import stat
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from upstream_tracker import classification
from upstream_tracker.utils import llm


def test_llm_configuration_uses_only_local_config(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://environment.invalid")
    monkeypatch.setenv("LLM_API_KEY", "environment-key")
    monkeypatch.setenv("LLM_MODEL", "environment-model")
    config = llm.LLMConfig(None, None, None)
    config.configure(None)
    assert not config.enabled
    config.configure(SimpleNamespace(ANTHROPIC_BASE_URL="https://local.invalid", LLM_API_KEY="local-key", LLM_MODEL="local-model"))
    assert (config.base_url, config.api_key, config.model) == ("https://local.invalid", "local-key", "local-model")


def test_classification_request_spacing_includes_retries(monkeypatch):
    now = [0.0]
    starts = []
    monkeypatch.setattr(llm, "config", SimpleNamespace(enabled=True, model="test", base_url="https://local.invalid", api_key="test"))
    monkeypatch.setattr(llm, "_last_request_started", None)
    monkeypatch.setattr(llm, "monotonic", lambda: now[0])
    monkeypatch.setattr(llm, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))

    def completion(**kwargs):
        assert kwargs["num_retries"] == 0
        starts.append(now[0])
        if len(starts) == 1:
            raise TimeoutError("test")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    monkeypatch.setattr(llm.litellm, "completion", completion)
    assert llm.llm_call("first", min_interval=3.1) == "ok"
    assert llm.llm_call("second", min_interval=3.1) == "ok"
    assert starts == pytest.approx([0, 3.1, 6.2])


def test_concurrent_requests_share_rate_limit(monkeypatch):
    now = [0.0]
    starts = []
    monkeypatch.setattr(llm, "config", SimpleNamespace(enabled=True, model="test", base_url="https://local.invalid", api_key="test"))
    monkeypatch.setattr(llm, "_last_request_started", None)
    monkeypatch.setattr(llm, "monotonic", lambda: now[0])
    monkeypatch.setattr(llm, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    monkeypatch.setattr(llm.litellm, "completion", lambda **kwargs: starts.append(now[0]) or SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]))
    with ThreadPoolExecutor(max_workers=8) as executor:
        assert list(executor.map(lambda _: llm.llm_call("test", min_interval=3.1), range(8))) == ["ok"] * 8
    assert starts == pytest.approx([3.1 * i for i in range(8)])


def test_empty_response_logs_public_raw_response(monkeypatch, capsys, tmp_path):
    response = llm.litellm.ModelResponse(choices=[{
        "index": 0, "finish_reason": "length",
        "message": {"role": "assistant", "content": None, "reasoning_content": "reasoning text"},
    }])
    response._hidden_params = {"api_key": "hidden-credential"}
    log_path = tmp_path / "cache" / "responses.jsonl"
    monkeypatch.setattr(llm, "RESPONSE_LOG", log_path)
    monkeypatch.setattr(llm, "config", SimpleNamespace(enabled=True, model="test", base_url="https://local.invalid", api_key="test"))
    monkeypatch.setattr(llm.litellm, "completion", lambda **kwargs: response)
    assert llm.llm_call("test", log_response=True) is None
    assert llm.llm_call("test again", log_response=True) is None
    warning = capsys.readouterr().err
    assert "finish_reason=length" in warning
    assert "reasoning text" not in warning
    assert "hidden-credential" not in warning
    output = log_path.read_text()
    assert "hidden-credential" not in output
    lines = output.splitlines()
    assert len(lines) == 2
    assert stat.S_IMODE(log_path.stat().st_mode) == 0o600
    raw = json.loads(lines[0])
    assert raw["choices"][0]["finish_reason"] == "length"
    assert raw["choices"][0]["message"]["reasoning_content"] == "reasoning text"


def test_concurrent_responses_are_logged_as_complete_json_lines(monkeypatch, tmp_path):
    log_path = tmp_path / "responses.jsonl"
    monkeypatch.setattr(llm, "RESPONSE_LOG", log_path)
    monkeypatch.setattr(llm, "config", SimpleNamespace(enabled=True, model="test", base_url="https://local.invalid", api_key="test"))
    response = SimpleNamespace(model_dump_json=lambda: json.dumps({"content": "x" * 10000}),
                               choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
    monkeypatch.setattr(llm.litellm, "completion", lambda **kwargs: response)
    with ThreadPoolExecutor(max_workers=8) as executor:
        assert list(executor.map(lambda _: llm.llm_call("test", log_response=True), range(32))) == ["ok"] * 32
    assert [json.loads(line) for line in log_path.read_text().splitlines()] == [{"content": "x" * 10000}] * 32


def test_response_log_failure_does_not_retry_or_print_response(monkeypatch, capsys, tmp_path):
    response = llm.litellm.ModelResponse(choices=[{
        "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "private text"},
    }])
    monkeypatch.setattr(llm, "RESPONSE_LOG", tmp_path)
    monkeypatch.setattr(llm, "config", SimpleNamespace(enabled=True, model="test", base_url="https://local.invalid", api_key="test"))
    calls = []
    monkeypatch.setattr(llm.litellm, "completion", lambda **kwargs: calls.append(1) or response)
    assert llm.llm_call("test", log_response=True) == "private text"
    error = capsys.readouterr().err
    assert "Could not write LLM response log" in error
    assert "private text" not in error
    assert calls == [1]


def test_preflight_uses_classification_settings_without_caching(monkeypatch):
    calls = []
    monkeypatch.setattr(classification, "llm_config", SimpleNamespace(model="test"))
    monkeypatch.setattr(classification, "llm_call", lambda prompt, **kwargs: calls.append((prompt, kwargs)) or "OK")
    classification.preflight()
    assert "thinking" not in calls[0][1]
    assert calls[0][1]["temperature"] == 0
    assert calls[0][1]["max_tokens"] == 100
    assert calls[0][1]["caching"] is False
    assert calls[0][1]["min_interval"] >= 3


def test_preflight_stops_on_empty_response(monkeypatch):
    monkeypatch.setattr(classification, "llm_config", SimpleNamespace(model="test"))
    monkeypatch.setattr(classification, "llm_call", lambda *args, **kwargs: None)
    with pytest.raises(SystemExit, match="LLM preflight failed"):
        classification.preflight()
