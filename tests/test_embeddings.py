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
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests
from git import Repo

from upstream_tracker import bm25, embeddings, main


def test_patch_representation_preserves_paths_actions_and_soc(tmp_path):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    path = tmp_path / "board-a.c"
    path.write_text("disable_usb();\n")
    repo.index.add(["board-a.c"])
    repo.index.commit("base")
    path.write_text("enable_usb();\n")
    repo.index.add(["board-a.c"])
    commit = repo.index.commit("change")
    text, truncated, supported = embeddings.patch_text(repo.git, commit.hexsha)
    assert "board-a.c" in text and "REMOVE disable_usb();" in text and "ADD enable_usb();" in text
    assert not truncated and supported
    path.write_text("x" * (embeddings.PATCH_LIMIT * 2))
    repo.index.add(["board-a.c"])
    large = repo.index.commit("large")
    text, truncated, supported = embeddings.patch_text(repo.git, large.hexsha)
    assert truncated and supported and text.endswith("[PATCH TRUNCATED]")
    assert len(text) <= embeddings.PATCH_LIMIT + len("\n[PATCH TRUNCATED]")


@pytest.mark.parametrize("allowed, expected", [
    ({0, 1, 2, 3, 4, 5}, 3),
    ({0, 1}, 1),
    ({1, 4, 5}, 2),
])
def test_local_threads_counts_allowed_physical_cores(monkeypatch, tmp_path, allowed, expected):
    monkeypatch.setattr(embeddings, "CPU_SYSFS", tmp_path)
    monkeypatch.setattr(embeddings.os, "sched_getaffinity", lambda _: allowed, raising=False)
    for cpu in allowed:
        topology = tmp_path / f"cpu{cpu}/topology"
        topology.mkdir(parents=True)
        first = cpu - cpu % 2
        (topology / "thread_siblings_list").write_text(f"{first}-{first + 1}\n")
    assert embeddings.local_threads() == expected


@pytest.mark.parametrize("total, expected", [(2, None), (8, 2), (None, 2)])
def test_local_threads_falls_back_when_topology_is_unavailable(monkeypatch, tmp_path, total, expected):
    monkeypatch.setattr(embeddings, "CPU_SYSFS", tmp_path)
    monkeypatch.setattr(embeddings.os, "cpu_count", lambda: total)
    monkeypatch.setattr(embeddings.os, "sched_getaffinity", lambda _: {0, 3}, raising=False)
    assert embeddings.local_threads() == expected


def test_local_threads_delegates_to_onnx_when_affinity_is_unavailable(monkeypatch):
    monkeypatch.delattr(embeddings.os, "sched_getaffinity", raising=False)
    assert embeddings.local_threads() is None


def test_local_uses_default_or_explicit_model_without_downloading(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL_PATH", raising=False)
    default = tmp_path / "default-model"
    monkeypatch.setattr(embeddings, "DEFAULT_MODEL_PATH", default)
    assert embeddings.local_model(SimpleNamespace()) is None
    with pytest.raises(ValueError, match="Local ONNX model not found"):
        embeddings.local_model(SimpleNamespace(EMBEDDING_MODEL_PATH=str(default)))

    def model_dir(path):
        model = path / embeddings.MODEL_FILE
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"test")
    model_dir(default)
    monkeypatch.setitem(sys.modules, "fastembed", None)
    assert embeddings.local_model(SimpleNamespace()) is None

    seen = []
    class FakeModel:
        def __init__(self, **kwargs):
            seen.append(kwargs)
        def embed(self, texts, batch_size):
            assert batch_size == 1
            return [[1.0, 0.0] for _ in texts]
    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=FakeModel))
    assert list(embeddings.local_model(SimpleNamespace()).embed(["code"], batch_size=1)) == [[1.0, 0.0]]
    assert seen[-1] == {
        "model_name": embeddings.MODEL,
        "specific_model_path": str(default),
        "local_files_only": True,
        "threads": embeddings.local_threads(),
        "providers": ["CPUExecutionProvider"],
    }

    explicit = tmp_path / "explicit-model"
    model_dir(explicit)
    assert list(embeddings.local_model(SimpleNamespace(EMBEDDING_MODEL_PATH=str(explicit))).embed(["code"], batch_size=1)) == [[1.0, 0.0]]
    assert seen[-1] == {
        "model_name": embeddings.MODEL,
        "specific_model_path": str(explicit),
        "local_files_only": True,
        "threads": embeddings.local_threads(),
        "providers": ["CPUExecutionProvider"],
    }


def test_provisioning_model_changes_checkpoint_settings(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL_PATH", raising=False)
    config = SimpleNamespace(EMBEDDING_MODEL_PATH=tmp_path)
    before = embeddings.checkpoint_settings(config)
    model = tmp_path / embeddings.MODEL_FILE
    model.parent.mkdir()
    model.write_bytes(b"graph")
    assert embeddings.checkpoint_settings(config) != before


def test_remote_consent_endpoint_and_reordered_response(monkeypatch):
    config = SimpleNamespace(EMBEDDING_API_URL="https://model.example/v1/embeddings", EMBEDDING_MODEL="code", EMBEDDING_API_KEY="secret")
    calls = []
    def post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(status_code=200, json=lambda: {"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]})
    monkeypatch.setattr(embeddings.requests, "post", post)
    with pytest.raises(ValueError, match="requires"):
        embeddings.remote_vectors(["private"], config, False)
    assert not calls
    assert embeddings.remote_vectors(["query", "candidate"], config, True) == [[1, 0], [0, 1]]
    assert calls[0][1]["allow_redirects"] is False and calls[0][1]["timeout"] == 30
    assert calls[0][1]["json"] == {"model": "code", "input": ["query", "candidate"], "encoding_format": "float"}
    config.EMBEDDING_API_URL = "http://not-loopback.example/v1/embeddings"
    with pytest.raises(ValueError, match="HTTPS"):
        embeddings.remote_vectors(["code"], config, True)
    assert len(calls) == 1


@pytest.mark.parametrize("data", [[], [{"index": 0, "embedding": [1]}, {"index": 0, "embedding": [1]}], [{"index": 2, "embedding": [1]}, {"index": 0, "embedding": [1]}]])
def test_remote_rejects_invalid_response_indexes(monkeypatch, data):
    calls, sleeps = [], []
    def post(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(status_code=200, json=lambda: {"data": data})
    monkeypatch.setattr(embeddings.requests, "post", post)
    monkeypatch.setattr(embeddings.time, "sleep", sleeps.append)
    config = SimpleNamespace(EMBEDDING_API_URL="http://127.0.0.1:8000/v1/embeddings", EMBEDDING_MODEL="code")
    with pytest.raises(ValueError):
        embeddings.remote_vectors(["a", "b"], config, True)
    assert len(calls) == 1 and sleeps == []


@pytest.mark.parametrize("error_type", [requests.ConnectionError, requests.Timeout])
def test_remote_error_does_not_expose_secrets(monkeypatch, error_type):
    calls, sleeps = [], []
    def fail(*args, **kwargs):
        calls.append(args)
        raise error_type("secret-token private-patch")
    monkeypatch.setattr(embeddings.requests, "post", fail)
    monkeypatch.setattr(embeddings.time, "sleep", sleeps.append)
    config = SimpleNamespace(EMBEDDING_API_URL="https://model.example/v1/embeddings", EMBEDDING_MODEL="code")
    with pytest.raises(RuntimeError) as error:
        embeddings.remote_vectors(["private-patch"], config, True)
    assert str(error.value) == "Embedding endpoint request failed"
    assert "secret-token" not in str(error.value) and "private-patch" not in str(error.value)
    assert len(calls) == 4 and sleeps == [1, 2, 4]


def test_remote_retries_404_then_succeeds(monkeypatch):
    calls, sleeps = [], []
    responses = [
        SimpleNamespace(status_code=404),
        SimpleNamespace(status_code=200, json=lambda: {"data": [{"index": 0, "embedding": [1, 0]}]}),
    ]
    def post(*args, **kwargs):
        calls.append(args)
        return responses.pop(0)
    monkeypatch.setattr(embeddings.requests, "post", post)
    monkeypatch.setattr(embeddings.time, "sleep", sleeps.append)
    config = SimpleNamespace(EMBEDDING_API_URL="https://model.example/v1/embeddings", EMBEDDING_MODEL="code")

    assert embeddings.remote_vectors(["query"], config, True) == [[1, 0]]
    assert len(calls) == 2 and sleeps == [1]


@pytest.mark.parametrize("status", [404, 408, 429, 500, 503, 599])
def test_remote_exhausts_retries_for_transient_http_status(monkeypatch, status):
    calls, sleeps = [], []
    def post(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(status_code=status)
    monkeypatch.setattr(embeddings.requests, "post", post)
    monkeypatch.setattr(embeddings.time, "sleep", sleeps.append)
    config = SimpleNamespace(EMBEDDING_API_URL="https://model.example/v1/embeddings", EMBEDDING_MODEL="code")

    with pytest.raises(RuntimeError) as error:
        embeddings.remote_vectors(["query"], config, True)

    assert str(error.value) == f"Embedding endpoint returned HTTP {status}"
    assert len(calls) == 4 and sleeps == [1, 2, 4]


def test_remote_does_not_retry_non_transient_http_status(monkeypatch):
    calls, sleeps = [], []
    def post(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(status_code=400)
    monkeypatch.setattr(embeddings.requests, "post", post)
    monkeypatch.setattr(embeddings.time, "sleep", sleeps.append)
    config = SimpleNamespace(EMBEDDING_API_URL="https://model.example/v1/embeddings", EMBEDDING_MODEL="code")

    with pytest.raises(RuntimeError) as error:
        embeddings.remote_vectors(["query"], config, True)

    assert str(error.value) == "Embedding endpoint returned HTTP 400"
    assert len(calls) == 1 and sleeps == []


@pytest.mark.parametrize("error_type", [requests.ConnectionError, requests.Timeout])
def test_remote_recovers_from_transient_request_error(monkeypatch, error_type):
    calls, sleeps = [], []
    def post(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise error_type("temporary failure")
        return SimpleNamespace(status_code=200, json=lambda: {"data": [{"index": 0, "embedding": [1, 0]}]})
    monkeypatch.setattr(embeddings.requests, "post", post)
    monkeypatch.setattr(embeddings.time, "sleep", sleeps.append)
    config = SimpleNamespace(EMBEDDING_API_URL="https://model.example/v1/embeddings", EMBEDDING_MODEL="code")

    assert embeddings.remote_vectors(["query"], config, True) == [[1, 0]]
    assert len(calls) == 2 and sleeps == [1]


@pytest.mark.parametrize("vectors", [[], [[0, 0]], [[float("nan"), 1]], [[1], [1, 2]], [["1", "2"]], [[True, 1]]])
def test_invalid_vectors_fail_visibly(vectors):
    with pytest.raises(ValueError):
        embeddings.cosine_scores(vectors, 2 if len(vectors) == 2 else 1)


def test_local_patch_chunks_are_utf8_safe_and_preserve_long_lines():
    text = "λ" * 1023 + "🧪" + "x" * 4000
    seen = []

    class Model:
        def embed(self, chunks, batch_size):
            assert batch_size == 1
            seen.extend(chunks)
            return [[1.0, 0.0] for _ in chunks]

    result = embeddings._local_patch_vector(Model(), text)
    assert "\n" not in text
    assert "".join(seen) == text
    assert all(0 < len(chunk.encode("utf-8")) <= embeddings.LOCAL_CHUNK_BYTES for chunk in seen)
    assert result == [1.0, 0.0]


def test_local_patch_vector_uses_byte_weighted_mean():
    text = "a" * embeddings.LOCAL_CHUNK_BYTES + "é"
    seen = []

    class Model:
        def embed(self, chunks, batch_size):
            assert batch_size == 1
            seen.extend(chunks)
            return [[1.0, 0.0], [0.0, 1.0]]

    result = embeddings._local_patch_vector(Model(), text)
    assert [len(chunk.encode("utf-8")) for chunk in seen] == [2048, 2]
    assert result == pytest.approx([2048 / 2050, 2 / 2050])


def test_local_patch_vector_keeps_single_chunk_vector_unchanged():
    vector = [1.0, 2.0]

    class Model:
        def embed(self, chunks, batch_size):
            assert batch_size == 1
            assert chunks == ["short"]
            return iter([vector])

    assert embeddings._local_patch_vector(Model(), "short") is vector


@pytest.mark.parametrize(
    ("vectors", "error"),
    [
        ([[1.0, 0.0]], "unexpected vector count"),
        ([[1.0, 0.0], [0.0, 0.0]], "invalid norm"),
    ],
)
def test_local_patch_vector_rejects_missing_or_invalid_chunk_vectors(vectors, error):
    class Model:
        def embed(self, chunks, batch_size):
            assert batch_size == 1
            assert len(chunks) == 2
            return vectors

    with pytest.raises(ValueError, match=error):
        embeddings._local_patch_vector(Model(), "x" * (embeddings.LOCAL_CHUNK_BYTES + 1))


def test_rerank_advisory_only_and_deduplicates(monkeypatch):
    first, second, query = "a" * 40, "b" * 40, "c" * 40
    candidates = [{"sha": first, "headline": "disable board-a", "score": 3}, {"sha": second, "headline": "enable board-b", "score": 2}]
    df = pd.DataFrame([{"sha": query, "status": "+", "advisory_bm25_candidates": json.dumps(candidates)}] * 2)
    monkeypatch.setattr(embeddings, "load_local_config", lambda: None)
    monkeypatch.setattr(embeddings.requests, "post", lambda *a, **kw: pytest.fail("local mode must not use network"))
    seen = []
    monkeypatch.setattr(embeddings, "patch_text", lambda git, sha: (seen.append(sha) or sha, sha == second, True))
    calls = []
    def vectors(texts, config):
        calls.append(texts)
        mapping = {query: [1., 0.], first: [0., 1.], second: [1., 0.]}
        return [mapping[text] for text in texts]
    def embed(texts, batch_size):
        assert batch_size == 1
        return vectors(texts, None)
    monkeypatch.setattr(embeddings, "local_model", lambda config: SimpleNamespace(embed=embed))
    result = embeddings.add_reranking(df, None, "local", False)
    ranked = json.loads(result.loc[0, "advisory_embedding_candidates"])
    assert ranked[0]["sha"] == second and ranked[0]["patch_tracker_truncated"]
    assert ranked[0]["query_tracker_truncated"] is False
    assert ranked[0]["backend_truncation"] == "unknown" and ranked[0]["status"] == "scored"
    assert json.loads(result.loc[0, "advisory_bm25_candidates"]) == candidates
    assert result["status"].tolist() == ["+", "+"]
    assert len(calls) == 3 and all(len(texts) == 1 for texts in calls)
    assert len(seen) == 3


def test_empty_candidates_skip_both_backends_and_config(monkeypatch):
    df = pd.DataFrame([{"sha": "a", "status": "+", "advisory_bm25_candidates": "[]"}])
    def forbidden(*args, **kwargs):
        raise AssertionError("no backend should initialize")
    monkeypatch.setattr(embeddings, "load_local_config", forbidden)
    monkeypatch.setattr(embeddings.requests, "post", forbidden)
    result = embeddings.add_reranking(df, None, "remote", False)
    assert result.loc[0, "advisory_embedding_candidates"] == ""


def test_rerank_column_survives_workbook_merge(tmp_path):
    old, new, output = [tmp_path / f"{name}.xlsx" for name in ("old", "new", "out")]
    pd.DataFrame([{"sha": "a", "headline": "fix", "status": "Reviewed"}]).to_excel(old, index=False)
    pd.DataFrame([{"sha": "a", "headline": "fix", "status": "", "advisory_embedding_candidates": '[{"cosine":0.9}]'}]).to_excel(new, index=False)
    main(["merge-reports", str(old), str(new), "--output", str(output)])
    row = pd.read_excel(output).iloc[0]
    assert row["status"] == "Reviewed" and json.loads(row["advisory_embedding_candidates"])[0]["cosine"] == 0.9


def test_remote_consent_is_checked_before_patch_or_network(monkeypatch):
    candidate = {"sha": "a" * 40, "headline": "x", "score": 2}
    df = pd.DataFrame([{"sha": "b" * 40, "status": "+", "advisory_bm25_candidates": json.dumps([candidate]), "advisory_embedding_candidates": "previous"}])
    def forbidden(*args, **kwargs):
        raise AssertionError("patch or network must not be accessed")
    monkeypatch.setattr(embeddings, "patch_text", forbidden)
    monkeypatch.setattr(embeddings.requests, "post", forbidden)
    with pytest.raises(ValueError, match="requires"):
        embeddings.add_reranking(df, None, "remote", False)
    assert json.loads(df.loc[0, "advisory_bm25_candidates"]) == [candidate]
    assert df.loc[0, "advisory_embedding_candidates"] == "previous"


def test_cli_defaults_to_local_embedding_in_real_repository(tmp_path):
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    repo = Repo.init(repo_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    path = repo_path / "board-a.c"
    path.write_text("before();\nleak();\nafter();\n")
    repo.index.add(["board-a.c"])
    base = repo.index.commit("base")
    repo.git.checkout("-b", "upstream", base.hexsha)
    path.write_text("before();\nrelease();\nafter();\n")
    repo.index.add(["board-a.c"])
    upstream = repo.index.commit("fix dma descriptor leak")
    repo.git.checkout("-b", "fork", base.hexsha)
    path.write_text("before();\nrelease();\nafter();\nlocal_log();\n")
    repo.index.add(["board-a.c"])
    downstream = repo.index.commit("fix rx ring dma ownership")
    project = Path(__file__).resolve().parents[1]
    app = tmp_path / "app"
    app.mkdir()
    shutil.copytree(project / "upstream_tracker", app / "upstream_tracker", ignore=shutil.ignore_patterns("__pycache__"))
    model_path = tmp_path / "model"
    (model_path / "onnx").mkdir(parents=True)
    (model_path / "onnx/model.onnx").write_bytes(b"stub")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "ANTHROPIC_", "LORE_", "INTERNAL_LORE_", "EMBEDDING_"))}
    (app / "config.py").write_text(f"EMBEDDING_MODEL_PATH = {str(model_path)!r}\n")
    env.update(PYTHONPATH=str(app), PYTHONDONTWRITEBYTECODE="1", LITELLM_LOCAL_MODEL_COST_MAP="True")
    code = """
import sys, types
class Stub:
    def __init__(self, **kwargs):
        assert kwargs['local_files_only'] is True
        assert kwargs['providers'] == ['CPUExecutionProvider']
    def embed(self, texts, batch_size):
        assert batch_size == 1
        return [[1.0, 0.0] for _ in texts]
sys.modules['fastembed'] = types.SimpleNamespace(TextEmbedding=Stub)
from upstream_tracker import cli, main, matching
matching.cpu_count = lambda: 1
main(["track", "upstream", "fork"])
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=repo_path, env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    output = pd.read_excel(repo_path / "output.xlsx").set_index("sha")
    assert output.loc[downstream.hexsha, "status"] == "Not Upstreamed"
    lexical = json.loads(output.loc[downstream.hexsha, "advisory_bm25_candidates"])
    ranked = json.loads(output.loc[downstream.hexsha, "advisory_embedding_candidates"])
    assert lexical[0]["sha"] == ranked[0]["sha"] == upstream.hexsha
    assert ranked[0]["cosine"] == 1.0
    assert "Reranking patch candidates" in result.stderr


def test_remote_reranking_uses_bounded_batch_and_preserves_bm25(monkeypatch):
    query, candidate = "a" * 40, "b" * 40
    original = [{"sha": candidate, "headline": "fix board-a", "score": 2.0}]
    df = pd.DataFrame([{"sha": query, "status": "+", "advisory_bm25_candidates": json.dumps(original)}])
    config = SimpleNamespace(EMBEDDING_API_URL="https://example.invalid/v1/embeddings", EMBEDDING_MODEL="code")
    monkeypatch.setattr(embeddings, "load_local_config", lambda: config)
    monkeypatch.setattr(embeddings, "patch_text", lambda git, sha: ("ADD " + sha, False, True))
    calls = []
    def post(url, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status_code=200, json=lambda: {"data": [{"index": 1, "embedding": [1, 0]}, {"index": 0, "embedding": [1, 0]}]})
    monkeypatch.setattr(embeddings.requests, "post", post)
    result = embeddings.add_reranking(df, None, "remote", True)
    assert calls[0]["json"]["input"] == ["ADD " + query, "ADD " + candidate]
    assert json.loads(result.loc[0, "advisory_bm25_candidates"]) == original
    assert json.loads(result.loc[0, "advisory_embedding_candidates"])[0]["cosine"] == 1.0
    assert result.loc[0, "status"] == "+"


def test_real_bm25_scores_only_the_selected_text_patch(tmp_path, monkeypatch):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    path = tmp_path / "driver.c"
    path.write_text("before();\nleak();\nafter();\n")
    repo.index.add(["driver.c"])
    base = repo.index.commit("base")
    repo.git.checkout("-b", "upstream", base.hexsha)
    path.write_text("before();\nrelease();\nafter();\n")
    repo.index.add(["driver.c"])
    valid = repo.index.commit("net: fix dma ownership")
    repo.index.commit("net: fix dma ownership metadata")
    repo.git.checkout("-b", "fork", base.hexsha)
    path.write_text("before();\nrelease();\nafter();\nlocal_log();\n")
    repo.index.add(["driver.c"])
    query = repo.index.commit("net: fix dma descriptor ownership")
    df = pd.DataFrame([{"sha": query.hexsha, "headline": query.summary, "status": "+"}])
    df = bm25.add_candidates(df, repo.git, "fork", "upstream")
    original = json.loads(df.loc[0, "advisory_bm25_candidates"])
    assert [c["sha"] for c in original] == [valid.hexsha]
    calls = []
    monkeypatch.setattr(embeddings, "load_local_config", lambda: None)
    def embed(texts, batch_size):
        assert batch_size == 1
        calls.append(texts)
        return [[1., 0.] for _ in texts]
    monkeypatch.setattr(embeddings, "local_model", lambda _: SimpleNamespace(embed=embed))
    result = embeddings.add_reranking(df, repo.git, "local", False)
    assert json.loads(result.loc[0, "advisory_bm25_candidates"]) == original
    assert result.loc[0, "status"] == "+"
    ranked = json.loads(result.loc[0, "advisory_embedding_candidates"])
    assert [(c["sha"], c["status"]) for c in ranked] == [(valid.hexsha, "scored")]
    assert ranked[0]["cosine"] == 1
    assert all(c["backend_truncation"] == "unknown" for c in ranked)
    assert len(calls) == 2 and all(len(texts) == 1 for texts in calls)


def test_real_empty_query_does_not_initialize_model_or_network(tmp_path, monkeypatch):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    path = tmp_path / "driver.c"
    path.write_text("int dma;\n")
    repo.index.add(["driver.c"])
    valid = repo.index.commit("net: fix dma ownership")
    empty = repo.index.commit("net: fix dma ownership metadata")
    original = [{"sha": valid.hexsha, "headline": valid.summary, "score": 3}]
    df = pd.DataFrame([{"sha": empty.hexsha, "status": "+", "advisory_bm25_candidates": json.dumps(original)}])
    def forbidden(*args, **kwargs):
        raise AssertionError("no model, config, or network should be used")
    monkeypatch.setattr(embeddings, "load_local_config", forbidden)
    monkeypatch.setattr(embeddings, "local_model", forbidden)
    monkeypatch.setattr(embeddings.requests, "post", forbidden)
    for backend in ("local", "remote"):
        result = embeddings.add_reranking(df.copy(), repo.git, backend, True)
        item = json.loads(result.loc[0, "advisory_embedding_candidates"])[0]
        assert item["status"] == "unsupported_query" and item["cosine"] is None
        assert item["backend_truncation"] == "unknown"
        assert json.loads(result.loc[0, "advisory_bm25_candidates"]) == original
        assert result.loc[0, "status"] == "+"


def test_binary_mode_only_and_first_parent_merge_patches(tmp_path):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.invalid")
    binary = tmp_path / "binary.dat"
    binary.write_bytes(b"\x00old")
    repo.index.add(["binary.dat"])
    base = repo.index.commit("base")
    binary.write_bytes(b"\x00new")
    repo.index.add(["binary.dat"])
    binary_commit = repo.index.commit("binary update")
    assert not embeddings.patch_text(repo.git, binary_commit.hexsha)[2]
    binary.chmod(0o755)
    repo.index.add(["binary.dat"])
    mode_commit = repo.index.commit("mode only")
    assert not embeddings.patch_text(repo.git, mode_commit.hexsha)[2]
    repo.git.checkout("-b", "side", base.hexsha)
    source = tmp_path / "board-a.c"
    source.write_text("enable();\n")
    repo.index.add(["board-a.c"])
    repo.index.commit("add source")
    repo.git.checkout(mode_commit.hexsha, b="main")
    repo.git.merge("--no-ff", "side", "-m", "merge side")
    text, _, supported = embeddings.patch_text(repo.git, repo.head.commit.hexsha)
    assert supported and "ADD enable();" in text and "board-a.c" in text
    assert "@@@" not in text


def test_backend_vector_failure_preserves_existing_results(monkeypatch):
    query, candidate = "a" * 40, "b" * 40
    original = [{"sha": candidate, "headline": "fix", "score": 1}]
    df = pd.DataFrame([{"sha": query, "status": "+", "advisory_bm25_candidates": json.dumps(original), "advisory_embedding_candidates": "previous"}])
    monkeypatch.setattr(embeddings, "patch_text", lambda git, sha: ("ADD code", False, True))
    monkeypatch.setattr(embeddings, "load_local_config", lambda: None)
    def invalid_vectors(texts, batch_size):
        assert batch_size == 1
        return [[0., 0.] for _ in texts]
    monkeypatch.setattr(embeddings, "local_model", lambda _: SimpleNamespace(embed=invalid_vectors))
    with pytest.raises(ValueError, match="norm"):
        embeddings.add_reranking(df, None, "local", False)
    assert df.loc[0, "advisory_embedding_candidates"] == "previous"
    assert json.loads(df.loc[0, "advisory_bm25_candidates"]) == original
    assert df.loc[0, "status"] == "+"
