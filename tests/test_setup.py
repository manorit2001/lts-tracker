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

import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from upstream_tracker import setup


def _system_root(monkeypatch, tmp_path):
    root = tmp_path / "tracker root"
    root.mkdir()
    monkeypatch.setattr(setup, "ROOT", root)
    monkeypatch.setattr(setup.shutil, "which", lambda _: None)
    monkeypatch.setattr(setup, "DEFAULT_MODEL_PATH", root / ".upstream-tracker-cache" / "models" / "jina-embeddings-v2-base-code" / setup.MODEL_REVISION)
    monkeypatch.setattr(setup.sys, "prefix", "/system-python")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system-python")
    monkeypatch.setattr(setup.sys, "executable", "/usr/bin/python3")
    return root


def _fake_python(path):
    env_dir = path.parent.parent
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "pyvenv.cfg").write_text("home = /usr/bin")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("fake interpreter")
    path.chmod(0o755)
    return path


def _write_model_files(path, *, quantized=False):
    for name in setup.MODEL_FILES:
        if name != Path(setup.MODEL_FILE):
            target = path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("{}")
    model = path / (setup.QUANTIZED_MODEL_FILE if quantized else setup.MODEL_FILE)
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"quantized graph")


def test_setup_dispatch_is_stdlib_only_before_setup(tmp_path):
    source = Path(__file__).resolve().parents[1]
    app = tmp_path / "app"
    package = app / "upstream_tracker"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text((source / "upstream_tracker/__init__.py").read_text())
    (package / "__main__.py").write_text((source / "upstream_tracker/__main__.py").read_text())
    stub = chr(10).join((
        "import socket, sys",
        "def block(*args, **kwargs):",
        "    raise AssertionError('setup dispatch attempted network access')",
        "socket.socket.connect = block",
        "socket.create_connection = block",
        "def main(argv=None):",
        "    assert argv == []",
        "    assert not any(name in sys.modules for name in ('pandas', 'git', 'requests', 'litellm', 'fastembed'))",
        "    print('setup-stub-called')",
        "    return 0",
    )) + chr(10)
    (package / "setup.py").write_text(stub)
    (app / "upstream-tracker.py").write_text((source / "upstream-tracker.py").read_text())
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    for args in ((str(app / "upstream-tracker.py"), "setup"), ("-m", "upstream_tracker", "setup")):
        result = subprocess.run([sys.executable, "-S", *args], cwd=app, env=env, text=True, capture_output=True, check=True)
        assert "setup-stub-called" in result.stdout


def test_setup_module_imports_without_third_party_packages(tmp_path):
    root = Path(__file__).resolve().parents[1]
    code = "import sys; sys.path.insert(0, sys.argv[1]); import upstream_tracker.setup; assert not any(n in sys.modules for n in ('pandas','git','requests','litellm','fastembed'))"
    subprocess.run([sys.executable, "-S", "-c", code, str(root)], check=True)


@pytest.mark.parametrize("args", [("upstream-tracker.py", "--help"), ("-m", "upstream_tracker", "--help")])
def test_help_lists_commands_without_dependencies(args, tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if not key.startswith(("LLM_", "ANTHROPIC_", "OPENAI_", "GOOGLE_", "GEMINI_", "AZURE_", "HUGGINGFACE", "HF_"))}
    env.update(HOME=str(tmp_path / "home"), XDG_CACHE_HOME=str(tmp_path / "cache"), PYTHONDONTWRITEBYTECODE="1", LITELLM_LOCAL_MODEL_COST_MAP="True")
    result = subprocess.run([sys.executable, "-S", *args], cwd=root, env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "{setup,track,merge-reports,series-report}" in result.stdout


@pytest.mark.parametrize("approval", ["y", "YES", " yes "])
def test_setup_installs_then_downloads_quantized_graph_and_renames(tmp_path, monkeypatch, capsys, approval):
    root = _system_root(monkeypatch, tmp_path)
    built = []
    class Builder:
        def __init__(self, *, with_pip):
            assert with_pip
        def create(self, path):
            built.append(path)
            _fake_python(path / "bin/python")
    monkeypatch.setattr(setup.venv, "EnvBuilder", Builder)
    monkeypatch.setattr(setup.shutil, "which", lambda command: f"/tools/{command}")
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or approval)
    monkeypatch.setenv("LLM_API_KEY", "test-secret")
    calls = []
    def run(command, *, cwd, env, check):
        calls.append((command, cwd, env, check))
        assert check is True and cwd == root
        if command[0] == "/tools/npm":
            prefix = root / ".upstream-tracker-cache/lore-mcp" / setup.LORE_MCP_REVISION
            assert command == [
                "/tools/npm", "install", "--prefix", str(prefix), "--no-audit", "--no-fund",
                "--allow-git=all",
                f"github:manorit2001/lore-mcp#{setup.LORE_MCP_REVISION}",
            ]
            assert "LLM_API_KEY" not in env
            cli = prefix / "node_modules/lore-mcp/dist/cli.js"
            cli.parent.mkdir(parents=True)
            cli.touch()
            return
        assert env["PIP_CACHE_DIR"] == str(root / ".upstream-tracker-cache/pip")
        if len(calls) == 2:
            assert command == [str(root / ".venv/bin/python"), "-c", setup.DOWNLOAD_CODE, setup.MODEL, setup.MODEL_REVISION, str(setup.DEFAULT_MODEL_PATH), str(root / ".upstream-tracker-cache/huggingface")]
            assert 'allow_patterns=["*.json", "onnx/model_quantized.onnx"]' in command[2]
            assert '"onnx/model.onnx"' not in command[2]
            assert env["HF_HOME"] == str(root / ".upstream-tracker-cache/huggingface")
            assert not (setup.DEFAULT_MODEL_PATH / setup.MODEL_FILE).exists()
            _write_model_files(setup.DEFAULT_MODEL_PATH, quantized=True)
    monkeypatch.setattr(setup.subprocess, "run", run)

    assert setup.main([]) == 0
    assert built == [root / ".venv"]
    assert len(calls) == 3
    assert setup.lore_command() == ["/tools/node", str(setup._lore_cli_path())]
    assert setup._provision_lore() and len(calls) == 3
    assert len(prompts) == 1 and setup.LORE_MCP_REVISION in prompts[0]
    assert calls[0][0] == [str(root / ".venv/bin/python"), "-m", "pip", "install", "--require-virtualenv", "-r", str(root / "requirements.txt"), "-r", str(root / "requirements-embeddings.txt")]
    assert (setup.DEFAULT_MODEL_PATH / setup.MODEL_FILE).read_bytes() == b"quantized graph"
    assert not (setup.DEFAULT_MODEL_PATH / setup.QUANTIZED_MODEL_FILE).exists()
    assert setup._model_ready()
    output = capsys.readouterr().out
    command = shlex.join([
        str((root / ".venv/bin/python").absolute()),
        str((root / "upstream-tracker.py").absolute()),
        "track",
        "upstream-branch",
        "forked-branch",
    ])
    assert command.startswith("'") and "upstream-tracker.py'" in command
    assert f"Setup complete. Run with:\n  {command}" in output


@pytest.mark.parametrize("approval", ["", "n", "no", "unexpected"])
def test_lore_install_requires_approval(tmp_path, monkeypatch, capsys, approval):
    _system_root(monkeypatch, tmp_path)
    monkeypatch.setattr(setup.shutil, "which", lambda command: f"/tools/{command}")
    monkeypatch.setattr("builtins.input", lambda _: approval)
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: pytest.fail("npm ran without approval"))

    assert setup._provision_lore() is False
    assert "not approved" in capsys.readouterr().err


@pytest.mark.parametrize("error", [EOFError, OSError])
def test_lore_install_skipped_without_interactive_input(tmp_path, monkeypatch, capsys, error):
    _system_root(monkeypatch, tmp_path)
    monkeypatch.setattr(setup.shutil, "which", lambda command: f"/tools/{command}")
    def unavailable(prompt):
        raise error("interactive input unavailable")
    monkeypatch.setattr("builtins.input", unavailable)
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: pytest.fail("npm ran without approval"))

    assert setup._provision_lore() is False
    assert "not approved" in capsys.readouterr().err


def test_complete_install_is_reused_and_config_is_untouched(tmp_path, monkeypatch, capsys):
    root = _system_root(monkeypatch, tmp_path)
    interpreter = _fake_python(root / ".venv/bin/python")
    _write_model_files(setup.DEFAULT_MODEL_PATH)
    config = root / "config.py"
    config.write_text("raise AssertionError('private config must not be loaded')" + chr(10))
    original = config.read_bytes()
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))

    assert setup.main([]) == 0
    assert len(calls) == 1
    assert calls[0][0][0] == str(interpreter)
    assert "already provisioned" in capsys.readouterr().out
    assert config.read_bytes() == original
    assert (setup.DEFAULT_MODEL_PATH / setup.MODEL_FILE).read_bytes() == b"quantized graph"


def test_active_venv_is_used_without_creating_project_venv(tmp_path, monkeypatch, capsys):
    root = tmp_path / "tracker"
    root.mkdir()
    monkeypatch.setattr(setup, "ROOT", root)
    monkeypatch.setattr(setup.shutil, "which", lambda _: None)
    monkeypatch.setattr(setup, "DEFAULT_MODEL_PATH", root / ".upstream-tracker-cache/models/jina-embeddings-v2-base-code" / setup.MODEL_REVISION)
    _write_model_files(setup.DEFAULT_MODEL_PATH)
    monkeypatch.setattr(setup.sys, "prefix", "/active/venv")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", "/active/venv/bin/python")
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda command, **kwargs: calls.append(command))

    assert setup.main([]) == 0
    assert calls == [["/active/venv/bin/python", "-m", "pip", "install", "--require-virtualenv", "-r", str(root / "requirements.txt"), "-r", str(root / "requirements-embeddings.txt")]]
    assert not (root / ".venv").exists()
    assert "Lore setup skipped: install Node.js" in capsys.readouterr().err


def test_venv_is_detected_under_system_flag(tmp_path, monkeypatch):
    root = _system_root(monkeypatch, tmp_path)
    interpreter = _fake_python(tmp_path / "active/bin/python")
    monkeypatch.setattr(setup.sys, "prefix", "/system")
    monkeypatch.setattr(setup.sys, "base_prefix", "/system")
    monkeypatch.setattr(setup.sys, "executable", str(interpreter))

    assert setup._venv_python() == interpreter
    assert not (root / ".venv").exists()


def test_empty_model_files_are_not_ready(tmp_path, monkeypatch):
    _system_root(monkeypatch, tmp_path)
    _write_model_files(setup.DEFAULT_MODEL_PATH)
    (setup.DEFAULT_MODEL_PATH / "tokenizer.json").write_bytes(b"")

    assert not setup._model_ready()


def test_malformed_project_venv_is_not_replaced(tmp_path, monkeypatch, capsys):
    root = _system_root(monkeypatch, tmp_path)
    marker = root / ".venv/keep"
    marker.parent.mkdir()
    marker.write_text("preserve")
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: calls.append(a))

    assert setup.main([]) == 1
    assert marker.read_text() == "preserve"
    assert not calls
    assert "refusing to replace" in capsys.readouterr().err


def test_missing_venv_support_is_actionable(tmp_path, monkeypatch, capsys):
    root = _system_root(monkeypatch, tmp_path)
    class BrokenBuilder:
        def __init__(self, **kwargs): pass
        def create(self, path): raise subprocess.CalledProcessError(1, "ensurepip")
    monkeypatch.setattr(setup.venv, "EnvBuilder", BrokenBuilder)
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: calls.append(a))

    assert setup.main([]) == 1
    assert not calls
    assert "python3-venv" in capsys.readouterr().err


def test_install_failure_stops_before_download_or_ready_message(tmp_path, monkeypatch, capsys):
    root = _system_root(monkeypatch, tmp_path)
    _fake_python(root / ".venv/bin/python")
    def fail(*args, **kwargs): raise subprocess.CalledProcessError(7, args[0])
    monkeypatch.setattr(setup.subprocess, "run", fail)

    assert setup.main([]) == 1
    output = capsys.readouterr()
    assert "installing dependencies" in output.err
    assert "Setup complete" not in output.out
    assert not setup.DEFAULT_MODEL_PATH.exists()


def test_partial_download_fails_without_marker_and_retries(tmp_path, monkeypatch, capsys):
    root = _system_root(monkeypatch, tmp_path)
    _fake_python(root / ".venv/bin/python")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[1:3] != ["-c", setup.DOWNLOAD_CODE]:
            return
        assert not (setup.DEFAULT_MODEL_PATH / setup.MODEL_FILE).exists()
        if len([call for call in calls if "-c" in call]) == 1:
            partial = setup.DEFAULT_MODEL_PATH / "tokenizer.json"
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text("{}")
            quant = setup.DEFAULT_MODEL_PATH / setup.QUANTIZED_MODEL_FILE
            quant.parent.mkdir(parents=True, exist_ok=True)
            quant.write_bytes(b"partial quantized graph")
            raise subprocess.CalledProcessError(2, command)
        _write_model_files(setup.DEFAULT_MODEL_PATH, quantized=True)
    monkeypatch.setattr(setup.subprocess, "run", run)

    assert setup.main([]) == 1
    first = capsys.readouterr()
    assert "Model download failed" in first.err and "Setup complete" not in first.out
    assert not (setup.DEFAULT_MODEL_PATH / setup.MODEL_FILE).exists()
    assert (setup.DEFAULT_MODEL_PATH / "tokenizer.json").exists()

    assert setup.main([]) == 0
    second = capsys.readouterr()
    assert "Setup complete" in second.out
    assert len([call for call in calls if "-c" in call]) == 2
    assert (setup.DEFAULT_MODEL_PATH / setup.MODEL_FILE).read_bytes() == b"quantized graph"
    assert not (setup.DEFAULT_MODEL_PATH / setup.QUANTIZED_MODEL_FILE).exists()
