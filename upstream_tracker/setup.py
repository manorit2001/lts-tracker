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

"""Install the tracker and provision its optional dependencies."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
LORE_MCP_REVISION = "ac37804304f6d93d3bb064541c4c9e35ca39aa8b"
LORE_ENV_KEYS = {
    "PATH", "HOME", "TMPDIR", "LANG", "LC_ALL",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
}
MODEL = "jinaai/jina-embeddings-v2-base-code"
MODEL_REVISION = "516f4baf13dec4ddddda8631e019b5737c8bc250"
MODEL_FILE = "onnx/model.onnx"
QUANTIZED_MODEL_FILE = "onnx/model_quantized.onnx"
DEFAULT_MODEL_PATH = (
    ROOT / ".upstream-tracker-cache" / "models" / MODEL.rsplit("/", 1)[-1] / MODEL_REVISION
)
MODEL_FILES = (
    Path("config.json"),
    Path("tokenizer.json"),
    Path("tokenizer_config.json"),
    Path("special_tokens_map.json"),
    Path(MODEL_FILE),
)
DOWNLOAD_CODE = """
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=sys.argv[1],
    revision=sys.argv[2],
    local_dir=sys.argv[3],
    cache_dir=sys.argv[4],
    allow_patterns=["*.json", "onnx/model_quantized.onnx"],
    token=False,
)
"""


def _venv_python():
    executable = Path(sys.executable)
    if sys.prefix != sys.base_prefix or (executable.parent.parent / "pyvenv.cfg").is_file():
        return executable

    env_dir = ROOT / ".venv"
    python = env_dir / "bin" / "python"
    if env_dir.exists():
        if (
            env_dir.is_symlink()
            or not env_dir.is_dir()
            or not (env_dir / "pyvenv.cfg").is_file()
            or not python.is_file()
            or not os.access(python, os.X_OK)
        ):
            raise RuntimeError(
                f"{env_dir} exists but is not a usable virtual environment; "
                "refusing to replace it."
            )
        return python

    try:
        venv.EnvBuilder(with_pip=True).create(env_dir)
    except (OSError, subprocess.CalledProcessError):
        raise RuntimeError(
            "Could not create .venv. Install your OS Python venv package "
            "(for example, python3-venv) and retry."
        ) from None
    if not python.is_file() or not os.access(python, os.X_OK):
        raise RuntimeError(f"Could not find the new virtual environment interpreter at {python}.")
    return python


def _model_ready():
    return all(
        (path := DEFAULT_MODEL_PATH / name).is_file() and path.stat().st_size > 0
        for name in MODEL_FILES
    )


def _provision_model(python, env):
    if _model_ready():
        return False

    DEFAULT_MODEL_PATH.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".upstream-tracker-cache" / "huggingface"
    cache.mkdir(parents=True, exist_ok=True)
    model_env = env.copy()
    model_env["HF_HOME"] = str(cache)
    model_env["HF_HUB_CACHE"] = str(cache / "hub")
    try:
        subprocess.run(
            [
                str(python),
                "-c",
                DOWNLOAD_CODE,
                MODEL,
                MODEL_REVISION,
                str(DEFAULT_MODEL_PATH),
                str(cache),
            ],
            cwd=ROOT,
            env=model_env,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Model download failed (exit code {error.returncode}); "
            "fix the network issue and rerun setup to resume."
        ) from None

    missing = []
    for name in MODEL_FILES:
        if name == Path(MODEL_FILE):
            continue
        path = DEFAULT_MODEL_PATH / name
        if not path.is_file() or not path.stat().st_size:
            missing.append(name)
    quantized = DEFAULT_MODEL_PATH / QUANTIZED_MODEL_FILE
    if missing or not quantized.is_file() or not quantized.stat().st_size:
        raise RuntimeError(
            "Model download did not produce the required tokenizer files and "
            "quantized ONNX graph; rerun setup to resume."
        )

    quantized.replace(DEFAULT_MODEL_PATH / MODEL_FILE)
    if not _model_ready():
        raise RuntimeError("The provisioned model is incomplete; rerun setup to resume.")
    return True


def lore_process_env():
    return {key: value for key, value in os.environ.items() if key in LORE_ENV_KEYS}


def _lore_prefix():
    return ROOT / ".upstream-tracker-cache" / "lore-mcp" / LORE_MCP_REVISION


def _lore_cli_path():
    return _lore_prefix() / "node_modules" / "lore-mcp" / "dist" / "cli.js"


def lore_command():
    node = shutil.which("node")
    cli = _lore_cli_path()
    if node and cli.is_file():
        return [os.path.abspath(node), str(cli)]
    return None


def _provision_lore():
    if lore_command():
        return True
    npm = shutil.which("npm")
    if not npm or not shutil.which("node"):
        print("Lore setup skipped: install Node.js (>=18.17) and npm, then rerun setup.", file=sys.stderr)
        return False

    try:
        approval = input(
            f"Install lore-mcp from GitHub at {LORE_MCP_REVISION}? "
            "This allows Git downloads for this npm command only. [y/N] "
        ).strip().casefold()
    except (EOFError, OSError):
        approval = ""
    if approval not in {"y", "yes"}:
        print("Lore setup skipped: GitHub installation was not approved.", file=sys.stderr)
        return False

    try:
        subprocess.run(
            [
                npm, "install", "--prefix", str(_lore_prefix()), "--no-audit", "--no-fund",
                "--allow-git=all",
                f"github:manorit2001/lore-mcp#{LORE_MCP_REVISION}",
            ],
            cwd=ROOT,
            env=lore_process_env(),
            check=True,
        )
        if lore_command():
            return True
        print("Lore setup failed: npm did not install the Lore CLI; rerun setup.", file=sys.stderr)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Lore setup failed: {error}; rerun setup.", file=sys.stderr)
    return False


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args:
        print("Usage: python upstream-tracker.py setup", file=sys.stderr)
        return 2

    print(
        f"Setup installs the tracker and optional embedding dependencies, then "
        f"downloads the pinned 8-bit ONNX model (~162 MB) to {DEFAULT_MODEL_PATH}."
    )
    print(
        "This is consent for those public downloads only; it does not enable "
        "remote embedding inference. Weight size is not a RAM estimate."
    )
    print("Setup also installs the pinned lore-mcp package when Node.js and npm are available.")
    try:
        python = _venv_python()
    except RuntimeError as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env["PIP_CACHE_DIR"] = str(ROOT / ".upstream-tracker-cache" / "pip")
    try:
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--require-virtualenv",
                "-r",
                str(ROOT / "requirements.txt"),
                "-r",
                str(ROOT / "requirements-embeddings.txt"),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        print(
            f"Setup failed while installing dependencies (exit code {error.returncode}); "
            "fix the issue and rerun setup.",
            file=sys.stderr,
        )
        return 1

    try:
        downloaded = _provision_model(python, env)
    except (OSError, RuntimeError) as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        return 1

    if not downloaded:
        print("The default local model is already provisioned.")
    print("Pass 8 uses b4 dig on the public archive unless skipped; it can send patch IDs and author emails.")
    if _provision_lore():
        print("Lore is ready. Pass 10 sends subject queries to public Lore unless skipped.")
    command = shlex.join(
        [
            str(python.absolute()),
            str((ROOT / "upstream-tracker.py").absolute()),
            "track",
            "upstream-branch",
            "forked-branch",
        ]
    )
    print(f"Setup complete. Run with:\n  {command}")
    return 0
