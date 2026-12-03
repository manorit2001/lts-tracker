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

"""Utilities for upstream-tracker."""

import importlib.util
import os
from pathlib import Path
import sys

from .llm import config as llm_config, llm_call, parse_field

def configured_value(config, name, default=None):
    return os.environ.get(name, getattr(config, name, default))


__all__ = ["llm_config", "llm_call", "parse_field", "configured_value"]


_config_loaded = False
_local_config = None


def load_local_config():
    """Load this checkout's root config.py, never an unrelated import target."""
    global _config_loaded, _local_config
    if _config_loaded:
        return _local_config

    config_path = Path(__file__).resolve().parents[2] / "config.py"
    try:
        config_path.stat()
    except FileNotFoundError:
        return None

    spec = importlib.util.spec_from_file_location("config", config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local configuration from {config_path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get("config")
    had_previous = "config" in sys.modules
    sys.modules["config"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if had_previous:
            sys.modules["config"] = previous
        else:
            sys.modules.pop("config", None)
        raise

    _local_config = module
    _config_loaded = True
    return module
