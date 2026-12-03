# SPDX-License-Identifier: GPL-2.0-only
#
# Copyright (C) 2026 Texas Instruments Incorporated - https://www.ti.com/

from upstream_tracker import cli


def set_pass(monkeypatch, number, function):
    passes = cli.PASSES.copy()
    passes[number - 1] = (passes[number - 1][0], function)
    monkeypatch.setattr(cli, "PASSES", passes)
