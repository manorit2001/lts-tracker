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

"""Run the pinned b4 CLI against one explicitly selected archive."""

import sys
from importlib.metadata import PackageNotFoundError, version


# 0.16 requires Python 3.11 and uses a different HTTP client hook.
B4_VERSION = "0.15.2"


def available():
    try:
        return version("b4") == B4_VERSION
    except PackageNotFoundError:
        return False


if __name__ == "__main__":
    import b4
    from b4.command import cmd

    from archive_http import ArchiveSession

    archive, sha = sys.argv[1:]
    mask = archive.replace("%", "%%")
    with ArchiveSession(archive) as session:
        b4.REQSESSION = session
        sys.argv[1:] = [
            "--no-stdin", "-n",
            "-c", f"b4.midmask={mask}/%s",
            "-c", f"b4.searchmask={mask}/?x=m&q=%s",
            "-c", f"b4.linkmask={mask}/%s/",
            "dig", "-C", "-c", sha,
        ]
        cmd()
