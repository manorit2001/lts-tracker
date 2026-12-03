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

"""Upstream tracker application package."""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Keep setup usable before the tracking dependencies are installed.
    if argv and argv[0] == "track":
        from .cli import pass_names
        names = pass_names()
    else:
        names = {}
    parser = argparse.ArgumentParser(description="Track upstream status of commits and work with tracking reports")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="Install dependencies and provision the local model")

    track = commands.add_parser(
        "track", help="Compare two Git branches",
        allow_abbrev=False,
        description="Track upstream status of commits in a forked branch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Passes (set SKIP_PASSES in config.py to skip any except 1):\n"
        + "\n".join(f"  {number}: {name}" for number, name in names.items()),
    )
    track.add_argument("upstream_branch", nargs="?", help="Upstream branch name")
    track.add_argument("forked_branch", nargs="?", help="Forked branch name")
    track.add_argument("tag", nargs="?", help="Optional tag for verification")
    mode = track.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Continue from the last reusable checkpoint pass")
    mode.add_argument("--status", action="store_true", help="Show the checkpoint for this run and exit")
    mode.add_argument(
        "--reset-checkpoint", type=int, choices=(0, *names), metavar="NUM",
        help="Set the resume point to after saved pass NUM (0: before pass 1) and exit",
    )
    mode.add_argument(
        "--delete-all-checkpoints", action="store_true",
        help="Delete all checkpoints in the current directory's cache and exit",
    )

    merge = commands.add_parser("merge-reports", help="Refresh a commit report from a new run")
    merge.add_argument("old_file", help="Base file with extra columns to preserve")
    merge.add_argument("new_file", help="New file with updated field values")
    merge.add_argument("-o", "--output", default="merged.xlsx")
    merge.add_argument("--force", action="store_true", help="Allow replacing the output file")

    series = commands.add_parser("series-report", help="Summarize outstanding commits by patch series")
    series.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("merged.xlsx"),
        help="Input Excel file (default: merged.xlsx)",
    )
    series.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("series.xlsx"),
        help="Output Excel file (default: series.xlsx)",
    )

    series.add_argument("--force", action="store_true", help="Allow replacing the output file")

    args = parser.parse_args(argv)
    if args.command == "setup":
        from .setup import main as setup_main

        return setup_main([])
    if args.command == "track":
        if args.delete_all_checkpoints:
            if args.upstream_branch is not None:
                track.error("--delete-all-checkpoints does not take branch or tag arguments")

            from .checkpoint import delete_all_checkpoints

            try:
                deleted = delete_all_checkpoints()
            except (OSError, ValueError) as error:
                raise SystemExit(f"Cannot delete checkpoints: {error}") from None
            print(f"Deleted {deleted} checkpoint file(s)")
            return
        if args.upstream_branch is None or args.forked_branch is None:
            track.error("upstream_branch and forked_branch are required")

        from .cli import main as track_main

        return track_main(args)
    if args.command == "merge-reports":
        from .merge_reports import main as merge_main

        return merge_main(args, merge)

    from .series_report import main as series_main

    return series_main(args, series)
