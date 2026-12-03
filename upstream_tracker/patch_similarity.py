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

"""Compare local and mailed unified diffs without relying on their subjects."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import log1p
import re
import subprocess
import tempfile

from git import GitCommandError


SCHEMA = 1
# shortcut: do not rank oversized diffs from a partial view of their edits.
PATCH_LIMIT = 96 * 1024
_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|0[xX][0-9a-fA-F]+|[0-9]+|==|!=|>=|<=|->|&&|\|\||\S')

_HUNK = re.compile(r"^@@ -\d{1,10}(?:,(\d{1,10}))? \+\d{1,10}(?:,(\d{1,10}))? @@(?: (.*))?$")


def read_diff(git, sha, limit, *options):
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha):
        raise ValueError("Invalid commit ID")
    command = ["git", "-C", git.working_dir, "show", "--format=", "--no-ext-diff",
               "--no-textconv", "--no-color", "--no-renames", "--first-parent", "-m", *options, sha, "--"]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        with process.stdout:
            data = process.stdout.read(limit + 1)
            # Drain stdout so Git finishes normally even if only a prefix is needed.
            while process.stdout.read(65536):
                pass
        status = process.wait()
        if status:
            errors.seek(0)
            raise GitCommandError(command, status, stderr=errors.read().decode("utf-8", "replace"))
    return data[:limit], len(data) > limit


def load_patch(source, identifier, *, git=None, loader=None, options=()):
    """Load source-specific content for the shared patch scorer."""
    if source == "git":
        if git is None:
            raise ValueError("Git patch source requires a repository")
        diff, truncated = read_diff(git, identifier, PATCH_LIMIT, *options)
        if truncated:
            return None, None
        return diff, parse(diff.decode("utf-8", "surrogateescape"))
    if source == "lore":
        if loader is None:
            raise ValueError("Lore patch source requires a loader")
        return None, loader(identifier)
    raise ValueError(f"unsupported patch source: {source}")


@dataclass
class Patch:
    tokens: Counter
    anchors: set
    net_edits: tuple


def parse(diff):
    """Collect path- and direction-specific tokens, plus anchors for the edits."""
    tokens, anchors = Counter(), set()
    path, scope = "", None
    before, edited = None, False
    whole_file, has_hunk = False, False
    old_left = new_left = 0

    def flush(after=None):
        nonlocal edited
        if edited:
            if scope:
                anchors.add((path, scope))
            if (before and before.strip()) or (after and after.strip()) or whole_file:
                anchors.add((path, before, after))
        edited = False

    for line in diff.split("\n"):
        if old_left or new_left:
            if line.startswith("\\ No newline at end of file"):
                continue
            side, code = line[:1], line[1:]
            if side not in ("+", "-", " "):
                return None
            old_left -= side != "+"
            new_left -= side != "-"
            if old_left < 0 or new_left < 0:
                return None
            if side == " ":
                flush(code)
                before = code
            else:
                edited = True
                tokens.update((path, side, token) for token in _TOKEN.findall(code))
        elif line.startswith("diff --git "):
            flush()
            if path and not has_hunk:
                return None
            path, scope = line, None
            before, whole_file, has_hunk = None, False, False
        elif path and line.startswith("@@ "):
            flush()
            header = _HUNK.fullmatch(line)
            if not header:
                return None
            old, new, scope = header.groups()
            old_left, new_left = int(old or "1"), int(new or "1")
            before, has_hunk = None, True
        elif path and not has_hunk:
            if line.startswith(("old mode ", "new mode ", "GIT binary patch", "Binary files ")):
                return None
            whole_file |= line in ("--- /dev/null", "+++ /dev/null")
    flush()
    if old_left or new_left or not has_hunk or not tokens:
        return None
    removed, added = (Counter({(path, token): n for (path, side, token), n in tokens.items() if side == sign})
                      for sign in ("-", "+"))
    return Patch(tokens, anchors, (removed - added, added - removed))


def similarity(reference):
    """Return signed, rarity-weighted Jaccard using the supplied upstream corpus."""
    documents = Counter()
    count = 0
    for patch in reference:
        if patch is not None:
            documents.update({token for _, _, token in patch.tokens})
            count += 1

    @lru_cache(maxsize=65536)
    def weight(token):
        return log1p((count - documents[token] + 0.5) / (documents[token] + 0.5))

    def measure(a, b):
        shared = a.tokens & b.tokens
        if not shared:
            return 0.0
        return sum(n * weight(t) for (_, _, t), n in shared.items()) / sum(
            n * weight(t) for (_, _, t), n in (a.tokens | b.tokens).items()
        )

    return measure


def directional_overlap(a, b):
    """Require shared *net* changes, not just tokens left unchanged on edited lines."""
    shared = total = 0
    for left, right in zip(a.net_edits, b.net_edits):
        overlap = (left & right).total()
        if (left or right) and not overlap:
            return 0.0
        shared += overlap
        total += (left | right).total()
    return shared / total if total else 0.0


def stable_patch_id(patch):
    if not patch:
        return ""
    try:
        result = subprocess.run(
            ["git", "patch-id", "--stable"], input=patch, capture_output=True,
            encoding="utf-8", errors="surrogateescape", timeout=15, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    fields = result.stdout.split()
    return fields[0] if len(fields) == 2 else ""


def ranked_matches(query, candidates, measure):
    """Keep all candidates supported by shared anchors and net edits."""
    if query is None or not query.anchors:
        return []
    ranked = []
    for item, patch in candidates:
        if patch is None or not query.anchors & patch.anchors:
            continue
        score = measure(query, patch)
        if score >= 0.4 and directional_overlap(query, patch) >= 0.15:
            ranked.append((score, item))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return ranked


def best_match(query, candidates, measure):
    """Report one advisory candidate only if its edits support the match."""
    ranked = ranked_matches(query, candidates, measure)
    if not ranked or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.05):
        return None
    return ranked[0]
