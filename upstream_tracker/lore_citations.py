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

"""Verify downstream citations and follow explicitly related public Lore postings."""

import re
import shlex
import subprocess
import zlib
from email import policy
from email.parser import BytesParser
from time import sleep
from urllib.parse import quote

from liblore import LibloreError
from liblore.utils import get_msgid_from_url
from rapidfuzz import fuzz
from requests import RequestException
from tqdm import tqdm

from . import archives, patch_series, patch_similarity
from .archives import posting_message_id as _lore_message_id_from_url, posting_urls as _lore_urls
from .patch_series import LORE_CITATION_COLUMNS


LORE_CITATION_SCHEMA = 4
LORE_CITATION_SEARCH_LIMIT = 10
LORE_CITATION_SERIES_LIMIT = 12
_LORE_CHANGE_ID = re.compile(r"(?im)^(?:x-)?change-id:\s*([A-Za-z0-9._:@+-]{1,200})\s*$")


def _patch_hunks(patch):
    files = {}
    paths = ()
    current = None
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            try:
                names = shlex.split(line[len("diff --git "):])
            except ValueError:
                names = []
            paths = tuple(name[2:] for name in names[:2] if name.startswith(("a/", "b/")))
            current = []
            in_hunk = False
            for name in paths:
                files.setdefault(name, current)
        elif line.startswith("@@"):
            in_hunk = True
        elif in_hunk and current is not None and line.startswith(("+", "-")):
            current.append(line)
    return {path: "\n".join(hunk) for path, hunk in files.items() if hunk}


def _changed_patch_evidence(local_patch, candidate_patch):
    local, candidate = _patch_hunks(local_patch), _patch_hunks(candidate_patch)
    common_paths = local.keys() & candidate.keys()
    if not common_paths:
        return 0
    return max(
        fuzz.ratio(local[path], candidate[path])
        for path in common_paths
    )


def _lore_permalink(message_id):
    link = f"{archives._archive_url(archives.LORE_BASE, archives.LORE_SCOPE)}/{quote(message_id, safe='@')}/"
    return archives._public_report_link(link)


def _series_groups(messages):
    groups = {}
    for message_id, message in messages.items():
        numbered = patch_series.patch_number(str(message.get("Subject", "")))
        if not numbered:
            if patch_series.is_patch_posting(message):
                groups[message_id] = {"root": message, "patches": [message]}
            continue
        if not patch_series.patch_tags(str(message.get("Subject", ""))):
            continue
        if numbered[1] == 0 or numbered[2] == 1:
            root_id = message_id
        else:
            anchor = patch_series.anchor_from_messages(messages, message_id)
            root_id = anchor[0] if anchor else None
        if root_id:
            group = groups.setdefault(root_id, {"root": messages.get(root_id), "patches": []})
            if numbered[1] > 0:
                group["patches"].append(message)
    return groups


def _series_messages(group):
    return [group["root"], *group["patches"]]


def _series_version(message):
    numbered = patch_series.patch_number(str(message.get("Subject", ""))) if message else None
    if numbered:
        return numbered[0][1]
    tags = patch_series.patch_tags(str(message.get("Subject", ""))) if message else ""
    if tags:
        versions = re.findall(r"\bv(\d{1,6})\b", tags, re.IGNORECASE)
        return int(versions[0]) if len(versions) == 1 else (1 if not versions else None)
    return None


def _change_ids(messages):
    found = set()
    for message in messages:
        for name in ("X-Change-Id", "Change-Id"):
            found.update(value.strip().casefold() for value in message.get_all(name, []))
        found.update(value.casefold() for value in _LORE_CHANGE_ID.findall(patch_series.message_text(message)))
    return found


_PREVIOUS_VERSION_LINK = re.compile(r"(?im)^\s*(?:[-*]\s*)?(?:link to|previous version:)\s+(?:v[0-9]+:\s*)?(https?://[^\s<>]+)")


def _linked_message_ids(messages):
    return {
        message_id
        for message in messages
        for link in _PREVIOUS_VERSION_LINK.findall(patch_series.message_text(message))
        for _, message_id in _lore_urls(link)
    }


def _resolve_cited_patch(message_id, local_patch_id):
    try:
        raw = archives._archive_message(archives.LORE_BASE, archives.LORE_SCOPE, message_id, 15)
    except (LibloreError, OSError, RequestException, RuntimeError, ValueError, EOFError, zlib.error):
        return None, None, True
    if not isinstance(raw, (bytes, bytearray)):
        return None, None, True
    try:
        direct = BytesParser(policy=policy.default).parsebytes(bytes(raw))
    except (TypeError, ValueError):
        return None, None, True
    direct_id = patch_series.message_id(direct)
    if direct_id != message_id:
        return None, None, True
    direct_matches = patch_series.is_patch_posting(direct) and patch_similarity.stable_patch_id(patch_series.message_patch(direct)) == local_patch_id

    try:
        sleep(archives.LORE_RATE_LIMIT_DELAY)
        with archives._archive_node(archives.LORE_BASE, archives.LORE_SCOPE, 15) as node:
            mbox = node.get_mbox_by_msgid(message_id)
    except (LibloreError, OSError, RequestException, RuntimeError, ValueError, EOFError, zlib.error):
        return (direct if direct_matches else None), None, True
    if not isinstance(mbox, (bytes, bytearray)):
        return (direct if direct_matches else None), None, True
    mbox = bytes(mbox)
    if len(mbox) > 32 * 1024 * 1024:
        return (direct if direct_matches else None), None, True

    try:
        messages = patch_series.thread_messages(mbox)
    except (TypeError, ValueError):
        return (direct if direct_matches else None), None, True
    if direct_id not in messages:
        return (direct if direct_matches else None), None, True
    matches = [
        (msg_id, message) for msg_id, message in messages.items()
        if patch_series.is_patch_posting(message) and patch_similarity.stable_patch_id(patch_series.message_patch(message)) == local_patch_id
    ]
    if direct_matches:
        source = direct
        if not any(msg_id == direct_id for msg_id, _ in matches):
            return direct, None, True
    elif len(matches) == 1:
        direct_id, source = matches[0]
    elif len(matches) > 1 and direct_id in {msg_id for msg_id, _ in matches}:
        source = next(message for msg_id, message in matches if msg_id == direct_id)
    else:
        return None, messages, False
    return source, messages, False


def _search_lore_revisions(search_ids, change_ids):
    tokens = list(dict.fromkeys(
        [value for value in sorted(change_ids) if re.fullmatch(r"[A-Za-z0-9._:@+-]{1,200}", value)]
        + [value for value in search_ids if re.fullmatch(r"[^<>\s@]+@[^<>\s@]+", value)]
    ))[:4]
    if not tokens:
        return [], False

    results = {}
    complete = True
    for token in tokens:
        try:
            found = archives._search_archive(
                f'b:"{token}"', LORE_CITATION_SEARCH_LIMIT,
                archives.LORE_BASE, archives.LORE_SCOPE, 15,
            )
        except (OSError, RuntimeError, ValueError, RequestException, subprocess.SubprocessError):
            complete = False
            continue
        if len(found) >= LORE_CITATION_SEARCH_LIMIT:
            complete = False
        for item in found:
            item_id = _lore_message_id_from_url(item.get("url", ""))
            if item_id:
                results[item_id] = item
    return list(results.values()), complete


def _candidate_series(results, source_ids, source_change_ids, known_groups, known_ids):
    groups = {}
    complete = True
    def collect(found_groups):
        for root_id, group in found_groups.items():
            if root_id in source_ids or root_id in groups:
                continue
            members = _series_messages(group)
            if source_change_ids & _change_ids(members) or source_ids & _linked_message_ids(members):
                group["version"] = _series_version(group["root"])
                groups[root_id] = group

    collect(known_groups)
    seen = set(known_ids)
    for item in results:
        subject = item.get("subject", "")
        if not patch_series.patch_tags(subject):
            continue
        message_id = _lore_message_id_from_url(item.get("url", ""))
        if not message_id or message_id in seen:
            continue
        try:
            sleep(archives.LORE_RATE_LIMIT_DELAY)
            with archives._archive_node(archives.LORE_BASE, archives.LORE_SCOPE, 15) as node:
                mbox = node.get_mbox_by_msgid(message_id)
        except (LibloreError, OSError, RequestException, RuntimeError, ValueError, EOFError, zlib.error):
            complete = False
            continue
        if not isinstance(mbox, (bytes, bytearray)):
            complete = False
            continue
        mbox = bytes(mbox)
        if len(mbox) > 32 * 1024 * 1024:
            complete = False
            continue
        try:
            messages = patch_series.thread_messages(mbox)
            found_groups = _series_groups(messages) if message_id in messages else {}
        except (TypeError, ValueError, LookupError):
            complete = False
            continue
        if not messages or not found_groups:
            complete = False
            continue
        seen.update(messages)
        collect(found_groups)
        if len(groups) >= LORE_CITATION_SERIES_LIMIT:
            complete = False
            break
    return list(groups.values()), complete


def _match_series_patch(group, local_patch, local_patch_id):
    exact = [
        patch for patch in group["patches"]
        if patch_similarity.stable_patch_id(patch_series.message_patch(patch)) == local_patch_id
    ]
    if len(exact) == 1:
        return exact[0], "unchanged"
    if len(exact) > 1:
        return None, "unresolved"

    local = patch_similarity.parse(local_patch)
    if local is None:
        return None, "unresolved"

    parsed = [
        (text, patch_similarity.parse(text), message)
        for message in group["patches"]
        if (text := patch_series.message_patch(message))
    ]
    measure = patch_similarity.similarity(diff for _, diff, _ in parsed)
    ranked = sorted(
        (
            (measure(local, diff), message)
            for text, diff, message in parsed
            if diff is not None and patch_similarity.directional_overlap(local, diff) >= 0.15
            and _changed_patch_evidence(local_patch, text) >= 80
        ),
        key=lambda result: result[0], reverse=True,
    )
    if not ranked or ranked[0][0] == 0:
        return None, "unresolved"
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.05:
        return None, "unresolved"
    return ranked[0][1], "changed candidate"


def _track_lore_revision(source, messages, local_patch, local_patch_id):
    source_id = patch_series.message_id(source)
    groups = _series_groups(messages)
    anchor = patch_series.anchor_from_messages(messages, source_id)
    root_id = anchor[0] if anchor else ""
    source_group = groups.get(root_id, {})
    source_members = [source]
    if source_group.get("root") is not None and source_group["root"] is not source:
        source_members.append(source_group["root"])
    source_ids = {source_id}
    if root_id:
        source_ids.add(root_id)
    source_change_ids = _change_ids(source_members)
    source_version = _series_version(source)

    if source_version is None:
        return "unresolved", "", "", ""
    latest = None
    complete_search = True
    series_link = ""
    for _ in range(LORE_CITATION_SERIES_LIMIT):
        results, complete = _search_lore_revisions(sorted(source_ids), source_change_ids)
        complete_search &= complete
        candidates, complete = _candidate_series(results, source_ids, source_change_ids, groups, messages)
        complete_search &= complete
        newer = [group for group in candidates if group["version"] and group["version"] > source_version]
        if not newer:
            break
        source_version = max(group["version"] for group in newer)
        highest = [group for group in newer if group["version"] == source_version]
        if len(highest) != 1:
            return "unresolved", "", "", ""
        latest = highest[0]
        root = latest["root"]
        root_id = patch_series.message_id(root)
        series_link = _lore_permalink(root_id)
        source_ids = {root_id}
        source_change_ids = _change_ids([root])
    else:
        complete_search = False
    if latest is None:
        return ("no newer revision found" if complete_search else "unresolved"), "", "", ""
    patch, state = _match_series_patch(latest, local_patch, local_patch_id)
    if patch is None:
        return "unresolved", "", "", series_link
    if not complete_search:
        state += " (search incomplete)"
    patch_id = patch_series.message_id(patch)
    return state, _lore_permalink(patch_id), str(patch.get("Subject", "")), series_link


def _verify_lore_citation(repo_path, sha, cited_urls):
    try:
        local_patch = subprocess.run(
            ["git", "-C", str(repo_path), "show", "--format=", "--no-ext-diff", "--no-renames", sha],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=30, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "", "unresolved", "", "", ""
    local_patch_id = patch_similarity.stable_patch_id(local_patch)
    if not local_patch_id:
        return "", "unresolved", "", "", ""

    source = None
    messages = None
    service_error = False
    for _, cited_id in cited_urls:
        source, messages, failed = _resolve_cited_patch(cited_id, local_patch_id)
        service_error |= failed
        if source is not None:
            break
    if source is None:
        return "", "unresolved", "", "", ""

    cited_id = patch_series.message_id(source)
    cited_link = _lore_permalink(cited_id) if cited_id else ""
    if not cited_link:
        return "", "unresolved", "", "", ""
    if service_error or messages is None:
        return cited_link, "unresolved", "", "", ""
    state, latest_link, latest_subject, series_link = _track_lore_revision(
        source, messages, local_patch, local_patch_id,
    )
    return cited_link, state, latest_link, latest_subject, series_link


def search_lore_citations(df, repo_path):
    """Verify public Lore URLs in downstream commit messages and follow identified rerolls."""
    for column in LORE_CITATION_COLUMNS:
        if column not in df:
            df[column] = ""
    targets = df[
        df["status"].eq("Not Upstreamed")
        | df["status"].astype("string").str.startswith("Upstream not in")
    ]
    if targets.empty:
        return df

    for idx, row in tqdm(targets.iterrows(), total=len(targets), desc="Lore citations"):
        for column in LORE_CITATION_COLUMNS:
            df.at[idx, column] = ""
        try:
            body = subprocess.run(
                ["git", "-C", str(repo_path), "show", "--no-patch", "--format=%B", row["sha"]],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=30, check=True,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        cited_urls = _lore_urls(body)
        if not cited_urls:
            continue
        df.at[idx, "lore_revision_status"] = "unresolved"
        if not archives.LORE_BASE:
            continue
        try:
            archives._archive_url(archives.LORE_BASE, archives.LORE_SCOPE)
        except ValueError:
            continue
        df.loc[idx, list(LORE_CITATION_COLUMNS)] = _verify_lore_citation(repo_path, row["sha"], cited_urls)
    return df
