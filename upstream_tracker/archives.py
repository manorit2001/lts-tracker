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
import re
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial
from multiprocessing import Pool
from tempfile import TemporaryDirectory
from threading import Lock
from time import sleep
from urllib.parse import quote, urlsplit

from git import GitCommandError, Repo
from git.exc import InvalidGitRepositoryError
from liblore import LibloreError, LoreNode
from liblore.utils import get_clean_msgid, get_msgid_from_url, msg_get_subject, parse_message
from requests import RequestException
from rapidfuzz import fuzz, utils
from tqdm import tqdm
from .utils import configured_value, load_local_config
from . import b4_dig, matching, patch_series, patch_similarity
from .archive_http import ArchiveSession
from .setup import lore_command, lore_process_env

local_config = load_local_config()

LORE_BASE = os.environ.get("LORE_BASE", getattr(local_config, "LORE_BASE", "https://lore.kernel.org"))
LORE_SCOPE = os.environ.get("LORE_SCOPE", getattr(local_config, "LORE_SCOPE", "all"))
LORE_RATE_LIMIT_DELAY = 0.05
INTERNAL_LORE_BASE = configured_value(local_config, "INTERNAL_LORE_BASE", None)
INTERNAL_LORE_SCOPE = configured_value(local_config, "INTERNAL_LORE_SCOPE", "all")
INTERNAL_LORE_PATCH_PREFIX = configured_value(local_config, "INTERNAL_LORE_PATCH_PREFIX", "")
INTERNAL_LORE_BRANCH_TAG_PATTERN = configured_value(
    local_config, "INTERNAL_LORE_BRANCH_TAG_PATTERN", ""
)
INTERNAL_LORE_LINK_BASE = configured_value(local_config, "INTERNAL_LORE_LINK_BASE", None)
LORE_SEARCH_SCHEMA = 1
LORE_DIFF_SHORTLIST = 5
_INTERNAL_LORE_PATCH_CACHE = None
_POSTING_URL = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)


def posting_message_id(url, *, internal=False):
    try:
        parsed = urlsplit(url)
        bases = (INTERNAL_LORE_BASE, INTERNAL_LORE_LINK_BASE) if internal else (LORE_BASE,)
        hosts = {urlsplit(base).hostname for base in bases if isinstance(base, str) and base}
        if not internal:
            hosts.update(("lore.kernel.org", "patch.msgid.link", "patchwork.ozlabs.org"))
        if (
            parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.hostname.lower() not in hosts or parsed.username is not None
            or parsed.query or parsed.fragment
        ):
            return ""
        message_id = get_msgid_from_url(url).strip("<>")
    except (AttributeError, TypeError, ValueError):
        return ""
    return message_id if re.fullmatch(r"[^<>\s/@]+@[^<>\s/@]+", message_id) else ""


def posting_urls(text, *, internal=False):
    found = []
    for match in _POSTING_URL.finditer(text or ""):
        url = match[0].rstrip(".,;:!?)]}")
        message_id = posting_message_id(url, internal=internal)
        if message_id and (url, message_id) not in found:
            found.append((url, message_id))
    return found


class ArchiveSearchNotFound(RuntimeError):
    """The archive returned HTTP 404 for a search query."""


def extract_search_terms(headline):
    """
    Extract search terms from headline for lore search.
    Uses text after the last colon for more focused searching.
    Example: "arm64: dts: board: Add XYZ" -> "Add XYZ"

    Also strips special characters that break search query syntax:
    - Double quotes (") break s:"..." query syntax
    - Brackets can cause search issues
    - Asterisks (*) can cause server errors in archive searches
    Note: Apostrophes and parentheses are kept as they're valid in searches.
    """
    clean = matching.strip_tracker_prefix(headline)
    if ":" in clean:
        clean = clean.split(":")[-1].strip()
    # Remove characters that break search query syntax (especially s:"..." queries)
    # Quotes, brackets, and asterisks cause server errors
    clean = re.sub(r'["\[\]\{\}\*]', "", clean)
    return clean.strip()


def archive_cli_env(base_url, scope):
    env = lore_process_env()
    # lore-mcp's lei lookup ignores the requested archive; force HTTP to the configured one.
    env.update(PATH=os.devnull, LORE_BASE=base_url.rstrip("/"), LORE_SCOPE=scope)
    return env


def _archive_url(base_url, scope):
    endpoint = urlsplit(base_url) if isinstance(base_url, str) else None
    if (
        not endpoint or endpoint.scheme not in ("http", "https") or not endpoint.hostname
        or endpoint.username is not None or endpoint.query or endpoint.fragment
    ):
        raise ValueError("expected an HTTP(S) archive URL")
    if not isinstance(scope, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", scope) or scope in (".", ".."):
        raise ValueError("expected an archive scope name")
    return f"{base_url.rstrip('/')}/{scope}"


@contextmanager
def _archive_node(base_url, scope, timeout):
    url = _archive_url(base_url, scope)
    with ArchiveSession(url) as session, LoreNode(
        url, request_timeout=timeout, follow_upstream=False,
    ) as node:
        node.set_requests_session(session)
        yield node


def _archive_message(base_url, scope, message_id, timeout):
    with _archive_node(base_url, scope, timeout) as node:
        return node.get_message_by_msgid(message_id)


def _posting_metadata(message_id, base_url, scope):
    msg = parse_message(_archive_message(base_url, scope, message_id, 15))
    if get_clean_msgid(msg) != message_id:
        raise ValueError("archive returned a different Message-ID")
    return msg_get_subject(msg), str(msg.get("From", ""))


def _search_archive(query, limit, base_url, scope, timeout):
    command = lore_command()
    if command is None:
        raise RuntimeError("run upstream-tracker.py setup with Node.js and npm installed")

    _archive_url(base_url, scope)

    sleep(LORE_RATE_LIMIT_DELAY)
    for attempt in range(2):
        try:
            result = subprocess.run(
                [*command, "search", "--q", query, "--n", str(limit)],
                capture_output=True, text=True, timeout=timeout, check=True,
                env=archive_cli_env(base_url, scope),
            )
            break
        except subprocess.TimeoutExpired as error:
            if attempt == 1:
                raise RuntimeError(f"search timed out after {timeout}s") from error
        except subprocess.CalledProcessError as error:
            lines = (error.stderr or "").splitlines()
            detail = next((line for line in lines if line.startswith(("Error", "search failed:"))), None)
            if detail and re.search(r"\bSearch failed:\s*404 Not Found\b", detail, re.IGNORECASE):
                raise ArchiveSearchNotFound(detail) from error
            raise RuntimeError(detail or (lines[0] if lines else f"CLI exited with code {error.returncode}")) from error

    items = json.loads(result.stdout)
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("expected a list of Lore search results")
    return [
        {
            "subject": item.get("subject", ""),
            "author": item.get("from", ""),
            "date": item.get("date", ""),
            "url": item.get("url", ""),
            "message_id": item.get("messageId", ""),
        }
        for item in items
    ]


def _configured_archive_search(query, limit, base_url, scope, timeout, name, *, strict=False):
    try:
        return _search_archive(query, limit, base_url, scope, timeout)
    except ArchiveSearchNotFound:
        return []
    except (OSError, RuntimeError, ValueError) as error:
        if strict:
            raise
        print(f"{name} search failed: {error}", file=sys.stderr)
        return []


def _archive_ready(name, base_url, scope, timeout):
    try:
        _search_archive("s:patch", 1, base_url, scope, timeout)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"{name} search skipped ({base_url}/{scope}): {error}", file=sys.stderr)
        return False
    return True


def search_lore(query, limit=20):
    return _configured_archive_search(query, limit, LORE_BASE, LORE_SCOPE, 10, "Lore")


def strip_patch_prefix(subject):
    """Strip Re:/Fwd: and [PATCH ...] prefixes from lore subjects."""
    subject = re.sub(r"^(\s*(Re|Fwd):\s*)+", "", subject, flags=re.IGNORECASE)
    return re.sub(r"^(?:\s*\[[^\]]*\]\s*)+", "", subject)


def get_patch_version(subject):
    # Regex: [PATCH v2], [PATCH v3 1/5], [RFC PATCH v4], etc.
    match = re.search(r"\[[^\]]*?(?:PATCHv|(?:PATCH|RFC)[^\]]*?\s+v)(\d{1,6})(?!\d)", subject, re.IGNORECASE)
    return int(match.group(1)) if match else 1


def branch_tag_pattern(branch):
    """Build a configured archive-tag matcher from the branch version."""
    if not INTERNAL_LORE_BRANCH_TAG_PATTERN:
        return ""
    versions = re.findall(r"(\d+)\.(\d+)", branch or "")
    if not versions:
        return ""
    major, minor = versions[-1]
    if len(major) == 4 and major.startswith("20"):
        major = f"(?:20)?{major[2:]}"
    return INTERNAL_LORE_BRANCH_TAG_PATTERN.replace("{major}", major).replace("{minor}", minor)


def filter_latest_versions(results, branch_tag=""):
    if not results:
        return results
    grouped = {}
    for r in results:
        subject = r.get("subject", "")
        if isinstance(subject, dict):
            subject = subject.get("#text", "")
        if not isinstance(subject, str) or not subject or re.match(r"^\s*(?:Re|Fwd):", subject, re.IGNORECASE):
            continue
        stripped = strip_patch_prefix(subject)
        base = utils.default_process(matching.strip_tracker_prefix(stripped))
        tags = subject[:len(subject) - len(stripped)]
        on_branch = bool(branch_tag) and re.search(branch_tag, tags, re.IGNORECASE) is not None
        date = r.get("date", "")
        priority = (on_branch, date if isinstance(date, str) else "", get_patch_version(subject))
        if base not in grouped or priority > grouped[base][0]:
            grouped[base] = (priority, r)
    return [item[1] for item in grouped.values()]


def search_internal_lore(query, limit=20):
    if not INTERNAL_LORE_BASE:
        return []
    return _configured_archive_search(
        query, limit, INTERNAL_LORE_BASE, INTERNAL_LORE_SCOPE, 15, "Internal Lore", strict=True,
    )

def _series_for_match(message_id, subject, base_url, scope, *, strict=False):
    number = patch_series.patch_number(subject)
    if not isinstance(message_id, str) or "@" not in message_id or not number or not number[1]:
        return ("", "", "")

    try:
        sleep(LORE_RATE_LIMIT_DELAY)
        with _archive_node(base_url, scope, 15) as node:
            mbox = node.get_mbox_by_msgid(message_id)
    except (LibloreError, OSError, RequestException, ValueError, EOFError, zlib.error):
        if strict:
            raise
        return ("", "", "")

    # shortcut: skip oversized threads; stream headers if this limits coverage.
    if len(mbox) > 32 * 1024 * 1024:
        return ("", "", "")
    anchor = patch_series.series_anchor(mbox, message_id)
    if anchor is None:
        return ("", "", "")
    anchor_id, anchor_subject = anchor
    return anchor_id, f"{_archive_url(base_url, scope)}/{quote(anchor_id, safe='@')}/", anchor_subject


def _find_best_internal_lore_match(
    commit_data, git, fetch_patch=None, archive_url=None, scope=None, lore_strip=None,
):
    base_url = INTERNAL_LORE_BASE if archive_url is None else archive_url
    archive_scope = INTERNAL_LORE_SCOPE if scope is None else scope
    if not base_url:
        return (commit_data[0], "", "", "", 0, False, ("", "", ""))
    if fetch_patch is None:
        fetch_patch = _lore_patch_cache(base_url, archive_scope, lore_strip)
    search = search_internal_lore
    if (base_url, archive_scope) != (INTERNAL_LORE_BASE, INTERNAL_LORE_SCOPE):
        search = partial(
            _configured_archive_search, base_url=base_url, scope=archive_scope, timeout=15,
            name="Internal Lore", strict=True,
        )
    branch_tag = commit_data[3] if len(commit_data) > 3 else ""
    return _find_best_archive_match(
        commit_data, git, archive_url=base_url, scope=archive_scope, search=search,
        fetch_patch=fetch_patch, patch_prefix=INTERNAL_LORE_PATCH_PREFIX,
        branch_tag=branch_tag, filter_versions=True,
    )


def find_best_internal_lore_match(
    commit_data, git=None, fetch_patch=None, archive_url=None, scope=None, lore_strip=None,
):
    """Return the best internal Lore posting supported by the local patch."""
    match = _find_best_internal_lore_match(commit_data, git, fetch_patch, archive_url, scope, lore_strip)
    return match[0], match[1], match[2], match[3], match[6]


def _initialize_internal_lore_search_worker(base_url, scope):
    global _INTERNAL_LORE_PATCH_CACHE
    _INTERNAL_LORE_PATCH_CACHE = _lore_patch_cache(base_url, scope)


def _indexed_internal_lore_search(indexed_arg):
    idx, (commit_data, repo_path) = indexed_arg
    try:
        git = Repo(repo_path).git
        fetch_patch = _INTERNAL_LORE_PATCH_CACHE or _lore_patch_cache(INTERNAL_LORE_BASE, INTERNAL_LORE_SCOPE)
        match = _find_best_internal_lore_match(commit_data, git, fetch_patch=fetch_patch)
        if match[5] and not match[1]:
            return idx, None, "could not inspect all shortlisted internal Lore diffs"
        return idx, (match[0], match[1], match[2], match[3], match[6]), ""
    except (GitCommandError, InvalidGitRepositoryError, OSError, RuntimeError, ValueError) as error:
        return idx, None, str(error)


def lore_strip(message):
    """Extract patch content from a Lore email before shared scoring."""
    return patch_series.message_patch(message) if patch_series.is_patch_posting(message) else ""


def _fetch_lore_patch(message_id, archive_url=None, scope=None, lore_strip=None):
    sleep(LORE_RATE_LIMIT_DELAY)
    base_url = LORE_BASE if archive_url is None else archive_url
    archive_scope = LORE_SCOPE if scope is None else scope
    strip = lore_strip or globals()["lore_strip"]
    try:
        endpoint = _archive_url(base_url, archive_scope)
        url = f"{endpoint}/{quote(message_id, safe='')}/raw"
        with ArchiveSession(endpoint) as session, session.get(url, stream=True, timeout=10) as response:
            response.raise_for_status()
            raw = bytearray()
            for chunk in response.iter_content(chunk_size=16384):
                raw.extend(chunk)
                if len(raw) > 4 * patch_similarity.PATCH_LIMIT:
                    return None
        message = parse_message(bytes(raw))
        if patch_series.message_id(message) != message_id:
            return None
        diff = strip(message)
        if len(diff) > patch_similarity.PATCH_LIMIT:
            return None
        patch = patch_similarity.parse(diff)
        patch_id = patch_similarity.stable_patch_id(diff) if patch is not None else ""
        return str(message.get("Subject", "")), str(message.get("From", "")), patch_id, patch
    except (LibloreError, OSError, RequestException, ValueError, EOFError, zlib.error):
        return None


def _lore_patch_cache(archive_url=None, scope=None, lore_strip=None):
    base_url = LORE_BASE if archive_url is None else archive_url
    archive_scope = LORE_SCOPE if scope is None else scope
    strip = lore_strip or globals()["lore_strip"]
    fetch = lru_cache(maxsize=128)(partial(
        _fetch_lore_patch, archive_url=base_url, scope=archive_scope, lore_strip=strip,
    ))
    locks = [Lock() for _ in range(16)]

    def cached(message_id):
        # Concurrent searches for the same message should make one request.
        with locks[hash(message_id) % len(locks)]:
            return fetch(message_id)

    return cached


def _lore_shortlist(headline, results):
    title = utils.default_process(matching.strip_tracker_prefix(headline))
    ranked = []
    for item in results:
        subject, message_id = item.get("subject"), item.get("message_id")
        if not patch_series.patch_tags(subject):
            continue
        number = patch_series.patch_number(subject)
        if number and number[1] == 0:
            continue
        if not isinstance(message_id, str) or not re.fullmatch(r"[^<>\s@]+@[^<>\s@]+", message_id):
            continue
        score = fuzz.ratio(title, utils.default_process(matching.strip_tracker_prefix(strip_patch_prefix(subject))))
        ranked.append((score, get_patch_version(subject), message_id))
    ranked.sort(reverse=True)
    return list(dict.fromkeys(message_id for _, _, message_id in ranked))[:LORE_DIFF_SHORTLIST]


def _find_best_archive_match(
    commit_data, git, *, archive_url, scope, search, fetch_patch,
    patch_prefix="", branch_tag="", filter_versions=False,
):
    sha, headline, author, *_ = commit_data
    empty = (sha, "", "", "", 0, False, ("", "", ""))
    terms = extract_search_terms(headline)
    if not terms or git is None:
        return empty
    prefix = f"{patch_prefix} " if patch_prefix else ""
    queries = [f'{prefix}s:"{terms}" -s:"Re"']
    author_terms = author.split() if isinstance(author, str) else []
    if author_terms:
        queries.append(f'{prefix}s:"{terms}" f:"{author_terms[0]}" -s:"Re"')
    queries.append(f'{prefix}{" ".join(terms.split())} -s:"Re"')
    results = []
    for query_text in queries:
        results.extend(search(query_text, limit=15))
    if filter_versions:
        results = filter_latest_versions(results, branch_tag)
    shortlist = _lore_shortlist(headline, results)
    if not shortlist:
        return empty
    try:
        raw, query = patch_similarity.load_patch(
            "git", sha, git=git, options=("--unified=3", "--src-prefix=a/", "--dst-prefix=b/"),
        )
    except (GitCommandError, OSError, ValueError):
        return empty
    if raw is None or query is None:
        return empty
    patch_id = patch_similarity.stable_patch_id(raw.decode("utf-8", "surrogateescape"))
    candidates = []
    incomplete = False
    for message_id in shortlist:
        _, posted = patch_similarity.load_patch("lore", message_id, loader=fetch_patch)
        if posted is None:
            incomplete = True
            continue
        subject, sender, posted_id, patch = posted
        if patch_id and posted_id == patch_id:
            score = 100
            break
        if patch is not None:
            candidates.append(((message_id, subject, sender), patch))
        else:
            incomplete = True
    else:
        if incomplete:
            return sha, "", "", "", 0, True, ("", "", "")
        measure = patch_similarity.similarity(patch for _, patch in candidates)
        best = patch_similarity.best_match(query, candidates, measure)
        if best is None:
            return empty
        # Reserve 100 for stable patch-ID evidence, not identical token counts.
        score = min(99.99, round(best[0] * 100, 2))
        message_id, subject, sender = best[1]
    link = f"{_archive_url(archive_url, scope)}/{quote(message_id, safe='@')}/"
    series = _series_for_match(message_id, subject, archive_url, scope)
    return sha, link, subject, sender, score, incomplete, series


def find_best_lore_match(
    commit_data, git, fetch_patch=None, *, archive_url=None, scope=None, search=None, lore_strip=None,
):
    """Find an evidence-backed Lore posting for a Git commit."""
    base_url = LORE_BASE if archive_url is None else archive_url
    archive_scope = LORE_SCOPE if scope is None else scope
    if fetch_patch is None:
        fetch_patch = _lore_patch_cache(base_url, archive_scope, lore_strip)
    if search is None:
        if (base_url, archive_scope) == (LORE_BASE, LORE_SCOPE):
            search = search_lore
        else:
            search = partial(
                _configured_archive_search, base_url=base_url, scope=archive_scope, timeout=10, name="Lore",
            )
    return _find_best_archive_match(
        commit_data, git, archive_url=base_url, scope=archive_scope, search=search, fetch_patch=fetch_patch,
    )

LORE_COLUMNS = (
    "lore_link", "lore_subject", "lore_sender", "lore_match_score",
    *(f"lore_{field}" for field in patch_series.SERIES_FIELDS),
)
INTERNAL_LORE_COLUMNS = (
    "internal_lore_link", "internal_lore_subject", "internal_lore_sender",
    *(f"internal_lore_{field}" for field in patch_series.SERIES_FIELDS),
)


def _archive_targets(df, columns):
    for column in columns:
        if column not in df:
            df[column] = ""
    return df[
        (df["status"].eq("Not Upstreamed") | df["status"].astype("string").str.startswith("Upstream not in"))
        & df[columns[0]].fillna("").eq("")
    ]


def _internal_report_link(link):
    if isinstance(link, str) and link and INTERNAL_LORE_BASE and INTERNAL_LORE_LINK_BASE:
        target = INTERNAL_LORE_LINK_BASE.rstrip("/")
        report = urlsplit(target)
        bases = [_archive_url(INTERNAL_LORE_BASE, INTERNAL_LORE_SCOPE).rstrip("/")]
        for path in (report.path, "/lore" + report.path):
            for scope in (f"/{INTERNAL_LORE_SCOPE}", ""):
                bases.extend(f"{scheme}://{report.netloc}{path}{scope}" for scheme in ("http", "https"))
        for base in bases:
            if link == base or link.startswith(base + "/"):
                return target + link[len(base):]
    return link


def _public_report_link(link):
    if not isinstance(link, str) or not isinstance(LORE_BASE, str) or not LORE_BASE:
        return link
    base = LORE_BASE.rstrip("/")
    if link == base or link.startswith(base + "/"):
        return "https://lore.kernel.org" + link[len(base):]
    return link


def normalize_report_links(df):
    frame = df.copy()
    for source, normalize in (("lore", _public_report_link), ("internal_lore", _internal_report_link)):
        for field in ("link", "series_link"):
            column = f"{source}_{field}"
            if column in frame:
                frame[column] = frame[column].map(normalize)
    return frame


def report_frame(df):
    frame = normalize_report_links(df)
    frame.drop(columns="advisory_headline_candidates", errors="ignore", inplace=True)
    if "score" in frame:
        exact = frame["score"].eq(100)
        if "headline similarity" not in frame:
            frame["headline similarity"] = frame["score"].where(exact)
        if "upstream diff similarity" not in frame:
            for column in ("upstream closest headline", "upstream closest sha"):
                if column in frame:
                    frame.loc[~exact, column] = None
        frame.drop(columns="score", inplace=True)
    if "upstream diff similarity" in frame and "upstream closest sha" in frame:
        unselected = frame["upstream closest sha"].fillna("").eq("")
        for column in ("advisory_bm25_candidates", "advisory_embedding_candidates"):
            if column in frame:
                frame.loc[unselected & frame[column].fillna("").ne(""), column] = "[]"
    return frame


def _dig_commit(sha, archive, base_url, scope, internal):
    try:
        with TemporaryDirectory(prefix="upstream-tracker-b4-") as cache:
            result = subprocess.run(
                [sys.executable, b4_dig.__file__, archive, sha],
                env=dict(lore_process_env(), XDG_CACHE_HOME=cache),
                capture_output=True, text=True, timeout=60, check=True,
            )
        link = result.stdout.strip()
        if not link.startswith(archive + "/") or len(link.splitlines()) != 1:
            return None
        msgid = get_msgid_from_url(link)
        if msgid == link or "@" not in msgid:
            return None
        subject, sender = _posting_metadata(msgid, base_url, scope)
        series_id, series_link, series_subject = _series_for_match(msgid, subject, base_url, scope)
        if internal:
            return (
                _internal_report_link(link), subject, sender,
                series_id, _internal_report_link(series_link), series_subject,
            )
        return (_public_report_link(link), subject, sender, "", series_id,
                _public_report_link(series_link), series_subject)
    except (LibloreError, OSError, RequestException, ValueError, subprocess.SubprocessError):
        return None


def search_b4_for_patches(df, *, internal=False):
    if internal:
        base_url, scope = INTERNAL_LORE_BASE, INTERNAL_LORE_SCOPE
        columns = INTERNAL_LORE_COLUMNS
    else:
        base_url, scope = LORE_BASE, LORE_SCOPE
        columns = LORE_COLUMNS
    targets = _archive_targets(df, columns)
    if targets.empty:
        return df
    if not base_url:
        print("b4 dig skipped: configure the target Lore archive", file=sys.stderr)
        return df
    if not b4_dig.available():
        print(f"b4 dig skipped: install b4=={b4_dig.B4_VERSION} in the tracker environment", file=sys.stderr)
        return df
    try:
        archive = _archive_url(base_url, scope)
    except ValueError as error:
        print(f"b4 dig skipped: {error}", file=sys.stderr)
        return df

    def dig(sha):
        return _dig_commit(sha, archive, base_url, scope, internal)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = pool.map(dig, targets["sha"])
        for idx, result in zip(targets.index, tqdm(results, total=len(targets), desc="b4 dig")):
            if result:
                df.loc[idx, list(columns)] = result
    return df


def _apply_archive_match(df, source, result):
    internal = source == "internal_lore"
    if internal:
        sha, link, subject, sender, series = result
        link = _internal_report_link(link)
        series = tuple(_internal_report_link(value) if field == "series_link" else value
                       for field, value in zip(patch_series.SERIES_FIELDS, series))
    else:
        sha, link, subject, sender, score, _, series = result
        link = _public_report_link(link)
        series = tuple(_public_report_link(value) if field == "series_link" else value
                       for field, value in zip(patch_series.SERIES_FIELDS, series))
    prefix = f"{source}_"
    df.loc[df["sha"] == sha, f"{prefix}link"] = link
    df.loc[df["sha"] == sha, f"{prefix}subject"] = subject
    df.loc[df["sha"] == sha, f"{prefix}sender"] = sender
    if not internal:
        df.loc[df["sha"] == sha, "lore_match_score"] = score
    for field, value in zip(patch_series.SERIES_FIELDS, series):
        df.loc[df["sha"] == sha, f"{prefix}{field}"] = value


def _search_lore_for_patches(df, *, source, repo_path=".", forked_branch=""):
    internal = source == "internal_lore"
    columns = INTERNAL_LORE_COLUMNS if internal else LORE_COLUMNS
    name = "Internal Lore" if internal else "Lore"
    base_url, scope = (INTERNAL_LORE_BASE, INTERNAL_LORE_SCOPE) if internal else (LORE_BASE, LORE_SCOPE)
    timeout = 15 if internal else 10
    targets = _archive_targets(df, columns)
    if internal and not base_url:
        print("Internal Lore search skipped (configure INTERNAL_LORE_BASE)")
        return df
    if targets.empty:
        print(f"No commits to search in {name}")
        return df
    if not _archive_ready(name, base_url, scope, timeout):
        return df

    print(f"Searching {name} at {base_url}/{scope}")
    if internal and INTERNAL_LORE_PATCH_PREFIX:
        print(f"Using patch prefix: {INTERNAL_LORE_PATCH_PREFIX}")
    print(f"Searching {name} for {len(targets)} commits")
    arguments = [
        (row["sha"], row["headline"], row.get("author", "")) for _, row in targets.iterrows()
    ]
    if internal:
        branch_tag = branch_tag_pattern(forked_branch)
        indexed_args = [
            (idx, (arg + (branch_tag,), repo_path)) for idx, arg in enumerate(arguments)
        ]
        with Pool(
            16, initializer=_initialize_internal_lore_search_worker, initargs=(base_url, scope),
        ) as pool:
            results = list(tqdm(pool.imap_unordered(_indexed_internal_lore_search, indexed_args),
                                total=len(arguments), desc="Internal Lore Search"))
        results.sort(key=lambda item: item[0])
        found_count = failed_count = 0
        for idx, result, error in results:
            if result is None:
                sha, headline, *_ = arguments[idx]
                print(f"Internal Lore search failed for {sha[:12]} ({headline}): {error}", file=sys.stderr)
                failed_count += 1
                continue
            if not result[1]:
                continue
            _apply_archive_match(df, source, result)
            found_count += 1
        not_found_count = len(arguments) - found_count - failed_count
        print(
            f"Internal Lore search summary: {found_count} matched, "
            f"{not_found_count} not found (404 or no exact match), {failed_count} failed"
        )
        total_count = df["internal_lore_link"].fillna("").ne("").sum()
        print(f"Total patches linked in internal lore: {total_count}")
    else:
        git = Repo(repo_path).git
        match = partial(
            find_best_lore_match, git=git, archive_url=base_url, scope=scope,
            fetch_patch=_lore_patch_cache(base_url, scope),
        )
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(tqdm(pool.map(match, arguments), total=len(arguments), desc="Lore Search"))
        incomplete_count = 0
        for result in results:
            _apply_archive_match(df, source, result)
            incomplete_count += result[5]
        if incomplete_count:
            print(f"Could not inspect all shortlisted Lore diffs for {incomplete_count} commits", file=sys.stderr)
    return df


def search_lore_for_patches(df, repo_path):
    """Search public Lore and compare shortlisted postings with local Git patches."""
    return _search_lore_for_patches(df, source="lore", repo_path=repo_path)


def search_internal_lore_for_patches(df, forked_branch="", repo_path="."):
    """Search the configured internal archive using the same patch evidence pipeline."""
    return _search_lore_for_patches(
        df, source="internal_lore", repo_path=repo_path, forked_branch=forked_branch,
    )
