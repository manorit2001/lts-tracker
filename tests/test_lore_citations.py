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

from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest
from git import Repo

from upstream_tracker import archives, lore_citations, patch_series


FIXTURES = Path(__file__).parent / "fixtures"
V3_PATCH = "series-v3-4@example.test"
V4_COVER = "series-v4-cover@example.test"
V4_PATCH = "series-v4-4@example.test"


def make_repo(tmp_path, cite=True):
    root = tmp_path / "repo"
    root.mkdir()
    repo = Repo.init(root)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Downstream Author")
        config.set_value("user", "email", "downstream@example.test")
    path = root / "arch/arm64/boot/dts/board/soc-reference-board.dts"
    path.parent.mkdir(parents=True)
    path.write_text(
        "&wakeup_uart0 {\n"
        "\tpinctrl-0 = <&wakeup_uart0_pins_default>;\n"
        '\tpinctrl-names = "default";\n'
        "};\n"
    )
    repo.index.add([str(path.relative_to(root))])
    repo.index.commit("base")
    with path.open("a") as stream:
        stream.write(
            "\n&wakeup_uart0_interconnect {\n"
            '\tstatus = "okay";\n'
            "};\n"
        )
    repo.index.add([str(path.relative_to(root))])
    citation = f"https://lore.kernel.org/all/{V3_PATCH}/"
    message = "arm64: boot: dts: enable target-module node\n\nprivate downstream context\n"
    if cite:
        message += f"Link: {citation}\n"
    commit = repo.index.commit(message)
    return repo, commit.hexsha, citation


def install_archive_replay(monkeypatch, candidate=None):
    source_mbox = (FIXTURES / "lore-citation-v3.mbox").read_bytes()
    candidate_mbox = candidate or (FIXTURES / "lore-citation-v4.mbox").read_bytes()
    source_messages = patch_series.thread_messages(source_mbox)
    source_raw = source_messages[V3_PATCH].as_bytes()
    candidate_subject = next(
        str(message["Subject"])
        for message in patch_series.thread_messages(candidate_mbox).values()
        if message.get("Message-ID", "").strip("<>") == V4_COVER
    )
    monkeypatch.setattr(archives, "LORE_BASE", "https://lore.kernel.org")
    monkeypatch.setattr(archives, "LORE_SCOPE", "all")
    monkeypatch.setattr(archives, "LORE_RATE_LIMIT_DELAY", 0)
    monkeypatch.setattr(archives, "_archive_message", lambda *args: source_raw)

    @contextmanager
    def archive_node(*args):
        class Node:
            def get_mbox_by_msgid(self, message_id):
                return source_mbox if message_id == V3_PATCH else candidate_mbox

        yield Node()

    monkeypatch.setattr(archives, "_archive_node", archive_node)
    queries = []

    def search(query, limit, base_url, scope, timeout):
        queries.append(query)
        return [{
            "subject": candidate_subject,
            "url": f"https://lore.kernel.org/all/{V4_COVER}/",
            "message_id": V4_COVER,
        }]

    monkeypatch.setattr(archives, "_search_archive", search)
    return queries


@pytest.mark.parametrize("renumber", [False, True])
def test_cited_patch_tracks_changed_reroll_by_hunk_not_ordinal(
    tmp_path, monkeypatch, renumber,
):
    repo, sha, _ = make_repo(tmp_path)
    candidate = (FIXTURES / "lore-citation-v4.mbox").read_bytes()
    if renumber:
        candidate = candidate.replace(b"[PATCH v4 4/4]", b"[PATCH v4 2/4]")
    queries = install_archive_replay(monkeypatch, candidate)
    df = pd.DataFrame([{
        "sha": sha,
        "headline": "enable target-module node",
        "status": "Not Upstreamed",
        "lore_link": "existing-search-result",
    }], index=[2056])

    result = lore_citations.search_lore_citations(df, str(repo.working_tree_dir))

    assert len(result) == 1 and result.index.tolist() == [2056]
    assert result.at[2056, "lore_revision_status"] == "changed candidate"
    assert result.at[2056, "lore_cited_link"].endswith(f"/all/{V3_PATCH}/")
    assert result.at[2056, "lore_latest_link"].endswith(f"/all/{V4_PATCH}/")
    assert "enable wakeup_uart0_target node" in result.at[2056, "lore_latest_subject"]
    assert result.at[2056, "lore_latest_series_link"].endswith(f"/{V4_COVER}/")
    assert result.at[2056, "lore_link"] == "existing-search-result"
    assert queries and all("private downstream context" not in query for query in queries)
    assert all("enable target-module node" not in query for query in queries)
    assert all("wakeup_uart0_interconnect" not in query for query in queries)


def test_exact_patch_in_newer_version_is_unchanged(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    candidate = (FIXTURES / "lore-citation-v4.mbox").read_bytes().replace(
        b"wakeup_uart0_target", b"wakeup_uart0_interconnect"
    )
    install_archive_replay(monkeypatch, candidate)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])

    result = lore_citations.search_lore_citations(df, str(repo.working_tree_dir))

    assert result.at[0, "lore_revision_status"] == "unchanged"
    assert result.at[0, "lore_latest_link"].endswith(f"/all/{V4_PATCH}/")


def test_same_subject_unrelated_patch_is_unresolved(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    candidate = (FIXTURES / "lore-citation-v4.mbox").read_bytes()
    candidate = candidate.replace(
        b"Subject: [PATCH v4 4/4] arm64: boot: dts: board: soc-reference-board: enable wakeup_uart0_target node",
        b"Subject: [PATCH v4 4/4] arm64: boot: dts: board: soc-reference-board: enable target-module node",
    ).replace(
        b"+&wakeup_uart0_target {\n+\tstatus = \"okay\";\n+};",
        b"+&another_unrelated_node {\n+\tcompatible = \"example,unrelated\";\n+};",
    )
    install_archive_replay(monkeypatch, candidate)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])

    result = lore_citations.search_lore_citations(df, str(repo.working_tree_dir))

    assert result.at[0, "lore_revision_status"] == "unresolved"
    assert result.at[0, "lore_cited_link"].endswith(f"/all/{V3_PATCH}/")
    assert result.at[0, "lore_latest_link"] == ""
    assert result.at[0, "lore_latest_series_link"].endswith(f"/{V4_COVER}/")


def test_service_failure_after_verifying_citation_is_unresolved(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    install_archive_replay(monkeypatch)

    def failed_search(*args):
        raise RuntimeError("archive unavailable")

    monkeypatch.setattr(archives, "_search_archive", failed_search)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])

    result = lore_citations.search_lore_citations(df, str(repo.working_tree_dir))

    assert result.at[0, "lore_revision_status"] == "unresolved"
    assert result.at[0, "lore_cited_link"].endswith(f"/all/{V3_PATCH}/")
    assert result.at[0, "lore_latest_link"] == ""


def test_discussion_with_matching_diff_is_not_verified_as_patch(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    install_archive_replay(monkeypatch)
    source = patch_series.thread_messages((FIXTURES / "lore-citation-v3.mbox").read_bytes())[V3_PATCH]
    diff = patch_series.message_patch(source).encode()
    discussion = (
        b"From mboxrd@z Thu Jan 1 00:00:00 1970\n"
        b"From: Someone <someone@example.test>\n"
        b"Subject: Re: [PATCH v3 4/4] arm64: boot: dts: board: soc-reference-board: enable target-module node\n"
        b"Message-ID: <series-v3-4@example.test>\n\n"
        b"Review note copied with the diff:\n\n"
        + diff
    )
    monkeypatch.setattr(archives, "_archive_message", lambda *args: discussion.split(b"\n\n", 1)[0] + b"\n\nReview note copied with the diff:\n\n" + diff)

    @contextmanager
    def discussion_thread(*args):
        class Node:
            def get_mbox_by_msgid(self, message_id):
                return discussion

        yield Node()

    monkeypatch.setattr(archives, "_archive_node", discussion_thread)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])

    result = lore_citations.search_lore_citations(df, str(repo.working_tree_dir))

    assert result.at[0, "lore_revision_status"] == "unresolved"
    assert result.at[0, "lore_cited_link"] == ""
    assert result.at[0, "lore_latest_link"] == ""


def test_search_miss_is_not_evidence_of_an_unchanged_revision(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    install_archive_replay(monkeypatch)
    monkeypatch.setattr(archives, "_search_archive", lambda *args: [])
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])

    result = lore_citations.search_lore_citations(df, str(repo.working_tree_dir))

    assert result.at[0, "lore_revision_status"] == "no newer revision found"
    assert result.at[0, "lore_cited_link"].endswith(f"/all/{V3_PATCH}/")
    assert result.at[0, "lore_latest_link"] == ""


def test_raw_fetch_failure_is_unresolved_not_unchanged(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    monkeypatch.setattr(archives, "LORE_BASE", "https://lore.kernel.org")
    def failed_message(*args):
        raise archives.RequestException("403")

    monkeypatch.setattr(archives, "_archive_message", failed_message)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])

    result = lore_citations.search_lore_citations(df, str(repo.working_tree_dir))

    assert result.at[0, "lore_revision_status"] == "unresolved"
    assert result.at[0, "lore_cited_link"] == ""
    assert result.at[0, "lore_latest_link"] == ""


def test_thread_fetch_failure_keeps_verified_citation_but_is_unresolved(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    install_archive_replay(monkeypatch)
    def failed_thread(*args):
        raise archives.RequestException("403")

    monkeypatch.setattr(archives, "_archive_node", failed_thread)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])

    result = lore_citations.search_lore_citations(df, str(repo.working_tree_dir))

    assert result.at[0, "lore_revision_status"] == "unresolved"
    assert result.at[0, "lore_cited_link"].endswith(f"/all/{V3_PATCH}/")
    assert result.at[0, "lore_latest_link"] == ""


def test_malformed_thread_mbox_keeps_citation_unresolved(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    install_archive_replay(monkeypatch)

    @contextmanager
    def malformed_thread(*args):
        class Node:
            def get_mbox_by_msgid(self, message_id):
                return b"not a valid mbox thread"

        yield Node()

    monkeypatch.setattr(archives, "_archive_node", malformed_thread)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])

    result = lore_citations.search_lore_citations(df, str(repo.working_tree_dir))

    assert result.at[0, "lore_revision_status"] == "unresolved"
    assert result.at[0, "lore_cited_link"].endswith(f"/all/{V3_PATCH}/")
    assert result.at[0, "lore_latest_link"] == ""

def test_follows_single_patch_chain_without_a_shared_change_id(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    original = patch_series.thread_messages((FIXTURES / "lore-citation-v3.mbox").read_bytes())[V3_PATCH]
    diff = patch_series.message_patch(original)
    v4, v5 = "four@example.org", "five@example.org"
    ids = [V3_PATCH, v4, v5]
    messages = {}
    for i, mid in enumerate(ids):
        previous = f"Link to v{i+2}: https://lore.kernel.org/r/{ids[i-1]}\n" if i else ""
        messages[mid] = (f"From: Test <test@example.org>\nSubject: [PATCH v{i+3}] standalone\n"
                         f"Message-ID: <{mid}>\n\n{previous}\n{diff}").encode()
    @contextmanager
    def node(*args):
        class Node:
            def get_mbox_by_msgid(self, mid):
                return b"From mboxrd@z Thu Jan 1 00:00:00 1970\n" + messages[mid]
        yield Node()

    def search(query, *args):
        for old, new in zip(ids, ids[1:]):
            if old in query:
                return [{"subject": "[PATCH] standalone", "url": f"https://lore.kernel.org/r/{new}"}]
        return []

    monkeypatch.setattr(archives, "_archive_node", node)
    monkeypatch.setattr(archives, "_archive_message", lambda base, scope, mid, timeout: messages[mid])
    monkeypatch.setattr(archives, "_search_archive", search)
    monkeypatch.setattr(archives, "LORE_RATE_LIMIT_DELAY", 0)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])
    result = lore_citations.search_lore_citations(df, repo.working_tree_dir)
    assert result.at[0, "lore_revision_status"] == "unchanged"
    assert result.at[0, "lore_latest_link"].endswith(f"/{v5}/")


def test_incidental_reference_is_not_a_revision_link(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    modified = (FIXTURES / "lore-citation-v4.mbox").read_bytes().replace(
        b"X-Change-Id:", b"X-Other-Id:"
    ).replace(b"Link to v3:", b"Depends-on:")
    install_archive_replay(monkeypatch, modified)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])
    result = lore_citations.search_lore_citations(df, repo.working_tree_dir)
    assert result.at[0, "lore_revision_status"] == "no newer revision found"
    assert result.at[0, "lore_latest_series_link"] == ""

def test_search_failure_preserves_an_observed_revision(tmp_path, monkeypatch):
    repo, sha, _ = make_repo(tmp_path)
    install_archive_replay(monkeypatch)
    lookup = archives._search_archive
    def partial_search(query, *args):
        if "@" in query:
            raise RuntimeError("archive search failed")
        return lookup(query, *args)
    monkeypatch.setattr(archives, "_search_archive", partial_search)
    df = pd.DataFrame([{"sha": sha, "status": "Not Upstreamed"}])
    result = lore_citations.search_lore_citations(df, repo.working_tree_dir)
    assert result.at[0, "lore_revision_status"] == "changed candidate (search incomplete)"
    assert result.at[0, "lore_latest_link"].endswith(f"/{V4_PATCH}/")
