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
from types import SimpleNamespace

import pandas as pd
import pytest
from git import GitCommandError, Repo

from upstream_tracker import archives, cli, git_analysis, lore_citations, matching
from tests.test_bm25 import commit


@pytest.fixture
def archive_urls(monkeypatch):
    monkeypatch.setattr(archives, "LORE_BASE", "http://public-mirror.example")
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "http://internal-mirror.example")
    monkeypatch.setattr(archives, "INTERNAL_LORE_SCOPE", "all")
    monkeypatch.setattr(archives, "INTERNAL_LORE_LINK_BASE", "http://serenity.example/linux-patch-review/")


@pytest.fixture
def synchronous_metadata_pool(monkeypatch):
    class SynchronousPool:
        def __init__(self, _processes, initializer, initargs):
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def imap_unordered(self, worker, arguments):
            return map(worker, arguments)

    monkeypatch.setattr(git_analysis, "Pool", SynchronousPool)
    monkeypatch.setattr(git_analysis, "Repo", lambda path: SimpleNamespace(git=path))

    def fake_git(**methods):
        git = SimpleNamespace(**methods)
        git.working_dir = git
        return git

    return fake_git


@pytest.mark.parametrize("url", [
    "https://lore.kernel.org/all/patch@example.org/",
    "https://lore.kernel.org/r/patch@example.org",
    "https://lore.kernel.org/u-boot/patch%40example.org/",
    "https://patch.msgid.link/patch@example.org",
    "https://patchwork.ozlabs.org/project/uboot/patch/patch@example.org/",
    "http://public-mirror.example/all/patch@example.org/",
])
def test_posting_urls_share_citation_parser_and_accept_developer_link_formats(archive_urls, url):
    assert archives.posting_urls(f"Link: <{url}>\nLink: {url}") == [(url, "patch@example.org")]
    assert lore_citations._lore_urls(url) == [(url, "patch@example.org")]


@pytest.mark.parametrize("url", [
    "https://docs.example.invalid/datasheet.pdf",
    "https://untrusted.example/patch@example.org/",
    "https://lore.kernel.org/all/not-a-message/",
    "https://user@lore.kernel.org/all/patch@example.org/",
    "https://lore.kernel.org/all/patch@example.org/?redirect=1",
    "https://lore.kernel.org/all/patch@example.org/#fragment",
])
def test_nonposting_or_ambiguous_urls_do_not_suppress_archive_searches(archive_urls, url):
    assert archives.posting_urls(url) == []


@pytest.mark.parametrize("prefix", ["UPSTREAM:", "FROMLIST:"])
def test_developer_links_seed_independent_archive_fields_and_skip_searches(archive_urls, prefix, monkeypatch,
                                                                           synchronous_metadata_pool):
    public = "https://patch.msgid.link/public@example.org"
    internal = "http://internal-mirror.example/all/internal@example.org/"
    body = f"{prefix} fix\n\nhttps://lore.kernel.org/all/incidental@example.org/\nLink: {public}\nLink: {internal}\n"
    git = synchronous_metadata_pool(show=lambda *_: body)
    df = pd.DataFrame([{"sha": "local", "headline": prefix + " fix", "status": "+"}])
    result = git_analysis.extract_downstream_metadata(df, git, "upstream")
    assert result.loc[0, "lore_link"] == public
    assert result.loc[0, "internal_lore_link"] == "http://serenity.example/linux-patch-review/internal@example.org/"
    assert result.loc[0, "status"] == "+"
    result["status"] = "Not Upstreamed"
    assert archives._archive_targets(result, archives.LORE_COLUMNS).empty
    assert archives._archive_targets(result, archives.INTERNAL_LORE_COLUMNS).empty
    monkeypatch.setattr(archives, "_archive_ready", lambda *_: pytest.fail("unexpected archive search"))
    monkeypatch.setattr(archives.b4_dig, "available", lambda: pytest.fail("unexpected b4 lookup"))
    archives.search_b4_for_patches(result)
    archives.search_b4_for_patches(result, internal=True)
    archives.search_lore_for_patches(result, ".")
    archives.search_internal_lore_for_patches(result, "fork")


def test_links_preserve_earlier_metadata_and_do_not_hide_missing_internal_evidence(archive_urls,
                                                                                    synchronous_metadata_pool):
    body = "FROMLIST: fix\n\nLink: https://lore.kernel.org/all/new@example.org/\n"
    df = pd.DataFrame([{
        "sha": "local", "headline": "FROMLIST: fix", "status": "-",
        "lore_link": "https://lore.kernel.org/all/original@example.org/",
        "lore_subject": "[PATCH v2 1/2] original", "lore_series_id": "cover@example.org",
    }])
    original = df.copy()
    git_analysis.extract_downstream_metadata(df, synchronous_metadata_pool(show=lambda *_: body), "upstream")
    pd.testing.assert_frame_equal(df, original)
    df["status"] = "Not Upstreamed"
    assert archives._archive_targets(df, archives.LORE_COLUMNS).empty
    assert len(archives._archive_targets(df, archives.INTERNAL_LORE_COLUMNS)) == 1


def test_bare_posting_link_is_supported_only_without_link_trailers(archive_urls, synchronous_metadata_pool):
    url = "https://lore.kernel.org/all/patch@example.org/"
    bodies = {
        "bare": f"UPSTREAM: fix\n\n{url}\n",
        "datasheet": f"FROMLIST: fix\n\n{url}\nLink: https://docs.example.invalid/datasheet.pdf\n",
        "plain": f"fix\n\nLink: {url}\n",
    }
    df = pd.DataFrame([
        {"sha": sha, "headline": body.splitlines()[0], "status": "+"}
        for sha, body in bodies.items()
    ])
    git_analysis.extract_downstream_metadata(
        df, synchronous_metadata_pool(show=lambda sha, *_: bodies[sha]), "upstream"
    )
    assert df.loc[0, "lore_link"] == url
    assert df.loc[1:, "lore_link"].isna().all()


@pytest.mark.parametrize("reference", ["commit {sha} upstream.", "upstream {sha} commit"])
@pytest.mark.parametrize("status", ["+", "-"])
def test_explicit_upstream_sha_precedes_headline_matching_and_survives_tag_verification(tmp_path, reference, status, monkeypatch):
    monkeypatch.setattr(git_analysis, "cpu_count", lambda: 2)
    repo = Repo.init(tmp_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test")
        config.set_value("user", "email", "test@example.invalid")
    base = commit(repo, "base", "base\n", "base")
    repo.create_tag("old", ref=base.hexsha)
    upstream = commit(repo, "upstream", "fix\n", "fix")
    repo.create_head("upstream")
    repo.create_head("fork", base.hexsha).checkout()
    downstream = commit(repo, "downstream", "adapted\n", "UPSTREAM: fix", reference.format(sha=upstream.hexsha))
    df = pd.DataFrame([{"sha": downstream.hexsha, "headline": "UPSTREAM: fix", "status": status}])
    git_analysis.extract_downstream_metadata(df, repo.git, "upstream")
    assert df.loc[0, "status"] == upstream.hexsha
    monkeypatch.setattr(matching, "Pool", lambda *_args, **_kwargs: pytest.fail("explicit SHA must skip headline matching"))
    df = matching.find_headline_matches(df, repo.git, "fork", "upstream")
    assert df.loc[0, "status"] == upstream.hexsha
    df = git_analysis.check_upstream_in_tag(df, "old", repo.git, "upstream", "fork")
    assert df.loc[0, "status"] == f"Upstream not in {repo.git.describe('old', always=True)}"


def test_downstream_metadata_process_pool_handles_mixed_rows(tmp_path, monkeypatch, capfd, archive_urls):
    monkeypatch.setattr(git_analysis, "cpu_count", lambda: 2)
    repo = Repo.init(tmp_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test")
        config.set_value("user", "email", "test@example.invalid")

    base = commit(repo, "base", "base\n", "base")
    upstream = commit(repo, "upstream", "upstream\n", "upstream")
    repo.create_head("upstream")
    repo.create_head("fork", base.hexsha).checkout()

    existing_link = "https://lore.kernel.org/all/existing@example.org/"
    replacement_link = "https://lore.kernel.org/all/replacement@example.org/"
    new_link = "https://lore.kernel.org/all/new-process@example.org/"
    existing = commit(repo, "existing", "existing\n", "UPSTREAM: existing", f"Link: {replacement_link}\n")
    new = commit(repo, "new", "new\n", "FROMLIST: new", f"Link: {new_link}\n")
    explicit = commit(repo, "explicit", "explicit\n", "UPSTREAM: explicit",
                      f"commit {upstream.hexsha} upstream.\n")
    unavailable_sha = "f" * 40
    backport = commit(repo, "backport", "backport\n", "UPSTREAM: backport",
                      f"commit {unavailable_sha} upstream.\n")
    failed_sha = "metadata-show-missing"
    skipped_sha = "metadata-nontarget-missing"

    frame = pd.DataFrame([
        {"sha": existing.hexsha, "headline": "UPSTREAM: existing", "status": "+", "lore_link": existing_link},
        {"sha": new.hexsha, "headline": "FROMLIST: new", "status": "+"},
        {"sha": explicit.hexsha, "headline": "UPSTREAM: explicit", "status": "+"},
        {"sha": backport.hexsha, "headline": "UPSTREAM: backport", "status": "+"},
        {"sha": failed_sha, "headline": "UPSTREAM: failed show", "status": "+"},
        {"sha": skipped_sha, "headline": "ordinary commit", "status": "-"},
    ], index=pd.Index([2, 5, 9, 14, 20, 27]))

    pid_file = tmp_path / "metadata-worker-pids"
    initialize_worker = git_analysis.initialize_git_worker

    def record_worker_pid(repo_path):
        initialize_worker(repo_path)
        with pid_file.open("a") as output:
            output.write(f"{os.getpid()}\n")

    monkeypatch.setattr(git_analysis, "initialize_git_worker", record_worker_pid)
    git_analysis.extract_downstream_metadata(frame, repo.git, "upstream")

    assert frame.at[2, "lore_link"] == existing_link
    assert frame.at[5, "lore_link"] == new_link
    assert frame.at[9, "status"] == upstream.hexsha
    assert frame.at[14, "status"] == "+"
    assert frame.at[14, "backport sha"] == unavailable_sha
    assert frame.at[20, "status"] == "+"
    assert pd.isna(frame.at[20, "lore_link"])
    assert frame.at[27, "status"] == "-"
    assert pd.isna(frame.at[27, "lore_link"])

    worker_pids = {int(pid) for pid in pid_file.read_text().splitlines()}
    assert worker_pids and os.getpid() not in worker_pids
    captured = capfd.readouterr()
    assert f"Failed to read commit {failed_sha}" in captured.err
    assert skipped_sha not in captured.err


@pytest.mark.parametrize("failure", ["non-ancestor", "unavailable"])
def test_unmerged_sha_is_retained_without_claiming_upstream_status(failure, synchronous_metadata_pool):
    sha = "a" * 40
    def merge_base(*_):
        if failure == "unavailable":
            raise GitCommandError("git merge-base", 128)
        return "b" * 40

    git = synchronous_metadata_pool(show=lambda *_: f"fix\n\ncommit {sha} upstream.\n", merge_base=merge_base)
    df = pd.DataFrame([{"sha": "local", "headline": "fix", "status": "+"}])
    git_analysis.extract_downstream_metadata(df, git, "upstream")
    assert df.loc[0, "status"] == "+"
    assert df.loc[0, "backport sha"] == sha


def test_downstream_metadata_replaces_sha_pass_before_headline_matching():
    assert cli.PASSES[1:3] == [
        ("Downstream Metadata", cli.run_downstream_metadata),
        ("Headline Matching", cli.run_headline_matching),
    ]
    assert len(cli.PASSES) == 12


def test_empty_cherry_output_needs_no_metadata_reads():
    frame = pd.DataFrame({"sha": [], "headline": [], "status": []})
    git = SimpleNamespace(show=lambda *_: pytest.fail("unexpected commit read"))
    assert git_analysis.extract_downstream_metadata(frame, git, "upstream") is frame
