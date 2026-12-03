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

import pandas as pd
import pytest

from upstream_tracker import cli, pass_summary


def test_snapshot_counts_statuses_and_vendor_agnostic_groups_without_changing_data():
    frame = pd.DataFrame([
        {"headline": "UPSTREAM: first", "status": "a" * 40, "lore_link": "https://lore.example/a"},
        {"headline": "UPSTREAM: outside tag", "status": "Upstream not in v1", "type": "Fix", "component": "UART"},
        {"headline": "FROMLIST: posted", "status": "+", "lore_link": "https://lore.example/b", "type": "Fix", "component": "Unknown"},
        {"headline": "PENDING: private", "status": "Not Upstreamed", "internal_lore_link": "https://internal.example/c"},
        {"headline": "ACME: downstream", "status": "+", "type": "unknown", "component": "UART"},
        {"headline": "plain headline", "status": "-"},
        {"headline": None, "status": "Upstreamed"},
        {"headline": "plain exact match", "status": "Headline match"},
    ])
    original = frame.copy(deep=True)
    counts = pass_summary.snapshot(frame)
    assert counts.loc["UPSTREAM", ["Total", "Upstream matched", "Outside tag", "Outstanding"]].tolist() == [2, 2, 1, 1]
    assert counts.loc["FROMLIST", ["Outstanding", "No public", "No internal", "AI unclassified"]].tolist() == [1, 0, 1, 1]
    assert counts.loc["PENDING", ["No public", "No internal"]].tolist() == [1, 0]
    assert counts.loc["Others", ["Total", "Outstanding"]].tolist() == [4, 1]
    assert counts.sum()[["Total", "Upstream matched", "Outstanding", "No public", "No internal", "AI unclassified"]].tolist() == [8, 5, 4, 3, 3, 3]
    assert counts.sum()[[f"Remaining {group}" for group in pass_summary.PREFIXES]].tolist() == [1, 2, 0, 1]
    pd.testing.assert_frame_equal(frame, original)


def test_remaining_groups_follow_evidence_without_rewriting_original_subjects():
    frame = pd.DataFrame([
        {"headline": "PENDING: outside tag", "status": "Upstream not in v1"},
        {"headline": "ACME: posted", "status": "+", "internal_lore_link": "https://internal.example/a"},
        {"headline": "PENDING: suggestion only", "status": "+", "advisory_bm25_candidates": '[{"sha": "candidate"}]'},
        {"headline": "UPSTREAM: posting only", "status": "+", "lore_link": "https://lore.example/a"},
        {"headline": "FROMLIST: missing link", "status": "+"},
    ])
    original = frame.copy(deep=True)
    totals = pass_summary.snapshot(frame).sum()
    assert totals[[f"Remaining {group}" for group in pass_summary.PREFIXES]].tolist() == [1, 3, 1, 0]
    assert totals["Outstanding"] == 5
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("name, changes, expected", [
    ("Git Cherry", {}, "Commits checked: 1\nAlready upstream: 0"),
    ("Headline Matching", {"status": "Headline match"}, "Headline matches found: 1"),
    ("Advisory Candidates", {"advisory_bm25_candidates": '[{"sha": "candidate"}]'}, "Patches with relevant candidates: 1"),
    ("AI Classification", {"type": "Fix", "component": "UART"}, "Classified: 1\nCould not classify: 0"),
    ("Author Extraction", {"author": "Developer", "owner": "Maintainer"}, "Authors identified: 1\nOwners identified: 1"),
    ("Tag Verification", {"status": "Upstream not in v1"}, "Upstream commits missing from the selected tag: 1"),
    ("Lore Citation Verification", {"lore_cited_link": "https://lore.example/a", "lore_revision_status": "unchanged"}, "Cited patches confirmed: 1\nPosting versions checked: 1\nCould not check posting versions: 0"),
])
def test_pass_specific_results(name, changes, expected, capsys):
    frame = pd.DataFrame({"headline": ["PENDING: fix"], "status": ["+"]}, index=pd.Index([7]))
    before = pass_summary.snapshot(frame)
    for column, value in changes.items():
        frame.loc[7, column] = value
    pass_summary.print_summary(before, frame, name)
    output = capsys.readouterr().out
    assert expected in output
    assert "Remaining:" in output
    assert "net changes" not in output and "Breakdown" not in output
    if name == "Advisory Candidates":
        assert "not confirmed upstream matches" in output
        assert "Remaining: 1" in output


def test_metadata_reports_subject_counts_separately_from_matches_and_links(capsys):
    frame = pd.DataFrame([
        {"headline": "UPSTREAM: fix", "status": "-"},
        {"headline": "FROMLIST: fix", "status": "+"},
        {"headline": "PENDING: fix", "status": "+"},
        {"headline": "ACME: fix", "status": "+"},
    ])
    before = pass_summary.snapshot(frame)
    frame.loc[0, "status"] = "a" * 40
    frame.loc[1, "lore_link"] = "https://lore.example/a"
    pass_summary.print_summary(before, frame, "Downstream Metadata")
    output = capsys.readouterr().out
    assert "UPSTREAM found: 1\nFROMLIST found: 1\nPENDING: 1\nOthers: 1" in output
    assert "Upstream commit references confirmed: 1" in output
    assert "Additional commits found upstream: 0" in output
    assert "Public posting links found: 1 (FROMLIST: 1)" in output
    assert "Remaining: 3\n  FROMLIST: 1\n  PENDING: 1\n  Others: 1" in output
    assert "ACME" not in output


@pytest.mark.parametrize("name, source", [
    ("Public b4 Dig", "public"), ("Lore Search", "public"),
    ("Internal b4 Dig", "internal"), ("Internal Lore Search", "internal"),
])
def test_archive_pass_counts_new_links_and_original_pending_promotions(name, source, capsys):
    frame = pd.DataFrame([
        {"headline": "PENDING: upstream", "status": "a" * 40, "lore_link": "https://lore.example/upstream"},
        {"headline": "PENDING: already posted", "status": "Not Upstreamed", "lore_link": "https://lore.example/a", "internal_lore_link": "https://internal.example/a"},
        {"headline": "PENDING: newly posted", "status": "Not Upstreamed"},
        {"headline": "PENDING: second archive", "status": "Not Upstreamed", "lore_link" if source == "internal" else "internal_lore_link": "https://other.example/b"},
        {"headline": "PENDING: not found", "status": "Not Upstreamed"},
        {"headline": "ACME: not found", "status": "Not Upstreamed"},
    ])
    before = pass_summary.snapshot(frame)
    column = "internal_lore_link" if source == "internal" else "lore_link"
    frame.loc[2:3, column] = ["https://archive.example/new", "https://archive.example/other"]
    pass_summary.print_summary(before, frame, name)
    output = capsys.readouterr().out
    assert f"New {source} mailing-list matches: 2" in output
    assert f"Still missing a {source} link: 2" in output
    assert "Original PENDING commits: 5" in output
    assert "Found upstream: 1" in output
    assert "Posting found, not confirmed upstream: 3 (1 more this pass)" in output
    assert "Neither found yet: 1" in output
    assert "Remaining: 5\n  FROMLIST: 3\n  PENDING: 1\n  Others: 1" in output


def test_classification_counts_unknown_and_missing_labels_only_for_remaining_commits(capsys):
    frame = pd.DataFrame([
        {"headline": "fix", "status": "-", "type": "Fix", "component": "UART"},
        {"headline": "PENDING: classified", "status": "+", "type": "Fix", "component": "UART"},
        {"headline": "PENDING: unknown", "status": "+", "type": "Fix", "component": "Unknown"},
        {"headline": "PENDING: missing", "status": "Upstream not in v1"},
    ])
    pass_summary.print_summary(pass_summary.snapshot(frame), frame, "AI Classification")
    assert "Classified: 1\nCould not classify: 2" in capsys.readouterr().out


@pytest.mark.parametrize("name", [name for name, _ in cli.PASSES])
def test_empty_passes_have_no_remaining_work(name, capsys):
    empty = pass_summary.snapshot(None)
    frame = pd.DataFrame({"sha": [], "headline": [], "status": []})
    assert empty.equals(pass_summary.snapshot(frame))
    pass_summary.print_summary(empty, frame, name)
    assert "Remaining: 0" in capsys.readouterr().out


def test_status_normalization_does_not_create_new_matches(capsys):
    frame = pd.DataFrame({"status": ["+", "-"], "headline": [None, "plain"]})
    before = pass_summary.snapshot(frame)
    frame["status"] = frame["status"].replace({"+": "Not Upstreamed", "-": "Upstreamed"})
    pass_summary.print_summary(before, frame, "Public b4 Dig")
    output = capsys.readouterr().out
    assert "New public mailing-list matches: 0" in output
    assert "Remaining: 1" in output
