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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from upstream_tracker import main


def make_inputs(tmp_path, old_rows=None, new_rows=None):
    old = tmp_path / "old.xlsx"
    new = tmp_path / "new.xlsx"
    pd.DataFrame(old_rows or [{"sha": "a", "headline": "old", "status": "Reviewed"}]).to_excel(old, index=False)
    pd.DataFrame(new_rows or [{"sha": "a", "headline": "old", "status": ""}]).to_excel(new, index=False)
    return old, new


def test_merge_refuses_to_overwrite_without_force(tmp_path):
    old, new = make_inputs(tmp_path)
    output = tmp_path / "result.xlsx"
    output.write_text("keep this")

    with pytest.raises(SystemExit):
        main(["merge-reports", str(old), str(new), "--output", str(output)])

    assert output.read_text() == "keep this"


def test_merge_force_overwrites_existing_output(tmp_path):
    old, new = make_inputs(tmp_path)
    output = tmp_path / "result.xlsx"
    output.write_text("replace this")

    main(["merge-reports", str(old), str(new), "--output", str(output), "--force"])

    assert pd.read_excel(output).loc[0, "status"] == "Reviewed"


def test_merge_rejects_output_input_path_even_with_force(tmp_path):
    old, new = make_inputs(tmp_path)
    before = old.read_bytes()

    with pytest.raises(SystemExit):
        main(["merge-reports", str(old), str(new), "--output", str(old), "--force"])

    assert old.read_bytes() == before


def test_merge_rejects_hard_link_to_input_even_with_force(tmp_path):
    old, new = make_inputs(tmp_path)
    output = tmp_path / "linked.xlsx"
    os.link(old, output)

    with pytest.raises(SystemExit):
        main(["merge-reports", str(old), str(new), "--output", str(output), "--force"])

    assert old.read_bytes() == output.read_bytes()


@pytest.mark.parametrize("broken", [False, True])
def test_merge_rejects_output_symlink_even_with_force(tmp_path, broken):
    old, new = make_inputs(tmp_path)
    target = tmp_path / "target.xlsx"
    output = tmp_path / "linked.xlsx"
    if not broken:
        target.write_text("keep this")
    output.symlink_to(target)

    with pytest.raises(SystemExit):
        main(["merge-reports", str(old), str(new), "--output", str(output), "--force"])

    assert output.is_symlink()
    if not broken:
        assert target.read_text() == "keep this"
    else:
        assert not target.exists()


def test_merge_preserves_blank_classifications_and_new_column_values(tmp_path):
    old, new = make_inputs(
        tmp_path,
        old_rows=[{"sha": "a", "headline": "existing", "status": "Reviewed", "extra": "keep"}],
        new_rows=[
            {"sha": "a", "headline": "existing", "status": "", "lore_link": "https://example.test/a", "type": "Code"},
            {"sha": "b", "headline": "new", "status": "New", "lore_link": "https://example.test/b", "type": "DT"},
        ],
    )
    output = tmp_path / "result.xlsx"

    main(["merge-reports", str(old), str(new), "--output", str(output)])

    result = pd.read_excel(output).set_index("sha")
    assert result.loc["a", "status"] == "Reviewed"
    assert result.loc["a", "extra"] == "keep"
    assert result.loc["a", "lore_link"] == "https://example.test/a"
    assert result.loc["a", "type"] == "Code"
    assert result.loc["b", "lore_link"] == "https://example.test/b"
    assert result.loc["b", "type"] == "DT"


def test_merge_keeps_existing_classification_when_new_values_are_blank(tmp_path):
    old, new = make_inputs(
        tmp_path,
        old_rows=[{"sha": "a", "headline": "existing", "status": "Reviewed", "type": "Code", "component": "Example Team", "lore_link": "https://archive.example/msg", "lore_subject": "Existing subject", "lore_match_score": 90}],
        new_rows=[{"sha": "a", "headline": "existing", "status": "", "type": "", "component": "", "lore_link": "", "lore_subject": "", "lore_match_score": 0}],
    )
    output = tmp_path / "result.xlsx"

    main(["merge-reports", str(old), str(new), "--output", str(output)])

    result = pd.read_excel(output).iloc[0]
    assert result["type"] == "Code"
    assert result["component"] == "Example Team"
    assert result["lore_link"] == "https://archive.example/msg"
    assert result["lore_subject"] == "Existing subject"
    assert result["lore_match_score"] == 90


def test_merge_accepts_zero_score_with_new_lore_url(tmp_path):
    old, new = make_inputs(
        tmp_path,
        old_rows=[{"sha": "a", "headline": "existing", "status": "Reviewed", "lore_link": "https://archive.example/old", "lore_subject": "Old subject", "lore_match_score": 85}],
        new_rows=[{"sha": "a", "headline": "existing", "status": "Reviewed", "lore_link": "https://archive.example/new", "lore_subject": "New subject", "lore_match_score": 0}],
    )
    output = tmp_path / "result.xlsx"

    main(["merge-reports", str(old), str(new), "--output", str(output)])

    result = pd.read_excel(output).iloc[0]
    assert result["lore_link"] == "https://archive.example/new"
    assert result["lore_subject"] == "New subject"
    assert result["lore_match_score"] == 0


@pytest.mark.parametrize("unchanged", [False, True])
def test_merge_preserves_old_match_metadata_when_link_is_blank_or_unchanged(tmp_path, unchanged):
    old, new = make_inputs(
        tmp_path,
        old_rows=[{
            "sha": "a", "headline": "existing", "status": "Reviewed",
            "lore_link": "https://archive.example/old", "lore_subject": "Old public",
            "lore_sender": "Old public sender", "lore_match_score": 88,
            "internal_lore_link": "https://internal.example/old",
            "internal_lore_subject": "Old internal", "internal_lore_sender": "Sender",
            "internal_lore_series_link": "https://internal.example/cover",
            "internal_lore_series_subject": "Old cover",
        }],
        new_rows=[{
            "sha": "a", "headline": "existing", "status": "Reviewed",
            "lore_link": "https://archive.example/old" if unchanged else "",
            "lore_subject": None, "lore_sender": None, "lore_match_score": None,
            "internal_lore_link": "https://internal.example/old" if unchanged else "",
            "internal_lore_subject": None,
            "internal_lore_sender": None, "internal_lore_series_link": None,
            "internal_lore_series_subject": None,
        }],
    )
    output = tmp_path / "result.xlsx"

    main(["merge-reports", str(old), str(new), "--output", str(output)])

    result = pd.read_excel(output).iloc[0]
    assert result["lore_link"] == "https://archive.example/old"
    assert result["lore_subject"] == "Old public"
    assert result["lore_sender"] == "Old public sender"
    assert result["lore_match_score"] == 88
    assert result["internal_lore_link"] == "https://internal.example/old"
    assert result["internal_lore_subject"] == "Old internal"
    assert result["internal_lore_sender"] == "Sender"
    assert result["internal_lore_series_link"] == "https://internal.example/cover"
    assert result["internal_lore_series_subject"] == "Old cover"


def test_merge_updates_and_clears_public_sender_with_changed_link(tmp_path):
    old, new = make_inputs(
        tmp_path,
        old_rows=[
            {
                "sha": "a", "headline": "existing", "status": "Reviewed",
                "lore_link": "https://archive.example/old-a", "lore_subject": "Old public A",
                "lore_sender": "Sender A", "lore_match_score": 88,
                "internal_lore_link": "https://internal.example/old-a",
                "internal_lore_subject": "Old internal", "internal_lore_sender": "Old internal sender",
                "internal_lore_series_link": "https://internal.example/cover",
                "internal_lore_series_subject": "Old cover",
            },
            {
                "sha": "b", "headline": "existing", "status": "Reviewed",
                "lore_link": "https://archive.example/old-b", "lore_subject": "Old public B",
                "lore_sender": "Sender B", "lore_match_score": 80,
            },
        ],
        new_rows=[
            {
                "sha": "a", "headline": "existing", "status": "Reviewed",
                "lore_link": "https://archive.example/new-a", "lore_subject": None,
                "lore_sender": "New sender A", "lore_match_score": None,
                "internal_lore_link": "https://internal.example/new-a",
                "internal_lore_subject": None, "internal_lore_sender": None,
                "internal_lore_series_link": None, "internal_lore_series_subject": None,
            },
            {
                "sha": "b", "headline": "existing", "status": "Reviewed",
                "lore_link": "https://archive.example/new-b", "lore_subject": None,
                "lore_sender": None, "lore_match_score": None,
            },
        ],
    )
    output = tmp_path / "result.xlsx"

    main(["merge-reports", str(old), str(new), "--output", str(output)])

    result = pd.read_excel(output).set_index("sha")
    assert result.loc["a", "lore_link"] == "https://archive.example/new-a"
    assert result.loc["a", "lore_sender"] == "New sender A"
    assert pd.isna(result.loc["a", "lore_subject"])
    assert pd.isna(result.loc["a", "lore_match_score"])
    assert result.loc["b", "lore_link"] == "https://archive.example/new-b"
    assert pd.isna(result.loc["b", "lore_sender"])
    assert result.loc["a", "internal_lore_link"] == "https://internal.example/new-a"
    for field in ("internal_lore_subject", "internal_lore_sender", "internal_lore_series_link", "internal_lore_series_subject"):
        assert pd.isna(result.loc["a", field])


@pytest.mark.parametrize(
    ("new_link", "new_match_score", "expected_match_score"),
    [("", None, None), ("https://archive.example/new", 0, 0)],
)
def test_merge_keeps_missing_scores_blank_and_copies_real_zero(tmp_path, new_link, new_match_score, expected_match_score):
    old, new = make_inputs(
        tmp_path,
        old_rows=[{"sha": "a", "headline": "existing", "status": "Reviewed"}],
        new_rows=[{
            "sha": "a", "headline": "existing", "status": "Reviewed",
            "score": None, "lore_link": new_link, "lore_match_score": new_match_score,
        }],
    )
    output = tmp_path / "result.xlsx"

    main(["merge-reports", str(old), str(new), "--output", str(output)])

    result = pd.read_excel(output).iloc[0]
    assert pd.isna(result["score"])
    if expected_match_score is None:
        assert pd.isna(result["lore_match_score"])
    else:
        assert result["lore_match_score"] == 0


def test_workbook_commands_run_outside_git(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [{"sha": "a", "headline": "still downstream", "status": "Not Upstreamed"}]
    pd.DataFrame(rows).to_excel("old.xlsx", index=False)
    pd.DataFrame(rows).to_excel("new.xlsx", index=False)

    assert main(["merge-reports", "old.xlsx", "new.xlsx"]) is None
    assert main(["series-report"]) == 0
    assert pd.read_excel("series.xlsx")["Title"].tolist() == ["still downstream"]


def test_merge_updates_or_clears_series_evidence_with_its_matched_link(tmp_path):
    public_link = "https://archive.example/list/patch@example.org/"
    fields = ("lore_series_id", "lore_series_link", "lore_series_subject")
    existing = dict(zip(fields, ("old@example.org", "https://archive.example/old/", "Old series")))
    fresh = dict(zip(fields, ("new@example.org", "https://archive.example/new/", "New series")))
    blank = dict.fromkeys(fields)
    output = tmp_path / "merged.xlsx"
    old, new = make_inputs(
        tmp_path,
        old_rows=[{"sha": sha, "headline": sha, "lore_link": public_link, **existing} for sha in "abc"],
        new_rows=[
            {"sha": "a", "lore_link": public_link, **fresh},
            {"sha": "b", "lore_link": public_link, **blank},
            {"sha": "c", "lore_link": None, **blank},
        ],
    )

    main(["merge-reports", str(old), str(new), "--output", str(output)])
    result = pd.read_excel(output).set_index("sha")
    assert result.loc["a", list(fields)].to_dict() == fresh
    assert result.loc["b", list(fields)].isna().all()
    assert result.loc["c", list(fields)].to_dict() == existing


def test_merge_refreshes_and_clears_lore_revision_fields(tmp_path):
    old, new = make_inputs(
        tmp_path,
        old_rows=[{
            "sha": "a", "headline": "existing", "status": "Reviewed",
            "lore_cited_link": "old-citation", "lore_revision_status": "changed",
            "lore_latest_link": "stale-candidate", "lore_latest_subject": "stale subject",
            "lore_latest_series_link": "stale-cover",
            "extra": "preserve",
        }],
        new_rows=[{
            "sha": "a", "headline": "existing", "status": "Reviewed",
            "lore_cited_link": "verified-citation", "lore_revision_status": "unresolved",
            "lore_latest_link": "", "lore_latest_subject": "", "lore_latest_series_link": "",
        }],
    )
    output = tmp_path / "result.xlsx"

    main(["merge-reports", str(old), str(new), "--output", str(output)])

    result = pd.read_excel(output).loc[0]
    assert result["lore_cited_link"] == "verified-citation"
    assert result["lore_revision_status"] == "unresolved"
    assert pd.isna(result["lore_latest_link"])
    assert pd.isna(result["lore_latest_subject"])
    assert pd.isna(result["lore_latest_series_link"])
    assert result["extra"] == "preserve"
