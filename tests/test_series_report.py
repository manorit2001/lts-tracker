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

from upstream_tracker import archives, main, series_report


@pytest.fixture(autouse=True)
def offline_message_lookup(monkeypatch):
    def unavailable(*_args):
        raise OSError("offline test archive")
    monkeypatch.setattr(archives, "_archive_message", unavailable)


def test_convert_writes_empty_series_workbook_with_columns(tmp_path):
    source = tmp_path / "commits.xlsx"
    output = tmp_path / "series.xlsx"
    pd.DataFrame([{
        "sha": "a", "headline": "already upstreamed", "status": "Upstreamed",
    }]).to_excel(source, index=False)

    series_report.convert_to_series(source, output)

    result = pd.read_excel(output)
    assert result.empty
    assert list(result.columns) == series_report.COLUMN_ORDER


def test_series_report_requires_force_to_replace_an_existing_output(tmp_path):
    source = tmp_path / "commits.xlsx"
    output = tmp_path / "series.xlsx"
    pd.DataFrame({"sha": ["a"], "status": ["Not Upstreamed"]}).to_excel(source, index=False)
    output.write_bytes(b"existing notes")
    args = ["series-report", "-i", str(source), "-o", str(output)]

    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert output.read_bytes() == b"existing notes"
    assert main([*args, "--force"]) == 0
    assert len(pd.read_excel(output)) == 1


@pytest.mark.parametrize("alias", ["same path", "hard link", "symlink"])
def test_series_report_never_overwrites_input_even_with_force(tmp_path, alias):
    source = tmp_path / "commits.xlsx"
    source.write_bytes(b"input")
    output = tmp_path / "series.xlsx"
    if alias == "hard link":
        output.hardlink_to(source)
    elif alias == "symlink":
        output.symlink_to(source)
    else:
        output = source

    with pytest.raises(SystemExit, match="2"):
        main(["series-report", "-i", str(source), "-o", str(output), "--force"])
    assert source.read_bytes() == b"input"


def test_series_count_only_includes_filtered_commits(tmp_path, capsys):
    source = tmp_path / "commits.xlsx"
    output = tmp_path / "series.xlsx"
    statuses = ["Not Upstreamed", "Upstream not in v6.0", "Headline match", "Upstreamed", None]
    pd.DataFrame({
        "sha": ["a", "b", "c", "d", "e"],
        "status": statuses,
        "lore_series_id": "cover@example.org",
    }).to_excel(source, index=False)

    series_report.convert_to_series(source, output)

    report = pd.read_excel(output)
    assert report["Outstanding Commits"].tolist() == [2]
    assert report["Commits"].tolist() == ["a, b"]
    assert "excluded 3 with other statuses" in capsys.readouterr().out


def test_report_prefers_internal_ids_and_groups_by_id_not_link(tmp_path):
    source = tmp_path / "commits.xlsx"
    output = tmp_path / "series.xlsx"
    public_link = "https://archive.example/list/cover@example.org/"
    mirror_link = "https://mirror.example/all/cover@example.org/"
    rows = [
        {"sha": "a", "lore_series_id": "cover@example.org", "lore_series_link": public_link,
         "lore_series_subject": "[PATCH 0/3] Shared title"},
        {"sha": "b", "internal_lore_series_id": "cover@example.org", "internal_lore_series_link": mirror_link},
        {"sha": "c", "lore_series_id": "reroll@example.org", "lore_series_link": public_link},
        {"sha": "d", "lore_series_link": public_link},
        {"sha": "e", "lore_series_id": "cover@example.org", "internal_lore_series_id": "reroll@example.org"},
    ]
    pd.DataFrame(rows).assign(status="Not Upstreamed").to_excel(source, index=False)

    assert main(["series-report", "-i", str(source), "-o", str(output)]) == 0

    report = pd.read_excel(output).set_index("Commits")
    assert report["Outstanding Commits"].to_dict() == {"a, b": 2, "c, e": 2, "d": 1}
    assert report.loc["a, b", "Series Link"] == mirror_link
    assert report.loc["a, b", "Title"] == "Shared title"
    assert pd.isna(report.loc["d", "Series Link"])


def test_series_resolution_is_automatic_and_preserves_input_and_known_ids(tmp_path, monkeypatch, capsys):
    source, resolved = (tmp_path / name for name in ("commits.xlsx", "resolved.xlsx"))
    rows = [
        {"sha": "a", "headline": "first", "lore_link": "https://lore.kernel.org/all/a@example.org/",
         "lore_subject": "[releaseU26.01][PATCHv2 1/2] first"},
        {"sha": "b", "headline": "second", "lore_link": "https://lore.kernel.org/all/b@example.org/",
         "lore_subject": "[releaseU26.01][PATCHv2 2/2] second"},
        {"sha": "c", "headline": "known", "lore_series_id": "known@example.org",
         "lore_link": "https://lore.kernel.org/all/c@example.org/", "lore_subject": "[PATCH 1/2] known"},
        {"sha": "d", "headline": "done", "lore_link": "https://lore.kernel.org/all/d@example.org/",
         "lore_subject": "[PATCH 1/2] done", "status": "Upstreamed"},
        {"sha": "e", "headline": "single", "lore_link": "https://lore.kernel.org/all/e@example.org/",
         "lore_subject": "[PATCH] single"},
    ]
    frame = pd.DataFrame(rows)
    frame["status"] = frame["status"].fillna("Not Upstreamed")
    frame.to_excel(source, index=False)
    original = source.read_bytes()
    calls = []

    def lookup(message_id, subject, base, scope, *, strict):
        assert strict
        calls.append(message_id)
        return "cover@example.org", "http://mirror.example/all/cover@example.org/", "[PATCH v2 0/2] Feature"

    monkeypatch.setattr(archives, "LORE_BASE", "http://mirror.example")
    monkeypatch.setattr(archives, "_series_for_match", lookup)
    args = ["series-report", "-i", str(source), "-o"]
    assert main([*args, str(resolved)]) == 0
    assert calls == ["a@example.org", "b@example.org"]
    report = pd.read_excel(resolved).set_index("Commits")
    assert report["Outstanding Commits"].to_dict() == {"a, b": 2, "c": 1, "e": 1}
    assert report.loc["a, b", "Series Link"] == "https://lore.kernel.org/all/cover@example.org/"
    assert source.read_bytes() == original
    assert "Series resolution: 2 resolved" in capsys.readouterr().out


def test_series_resolution_separates_not_found_from_service_failures(tmp_path, monkeypatch, capsys):
    source, output = tmp_path / "commits.xlsx", tmp_path / "series.xlsx"
    pd.DataFrame({
        "sha": ["a", "b"], "headline": ["missing", "failed"], "status": "Not Upstreamed",
        "lore_link": ["https://lore.kernel.org/all/a@example.org/", "https://lore.kernel.org/all/b@example.org/"],
        "lore_subject": "[PATCH 1/2] change",
    }).to_excel(source, index=False)

    def lookup(message_id, *args, **kwargs):
        error = archives.RequestException("not found" if message_id == "a@example.org" else "backend timed out")
        if message_id == "a@example.org":
            from requests import Response
            error.response = Response()
            error.response.status_code = 404
        raise error

    monkeypatch.setattr(archives, "LORE_BASE", "http://mirror.example")
    monkeypatch.setattr(archives, "_series_for_match", lookup)
    assert main(["series-report", "-i", str(source), "-o", str(output)]) == 0
    captured = capsys.readouterr()
    assert "1 without a verified series, 1 failed" in captured.out
    assert "b failed (lore): backend timed out" in captured.err
    assert "not found" not in captured.err
    assert len(pd.read_excel(output)) == 2


def test_series_resolution_skips_unconfigured_archives(tmp_path, monkeypatch, capsys):
    source, output = tmp_path / "commits.xlsx", tmp_path / "series.xlsx"
    pd.DataFrame({
        "sha": ["a"], "status": "Not Upstreamed", "lore_subject": "[PATCH 1/2] change",
        "lore_link": "https://lore.kernel.org/all/a@example.org/",
    }).to_excel(source, index=False)
    monkeypatch.setattr(archives, "LORE_BASE", None)
    monkeypatch.setattr(archives, "_series_for_match", lambda *args, **kwargs: pytest.fail("unexpected fetch"))
    assert main(["series-report", "-i", str(source), "-o", str(output)]) == 0
    assert "1 skipped (archive unconfigured)" in capsys.readouterr().out


def test_strict_series_resolution_exposes_fetch_failures(monkeypatch):
    def unavailable(*args):
        raise OSError("offline")

    monkeypatch.setattr(archives, "_archive_node", unavailable)
    args = "patch@example.org", "[PATCH 1/2] change", "http://mirror.example", "all"
    assert archives._series_for_match(*args) == ("", "", "")
    with pytest.raises(OSError, match="offline"):
        archives._series_for_match(*args, strict=True)


@pytest.mark.parametrize("source", ["lore", "internal_lore"])
def test_link_only_metadata_resolves_series_from_the_exact_posting(tmp_path, monkeypatch, source):
    input_file, output = tmp_path / "commits.xlsx", tmp_path / "series.xlsx"
    link = "https://lore.kernel.org/all/patch@example.org/" if source == "lore" else "http://serenity.example/patch@example.org/"
    pd.DataFrame([{
        "sha": "local", "status": "Not Upstreamed", "headline": "FROMLIST: fix",
        f"{source}_link": link,
    }]).to_excel(input_file, index=False)
    original = input_file.read_bytes()
    monkeypatch.setattr(archives, "LORE_BASE", "https://lore.kernel.org")
    monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", "http://internal.example")
    message = b"Message-ID: <patch@example.org>\nSubject: [PATCH v2 1/2] fix\nFrom: Developer <dev@example.org>\n\npatch\n"
    calls = []

    def fetch(base, scope, message_id, timeout):
        calls.append(message_id)
        return message

    def series(message_id, subject, base, scope, *, strict):
        assert message_id == "patch@example.org" and subject == "[PATCH v2 1/2] fix" and strict
        return "cover@example.org", "https://lore.kernel.org/all/cover@example.org/", "[PATCH v2 0/2] Feature"

    monkeypatch.setattr(archives, "_archive_message", fetch)
    monkeypatch.setattr(archives, "_series_for_match", series)
    monkeypatch.setattr(archives, "_search_archive", lambda *_: pytest.fail("unexpected subject search"))
    series_report.convert_to_series(input_file, output)
    result = pd.read_excel(output)
    assert calls == ["patch@example.org"]
    assert result.loc[0, "Title"] == "Feature [v2]"
    assert result.loc[0, "Series Sender"] == "Developer <dev@example.org>"
    assert input_file.read_bytes() == original


def test_link_only_metadata_rejects_a_different_message_id(monkeypatch):
    df = pd.DataFrame([{
        "sha": "local", "headline": "FROMLIST: fix", "status": "Not Upstreamed",
        "lore_link": "https://lore.kernel.org/all/patch@example.org/",
    }])
    monkeypatch.setattr(archives, "LORE_BASE", "https://lore.kernel.org")
    message = b"Message-ID: <wrong@example.org>\nSubject: [PATCH 1/2] other\n\npatch\n"
    monkeypatch.setattr(archives, "_archive_message", lambda *_: message)
    monkeypatch.setattr(archives, "_series_for_match", lambda *_args, **_kwargs: pytest.fail("unexpected series lookup"))
    result = series_report._resolve_series(df)
    assert "lore_series_id" not in result
    assert "lore_subject" not in result


def test_link_only_standalone_recovers_posting_metadata_without_a_series_lookup(monkeypatch):
    df = pd.DataFrame([{
        "sha": "local", "headline": "FROMLIST: fix", "status": "Not Upstreamed",
        "lore_link": "https://lore.kernel.org/all/patch@example.org/",
    }])
    monkeypatch.setattr(archives, "LORE_BASE", "https://lore.kernel.org")
    message = b"Message-ID: <patch@example.org>\nSubject: [PATCH v3] fix\nFrom: Developer <dev@example.org>\n\npatch\n"
    monkeypatch.setattr(archives, "_archive_message", lambda *_: message)
    monkeypatch.setattr(archives, "_series_for_match", lambda *_args, **_kwargs: pytest.fail("unexpected series lookup"))
    result = series_report._resolve_series(df)
    assert result.loc[0, "lore_subject"] == "[PATCH v3] fix"
    assert result.loc[0, "lore_sender"] == "Developer <dev@example.org>"
    assert "lore_series_id" not in result


def test_internal_standalone_keeps_its_link_and_does_not_join_public_series(tmp_path):
    source, output = tmp_path / "commits.xlsx", tmp_path / "series.xlsx"
    internal = "https://serenity.example/post@example.org/"
    pd.DataFrame([
        {"sha": "a", "headline": "internal single", "internal_lore_link": internal,
         "lore_series_id": "public@example.org", "lore_link": "https://lore.kernel.org/all/a@example.org/"},
        {"sha": "b", "headline": "public only", "lore_series_id": "public@example.org",
         "lore_series_link": "https://lore.kernel.org/all/public@example.org/"},
    ]).assign(status="Not Upstreamed").to_excel(source, index=False)
    assert main(["series-report", "-i", str(source), "-o", str(output)]) == 0
    report = pd.read_excel(output).set_index("Commits")
    assert report["Outstanding Commits"].to_dict() == {"a": 1, "b": 1}
    assert report.loc["a", "Series Link"] == internal
    assert report.loc["a", "Lore Link"] == "https://lore.kernel.org/all/a@example.org/"


@pytest.mark.parametrize("public_link", [None, "", "https://lore.kernel.org/all/patch@example.org/"])
def test_lore_link_contains_only_public_evidence(public_link):
    internal_link = "http://serenity.example/linux-patch-review/patch@example.org/"
    group = pd.DataFrame([{
        "sha": "a", "headline": "internal patch", "internal_lore_link": internal_link,
        "lore_link": public_link,
    }])

    report = series_report.process_group(None, group, 1)

    assert report["Series Link"] == internal_link
    assert report["Lore Link"] == (public_link or "")


@pytest.mark.parametrize("subject, expected", [
    ("[releaseU26.01 PATCH v11 00/12] Shared title", "Shared title [v11]"),
    ("[releaseU26.01][PATCHv2 0/2] Shared title", "Shared title [v2]"),
    ("[PATCH RESEND 0/2] Shared title", "Shared title [RESEND]"),
    ("[PATCH v2 RESEND 0/2] Shared title", "Shared title [v2, RESEND]"),
    ("[PATCH 0/2] Shared title", "Shared title"),
    ("Shared title", "Shared title"),
    (None, None),
])
def test_series_title_preserves_revision_and_resend(subject, expected):
    assert series_report.clean_title(subject) == expected


def test_separate_postings_keep_distinct_titles_and_commits(tmp_path):
    source, output = tmp_path / "commits.xlsx", tmp_path / "series.xlsx"
    rows = []
    for sha, date, tags in [("a", "20260304", ""), ("b", "20260305", ""),
                            ("c", "20260306", "v2"), ("d", "20260307", "RESEND")]:
        identifier = f"{date}-cover@example.org"
        rows.append({
            "sha": sha, "internal_lore_series_id": identifier,
            "internal_lore_series_link": f"https://internal.example/{identifier}/",
            "internal_lore_series_subject": f"[PATCH {tags} 0/2] Shared title",
        })
    pd.DataFrame(rows).assign(status="Not Upstreamed").to_excel(source, index=False)

    series_report.convert_to_series(source, output)

    report = pd.read_excel(output).set_index("Commits")
    assert report["Outstanding Commits"].to_dict() == dict.fromkeys("abcd", 1)
    assert report["Title"].to_dict() == {
        "a": "Shared title (2026-03-04)",
        "b": "Shared title (2026-03-05)",
        "c": "Shared title [v2] (2026-03-06)",
        "d": "Shared title [RESEND] (2026-03-07)",
    }


@pytest.mark.parametrize("source", ["internal_lore", "lore"])
@pytest.mark.parametrize("tags", ["v2", "v4 RESEND"])
def test_standalone_title_and_sender_follow_the_selected_posting(tmp_path, source, tags):
    input_file, output_file = tmp_path / "commits.xlsx", tmp_path / "series.xlsx"
    other = "lore" if source == "internal_lore" else "internal_lore"
    identifier = "20260306120000-patch@example.org"
    link = f"https://archive.example/{identifier}/"
    pd.DataFrame([{
        "sha": "a", "status": "Not Upstreamed", "headline": "Different commit headline",
        f"{source}_link": link, f"{source}_subject": f"[PATCH {tags}] Posted title",
        f"{source}_sender": "Posting sender", f"{other}_subject": "Wrong subject",
        f"{other}_sender": "Wrong sender",
    }]).to_excel(input_file, index=False)

    series_report.convert_to_series(input_file, output_file)

    report = pd.read_excel(output_file).iloc[0]
    labels = tags.replace(" ", ", ")
    assert report["Title"] == f"Posted title [{labels}] (2026-03-06)"
    assert report["Series Sender"] == "Posting sender"
    assert report["Series Link"] == link
    assert report["Commits"] == "a"
    assert report["Outstanding Commits"] == 1


def test_internal_standalone_does_not_borrow_public_subject_or_sender():
    group = pd.DataFrame([{
        "sha": "a", "headline": "Commit headline", "owner": "Owner",
        "internal_lore_link": "https://internal.example/post@example.org/",
        "lore_link": "https://lore.kernel.org/all/other@example.org/",
        "lore_subject": "[PATCH v4] Different public posting", "lore_sender": "Public sender",
    }])
    report = series_report.process_group(None, group, 1)
    assert report["Title"] == "Commit headline"
    assert report["Series Sender"] == "Owner"
