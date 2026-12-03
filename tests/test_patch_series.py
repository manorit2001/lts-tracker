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

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from upstream_tracker import archives, patch_series, patch_similarity


COVER_V1 = "cover.1791933697.git.lucasadramalho@gmail.com"
PATCH_V1 = "d262b5c50b60d7f3f211c2eb55e58d774919a336.1791933697.git.lucasadramalho@gmail.com"
COVER_V2 = "20261020041340.447727-1-lucasadramalho@gmail.com"
PATCH_V2 = "20261020041340.447727-3-lucasadramalho@gmail.com"
TITLE = "docs: translations: pt_BR: Add process documentation"


@pytest.fixture
def reroll_mbox():
    # Headers from lore.kernel.org/linux-doc/20261020041340.447727-3-lucasadramalho@gmail.com/
    return (Path(__file__).parent / "fixtures" / "series-reroll.mbox").read_bytes()


def test_cover_anchor_resolves_each_reroll_separately(reroll_mbox):
    assert patch_series.series_anchor(reroll_mbox, PATCH_V1) == (COVER_V1, f"[PATCH v1 0/3] {TITLE}")
    assert patch_series.series_anchor(reroll_mbox, PATCH_V2) == (COVER_V2, f"[PATCH v2 0/3] {TITLE}")


@pytest.mark.parametrize("prefix", ["[releaseU26.01][PATCHv2", "[releaseU26.01] [PATCH v2", "[releaseU26.01 PATCHv2"])
def test_adjacent_tags_and_compact_versions_keep_posting_scope(reroll_mbox, prefix):
    mbox = reroll_mbox.replace(b"[PATCH v2 ", (prefix + " ").encode())
    messages = patch_series.thread_messages(mbox)
    subject = str(messages[PATCH_V2]["Subject"])
    assert patch_series.patch_number(subject) == (("releaseu26.01 patch", 2), 2, 3)
    assert patch_series.is_patch_posting(messages[PATCH_V2])
    assert patch_series.series_anchor(mbox, PATCH_V2) == (COVER_V2, f"{prefix} 0/3] {TITLE}")


@pytest.mark.parametrize("cover", [b"[releaseU25.01][PATCHv2 0/3]", b"[releaseU26.01][PATCHv3 0/3]"])
def test_adjacent_tags_do_not_hide_namespace_or_revision_mismatch(reroll_mbox, cover):
    mbox = reroll_mbox.replace(b"[PATCH v2 ", b"[releaseU26.01][PATCHv2 ")
    mbox = mbox.replace(b"[releaseU26.01][PATCHv2 0/3]", cover)
    assert patch_series.series_anchor(mbox, PATCH_V2) is None


@pytest.mark.parametrize(("verified", "unreliable"), [
    (b"[PATCH v2 0/3]", b"[PATCH v3 0/3]"),
    (b"[PATCH v2 0/3]", b"[PATCH v2 0/4]"),
    (b"[PATCH v2 0/3]", b"[RFC PATCH v2 0/3]"),
    (b"<" + COVER_V2.encode() + b">\nReferences:", b"<missing@example.org>\nReferences:"),
    (b"<" + COVER_V2.encode() + b">\nFrom: Lucas Adryell Ramalho <lucasadramalho@gmail.com>",
     b"<" + COVER_V2.encode() + b">\nFrom: Other Sender <different@example.org>"),
])
def test_unreliable_cover_is_not_used(reroll_mbox, verified, unreliable):
    assert patch_series.series_anchor(reroll_mbox.replace(verified, unreliable), PATCH_V2) is None


def find_public_match(commit, match, monkeypatch):
    diff = "diff --git a/file b/file\n--- a/file\n+++ b/file\n@@ -1 +1 @@\n-old\n+new\n"
    monkeypatch.setattr(patch_similarity, "read_diff", lambda *args: (diff.encode(), False))
    def fetch(message_id):
        assert message_id == match["message_id"]
        return match["subject"], "", patch_similarity.stable_patch_id(diff), patch_similarity.parse(diff)
    return archives.find_best_lore_match(commit, MagicMock(), fetch)


def find_internal_match(commit, match, monkeypatch):
    diff = "diff --git a/file b/file\n--- a/file\n+++ b/file\n@@ -1 +1 @@\n-old\n+new\n"
    monkeypatch.setattr(patch_similarity, "read_diff", lambda *args: (diff.encode(), False))
    def fetch(message_id):
        assert message_id == match["message_id"]
        return match["subject"], "", patch_similarity.stable_patch_id(diff), patch_similarity.parse(diff)
    return archives.find_best_internal_lore_match(commit, MagicMock(), fetch)

@pytest.mark.parametrize("internal", [False, True])
def test_archive_match_resolves_cover_using_configured_scope(reroll_mbox, monkeypatch, internal):
    subject = "docs: translations: pt_BR: process: Translate researcher-guidelines.rst"
    endpoint = "https://archive.example/inbox"
    scope = "linux-doc"
    root = f"{endpoint}/{scope}"
    match = {"message_id": PATCH_V2, "subject": f"[PATCH v2 2/3] {subject}",
             "url": f"{root}/{PATCH_V2}/", "author": "Lucas Adryell Ramalho"}
    if internal:
        monkeypatch.setattr(archives, "INTERNAL_LORE_BASE", endpoint)
        monkeypatch.setattr(archives, "INTERNAL_LORE_SCOPE", scope)
        monkeypatch.setattr(archives, "search_internal_lore", lambda *_, **__: [match])
    else:
        monkeypatch.setattr(archives, "LORE_BASE", endpoint)
        monkeypatch.setattr(archives, "LORE_SCOPE", scope)
        monkeypatch.setattr(archives, "search_lore", lambda *_, **__: [match])
    archive_node = MagicMock()
    node = archive_node.return_value.__enter__.return_value
    node.get_mbox_by_msgid.return_value = reroll_mbox
    monkeypatch.setattr(archives, "_archive_node", archive_node)

    commit = ("sha", subject, "")
    if internal:
        result = find_internal_match(commit, match, monkeypatch)
    else:
        result = find_public_match(commit, match, monkeypatch)
    assert result[-1] == (COVER_V2, f"{root}/{COVER_V2}/", f"[PATCH v2 0/3] {TITLE}")
    archive_node.assert_called_once_with(endpoint, scope, 15)
    node.get_mbox_by_msgid.assert_called_once_with(PATCH_V2)


def test_failed_thread_fetch_preserves_a_public_patch_match(monkeypatch):
    monkeypatch.setattr(archives, "LORE_BASE", "https://archive.example")
    monkeypatch.setattr(archives, "LORE_SCOPE", "all")
    match = {"message_id": PATCH_V2, "subject": "[PATCH v2 2/3] fix a bug",
             "url": f"https://archive.example/all/{PATCH_V2}/"}
    monkeypatch.setattr(archives, "search_lore", lambda *_, **__: [match])
    monkeypatch.setattr(archives, "_archive_node", MagicMock(side_effect=TimeoutError))

    result = find_public_match(("sha", "fix a bug", ""), match, monkeypatch)

    assert result[1] == match["url"]
    assert result[-1] == ("", "", "")


COVERLESS_FIRST = "20261117223335.111220-1-igorgphotoarte@gmail.com"
COVERLESS_SECOND = "20261117223335.111220-2-igorgphotoarte@gmail.com"


@pytest.fixture
def coverless_mbox():
    # Headers from lore.kernel.org/linux-doc/20261117223335.111220-2-igorgphotoarte@gmail.com/
    return (Path(__file__).parent / "fixtures" / "series-coverless.mbox").read_bytes()


@pytest.mark.parametrize("message_id", [COVERLESS_FIRST, COVERLESS_SECOND])
def test_coverless_siblings_resolve_to_the_first_patch(coverless_mbox, message_id):
    assert patch_series.series_anchor(coverless_mbox, message_id) == (
        COVERLESS_FIRST,
        "[PATCH v1 1/2] docs: pt_BR: process: translate driver development debugging guide",
    )


@pytest.mark.parametrize("message_id", [COVERLESS_FIRST, COVERLESS_SECOND])
@pytest.mark.parametrize(("verified", "unreliable"), [
    (b"[PATCH v1 2/2]", b"[PATCH v2 2/2]"),
    (b"In-Reply-To: <" + COVERLESS_FIRST.encode() + b">", b"In-Reply-To: <another-posting@example.org>"),
    (b"From: Igor Gomes Photoarte <igorgphotoarte@gmail.com>\n\n",
     b"From: Igor Gomes Photoarte <igorgphotoarte@gmail.com>\nIn-Reply-To: <missing-cover@example.org>\n\n"),
])
def test_coverless_series_requires_a_link_to_the_same_posting(coverless_mbox, message_id, verified, unreliable):
    assert patch_series.series_anchor(coverless_mbox.replace(verified, unreliable), message_id) is None
