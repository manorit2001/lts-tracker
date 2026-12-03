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

from email.message import EmailMessage

import pytest

from upstream_tracker import lore_citations, patch_similarity


def diff(old, new, *, scope="configure_camera", path="driver.c"):
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        f"@@ -10 +10 @@ {scope}\n"
        f"-{old}\n"
        f"+{new}\n"
    )


def test_shared_syntax_does_not_make_different_formats_or_reverts_matches():
    original = "return set_format(RAW8, RGB);"
    desired = "return set_format(RAW10, RGBIr);"
    unrelated = "return set_format(RAW12, BAYER);"
    query = patch_similarity.parse(diff(original, desired))
    wrong_format = patch_similarity.parse(diff(original, unrelated))
    reverse = patch_similarity.parse(diff(desired, original))
    other_function = patch_similarity.parse(diff(original, desired, scope="configure_video"))
    measure = patch_similarity.similarity([query, wrong_format, reverse, other_function])

    assert measure(query, wrong_format) < measure(query, query) == 1
    assert measure(query, other_function) == 1  # Location must also agree.
    options = [({"sha": sha}, patch) for sha, patch in [
        ("wrong_format", wrong_format), ("reverse", reverse), ("other_function", other_function)
    ]]
    assert patch_similarity.best_match(query, options, measure) is None
    assert patch_similarity.best_match(query, options + [({"sha": "same"}, query)], measure) == (1, {"sha": "same"})
    assert patch_similarity.best_match(query, [({"sha": sha}, query) for sha in ("same", "tie")], measure) is None


def test_partial_hunk_is_not_scored_and_mail_footer_is_not_an_edit():
    text = diff('mode = "old";', 'mode = "new";')
    assert patch_similarity.parse(text.rsplit("+", 1)[0]) is None
    patch = patch_similarity.parse(text)
    assert patch_similarity.parse(text + "-- \n2.43\n") == patch
    assert ("diff --git a/driver.c b/driver.c", "+", '"new"') in patch.tokens


def test_lore_changed_candidate_rejects_a_different_format_despite_similar_lines():
    old = "return set_camera_capture_format(DEVICE_CAPTURE_MODE_DEFAULT, RAW8, RGB);"
    local = diff(old, old.replace("RAW8, RGB", "RAW10, RGBIr"))
    posted = diff(old, old.replace("RAW8, RGB", "RAW12, BAYER"))
    assert lore_citations._changed_patch_evidence(local, posted) >= 80
    message = EmailMessage()
    message.set_content(posted)
    patch, state = lore_citations._match_series_patch(
        {"patches": [message]}, local, patch_similarity.stable_patch_id(local)
    )
    assert patch is None and state == "unresolved"


def test_load_patch_uses_shared_parser_for_git_and_lore(monkeypatch):
    text = diff("old", "new")
    monkeypatch.setattr(patch_similarity, "read_diff", lambda *args: (text.encode(), False))
    raw, patch = patch_similarity.load_patch("git", "a" * 40, git=object())
    assert raw == text.encode()
    assert patch == patch_similarity.parse(text)

    loaded = []
    assert patch_similarity.load_patch(
        "lore", "patch@example.test", loader=lambda key: loaded.append(key) or patch,
    ) == (None, patch)
    assert loaded == ["patch@example.test"]

    monkeypatch.setattr(patch_similarity, "read_diff", lambda *args: (b"", True))
    assert patch_similarity.load_patch("git", "a" * 40, git=object()) == (None, None)
    with pytest.raises(ValueError, match="unsupported patch source"):
        patch_similarity.load_patch("unknown", "id")
