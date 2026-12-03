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

from threading import Barrier, Event
from types import SimpleNamespace

import pandas as pd
import pytest

from upstream_tracker import classification


def test_eight_classification_batches_overlap_and_keep_results(monkeypatch):
    frame = pd.DataFrame({"status": ["+"] * 160, "sha": list(map(str, range(160))), "headline": ["patch"] * 160})
    monkeypatch.setattr(classification, "llm_config", SimpleNamespace(enabled=True, model="test"))
    monkeypatch.setattr(classification, "Repo", lambda _: SimpleNamespace(git=object()))
    barrier = Barrier(8, timeout=10)

    def classify(commits, git, categories):
        barrier.wait()
        return [(sha, "component") for sha, _ in commits]

    monkeypatch.setattr(classification, "classify_batch", classify)
    saved = []
    result = classification.classify_commits_with_ai(frame, ".", ({"type": ""}, {"component": ""}),
                                                     save_progress=lambda df: saved.append(df.copy()))
    assert result["type"].tolist() == list(map(str, range(160)))
    assert len(saved) == 8
    assert sorted((snapshot["type"] != "").sum() for snapshot in saved) == list(range(20, 161, 20))


def test_failed_concurrent_batch_is_retried_on_resume(monkeypatch):
    frame = pd.DataFrame({"status": ["+"] * 40, "sha": list(map(str, range(40))), "headline": ["patch"] * 40})
    monkeypatch.setattr(classification, "llm_config", SimpleNamespace(enabled=True, model="test"))
    monkeypatch.setattr(classification, "Repo", lambda _: SimpleNamespace(git=object()))
    saved = Event()

    def classify(commits, git, categories):
        if commits[0][0] == "20":
            assert saved.wait(10)
            raise SystemExit("failed batch")
        return [("type", "component")] * len(commits)

    monkeypatch.setattr(classification, "classify_batch", classify)
    categories = ({"type": ""}, {"component": ""})
    with pytest.raises(SystemExit, match="failed batch"):
        classification.classify_commits_with_ai(frame, ".", categories, save_progress=lambda _: saved.set())
    assert frame.loc[:19, "type"].eq("type").all()
    assert frame.loc[20:, "type"].eq("").all()
    calls = []
    monkeypatch.setattr(classification, "classify_batch", lambda commits, *_: calls.append(commits) or [("type", "component")] * len(commits))
    classification.classify_commits_with_ai(frame, ".", categories, resume=True)
    assert len(calls) == 1 and calls[0][0][0] == "20"


def test_out_of_order_batch_is_saved_before_slow_batch(monkeypatch):
    frame = pd.DataFrame({"status": ["+"] * 40, "sha": list(map(str, range(40))), "headline": ["patch"] * 40})
    monkeypatch.setattr(classification, "llm_config", SimpleNamespace(enabled=True, model="test"))
    monkeypatch.setattr(classification, "Repo", lambda _: SimpleNamespace(git=object()))
    saved = Event()
    snapshots = []

    def classify(commits, git, categories):
        if commits[0][0] == "0":
            assert saved.wait(10)
        return [("type", "component")] * len(commits)

    def save(df):
        snapshots.append(df.copy())
        saved.set()

    monkeypatch.setattr(classification, "classify_batch", classify)
    classification.classify_commits_with_ai(frame, ".", ({"type": ""}, {"component": ""}), save_progress=save)
    assert snapshots[0].loc[:19, "type"].eq("").all()
    assert snapshots[0].loc[20:, "type"].eq("type").all()
